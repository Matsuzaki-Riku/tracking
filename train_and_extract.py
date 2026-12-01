"""
Train SA-TDGFormer SSL on preprocessed NFL tracking data and extract 512-dim per-play
feature vectors (Gnet EMA 256-dim + Tnet 256-dim), saving CSV, NPZ, and PT outputs
along with representation quality and downstream linear-probe diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from augmentations import (
    augment_skeleton_strong,
    augment_skeleton_weak,
    sample_tube_or_block_mask,
)
from models import build_football_satdgformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_effective_rank(feats: np.ndarray) -> float:
    """Compute exponential Shannon entropy of singular values (effective rank, higher = less collapse)."""
    centered = feats - feats.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    p = (s ** 2) / (np.sum(s ** 2) + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def evaluate_representations(
    game_ids: np.ndarray,
    play_ids: np.ndarray,
    h_g: np.ndarray,
    h_t: np.ndarray,
    h_fused: np.ndarray,
    z_g: np.ndarray,
    z_t: np.ndarray,
    plays_csv: Path,
) -> Dict:
    """
    Evaluate learned SSL play embeddings without ever using labels during training:
      1. Numerical health & collapse diagnostics (NaN/Inf, std, effective rank, stream alignment)
      2. 5-fold stratified CV linear probe on plays.csv targets (offenseFormation, passResult, typeDropback)
    """
    report: Dict = {
        "num_plays": int(h_fused.shape[0]),
        "feature_dim": int(h_fused.shape[1]),
        "has_nan_or_inf": bool(not np.isfinite(h_fused).all()),
        "h_g_mean_std": float(h_g.std(axis=0).mean()),
        "h_t_mean_std": float(h_t.std(axis=0).mean()),
        "h_fused_mean_std": float(h_fused.std(axis=0).mean()),
        "h_g_eff_rank_of_256": compute_effective_rank(h_g),
        "h_t_eff_rank_of_256": compute_effective_rank(h_t),
        "h_fused_eff_rank_of_512": compute_effective_rank(h_fused),
        "mean_cross_stream_cosine": float(np.sum(z_g * z_t, axis=-1).mean()),
    }

    if not plays_csv.exists():
        return report

    plays_df = pd.read_csv(plays_csv, usecols=["gameId", "playId", "offenseFormation", "passResult", "typeDropback"])
    feat_keys = pd.DataFrame({"gameId": game_ids, "playId": play_ids, "_idx": np.arange(len(game_ids))})
    merged = feat_keys.merge(plays_df, on=["gameId", "playId"], how="inner")

    probe_results: Dict = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for target_col in ("offenseFormation", "passResult", "typeDropback"):
        sub = merged.dropna(subset=[target_col]).copy()
        # Filter out rare classes with < 50 samples for stable 5-fold CV
        vc = sub[target_col].value_counts()
        valid_classes = vc[vc >= 50].index
        sub = sub[sub[target_col].isin(valid_classes)]
        if len(valid_classes) < 2:
            continue

        idx = sub["_idx"].to_numpy()
        y = sub[target_col].astype(str).to_numpy()
        majority_baseline = float(vc[valid_classes].max() / len(sub))

        target_metrics: Dict = {
            "num_samples": int(len(sub)),
            "num_classes": int(len(valid_classes)),
            "majority_baseline_acc": round(majority_baseline, 4),
        }

        for name, X in (("h_g_256", h_g[idx]), ("h_t_256", h_t[idx]), ("h_fused_512", h_fused[idx])):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, C=1.0),
            )
            scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
            target_metrics[f"{name}_acc"] = round(float(scores.mean()), 4)
            target_metrics[f"{name}_std"] = round(float(scores.std()), 4)

        probe_results[target_col] = target_metrics

    report["downstream_linear_probe_5fold"] = probe_results
    return report


@torch.no_grad()
def extract_all_features(
    model: torch.nn.Module,
    data_tensor: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = True,
) -> Dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(data_tensor), batch_size=batch_size, shuffle=False, drop_last=False)

    h_g_list, h_t_list, h_fused_list, z_g_list, z_t_list = [], [], [], [], []
    for (x,) in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model.extract_features(x)
        h_g_list.append(out["h_g"].float().cpu().numpy())
        h_t_list.append(out["h_t"].float().cpu().numpy())
        h_fused_list.append(out["h_fused"].float().cpu().numpy())
        z_g_list.append(out["z_g"].float().cpu().numpy())
        z_t_list.append(out["z_t"].float().cpu().numpy())

    return {
        "h_g": np.concatenate(h_g_list, axis=0),
        "h_t": np.concatenate(h_t_list, axis=0),
        "h_fused": np.concatenate(h_fused_list, axis=0),
        "z_g": np.concatenate(z_g_list, axis=0),
        "z_t": np.concatenate(z_t_list, axis=0),
    }


def save_outputs(
    out_dir: Path,
    game_ids: np.ndarray,
    play_ids: np.ndarray,
    feats: Dict[str, np.ndarray],
    meta: Dict,
) -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h_fused = feats["h_fused"]
    n_plays, feat_dim = h_fused.shape

    # 1. NPZ
    npz_path = out_dir / "play_features.npz"
    np.savez_compressed(
        npz_path,
        game_ids=game_ids,
        play_ids=play_ids,
        features=h_fused,
        h_g=feats["h_g"],
        h_t=feats["h_t"],
        z_g=feats["z_g"],
        z_t=feats["z_t"],
    )

    # 2. PyTorch PT
    pt_path = out_dir / "play_features.pt"
    torch.save(
        {
            "game_ids": torch.from_numpy(game_ids),
            "play_ids": torch.from_numpy(play_ids),
            "features": torch.from_numpy(h_fused),
            "h_g": torch.from_numpy(feats["h_g"]),
            "h_t": torch.from_numpy(feats["h_t"]),
            "z_g": torch.from_numpy(feats["z_g"]),
            "z_t": torch.from_numpy(feats["z_t"]),
            "meta": meta,
        },
        pt_path,
    )

    # 3. CSV (gameId, playId, feat_0 .. feat_511)
    csv_path = out_dir / "play_features.csv"
    col_names = [f"feat_{i}" for i in range(feat_dim)]
    df = pd.DataFrame(h_fused, columns=col_names)
    df.insert(0, "playId", play_ids)
    df.insert(0, "gameId", game_ids)
    df.to_csv(csv_path, index=False, float_format="%.6f")

    print(f"[save] Saved {n_plays} x {feat_dim} play features:")
    print(f"  CSV: {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  NPZ: {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  PT : {pt_path} ({pt_path.stat().st_size / 1e6:.1f} MB)")
    return csv_path, npz_path, pt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SA-TDGFormer SSL on NFL tracking data and extract play vectors.")
    parser.add_argument("--data", type=Path, default=Path("/home/riku/SA_TDGFormer/data/nfl_plays_T64.npz"))
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/riku/SA_TDGFormer/outputs"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/home/riku/SA_TDGFormer/checkpoints"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mask-ratio", type=float, default=0.80)
    parser.add_argument("--ema-momentum", type=float, default=0.996)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--d-g", type=int, default=256)
    parser.add_argument("--d-t", type=int, default=256)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--tnet-depth", type=int, default=4)
    parser.add_argument("--tnet-heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print(f"[setup] Device: {device}" + (f" ({torch.cuda.get_device_name(0)}, bf16={use_bf16})" if device.type == "cuda" else ""))

    # Load preprocessed dataset
    npz = np.load(args.data)
    data_np = npz["data"].astype(np.float32)  # (N, 3, T, V)
    game_ids = npz["game_ids"].astype(np.int64)
    play_ids = npz["play_ids"].astype(np.int64)
    N, C, T, V = data_np.shape
    print(f"[data] Loaded {args.data}: shape={data_np.shape}")

    data_tensor = torch.from_numpy(data_np)
    train_loader = DataLoader(
        TensorDataset(data_tensor),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,  # Required for BatchNorm1d inside MLPHead
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = build_football_satdgformer(
        in_channels=C,
        num_nodes=V,
        num_frames=T,
        d_g=args.d_g,
        d_t=args.d_t,
        proj_dim=args.proj_dim,
        tau=args.tau,
        tnet_depth=args.tnet_depth,
        tnet_heads=args.tnet_heads,
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[model] FootballSATDGFormerSSL params: trainable={n_trainable:,}, total={n_total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Linear warmup (5 epochs) + Cosine annealing to 1e-2 * lr
    warmup_epochs = min(5, max(1, args.epochs // 10))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    history: List[Dict] = []
    best_loss = float("inf")
    t_start = time.time()

    print(f"[train] Starting SSL training for {args.epochs} epochs ({len(train_loader)} steps/epoch) ...")
    for epoch in range(args.epochs):
        ep_t0 = time.time()
        model.train()

        # Exact warmup schedule from loop.py
        lam_distill = 0.5 * min(1.0, epoch / 20.0)

        sum_total = 0.0
        sum_con = 0.0
        sum_distill = 0.0
        sum_mmp = 0.0
        num_steps = 0

        for (x,) in train_loader:
            x = x.to(device, non_blocking=True)

            # Data augmentations and masking following loop.py
            x_v1 = augment_skeleton_weak(x)
            x_v2 = augment_skeleton_strong(x)
            mask = sample_tube_or_block_mask(x_v2.shape, ratio=args.mask_ratio, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = model(x_v1, x_v2, mask, lambdas=(1.0, lam_distill, 1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()

            # EMA teacher update after every step (loop.py)
            model.update_ema(momentum=args.ema_momentum)

            sum_total += float(loss.item())
            sum_con += float(logs["con"])
            sum_distill += float(logs["distill"])
            sum_mmp += float(logs["mmp"])
            num_steps += 1

        scheduler.step()
        avg_total = sum_total / num_steps
        avg_con = sum_con / num_steps
        avg_distill = sum_distill / num_steps
        avg_mmp = sum_mmp / num_steps
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_sec = time.time() - ep_t0

        row = {
            "epoch": epoch + 1,
            "lr": cur_lr,
            "lam_distill": lam_distill,
            "loss_total": avg_total,
            "loss_con": avg_con,
            "loss_distill": avg_distill,
            "loss_mmp": avg_mmp,
            "epoch_sec": ep_sec,
        }
        history.append(row)

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            print(
                f"  Epoch {epoch + 1:3d}/{args.epochs} | lr={cur_lr:.2e} | lam_d={lam_distill:.2f} | "
                f"total={avg_total:.4f} (con={avg_con:.4f}, distill={avg_distill:.4f}, mmp={avg_mmp:.4f}) | "
                f"{ep_sec:.2f}s"
            )

        # Save best checkpoint once distillation warmup is complete (or at final epoch)
        if epoch >= min(20, args.epochs - 1) and avg_total < best_loss:
            best_loss = avg_total
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "metrics": row,
                },
                args.ckpt_dir / "best_model.pt",
            )

    total_train_sec = time.time() - t_start
    print(f"[train] Finished {args.epochs} epochs in {total_train_sec:.1f}s (best post-warmup loss: {best_loss:.4f})")

    # Save last checkpoint and training log
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "metrics": history[-1],
        },
        args.ckpt_dir / "last_model.pt",
    )

    log_path = args.out_dir / "train_log.csv"
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"[train] Training log saved to {log_path}")

    # Load best checkpoint for feature extraction if available
    best_ckpt = args.ckpt_dir / "best_model.pt"
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[extract] Loaded best checkpoint from epoch {ckpt['epoch']} (loss={ckpt['metrics']['loss_total']:.4f})")

    # Extract 512-dim features for all 9,985 plays
    feats = extract_all_features(model, data_tensor, device=device, batch_size=256, use_bf16=use_bf16)

    meta = {
        "model": "FootballSATDGFormerSSL (Gnet AGCN+TDCN + Tnet Spatio-Temporal Transformer)",
        "input_shape": [N, C, T, V],
        "feature_layout": {
            "features": f"concat([h_g ({args.d_g}), h_t ({args.d_t})]) -> {args.d_g + args.d_t} dims",
            "h_g": f"Gnet EMA backbone global-average-pooled features ({args.d_g} dims)",
            "h_t": f"Tnet backbone global-average-pooled features ({args.d_t} dims)",
            "z_g": f"L2-normalized Gnet EMA projection ({args.proj_dim} dims)",
            "z_t": f"L2-normalized Tnet projection ({args.proj_dim} dims)",
        },
        "normalization": {
            "xy_rms": float(npz["xy_rms"]),
            "s_mean": float(npz["s_mean"]),
            "s_std": float(npz["s_std"]),
        },
        "train_epochs": args.epochs,
        "train_seconds": round(total_train_sec, 2),
    }

    save_outputs(args.out_dir, game_ids, play_ids, feats, meta)

    # Evaluate representation quality & downstream linear probe
    print("[eval] Running representation diagnostics and 5-fold linear probe on plays.csv ...")
    report = evaluate_representations(
        game_ids=game_ids,
        play_ids=play_ids,
        h_g=feats["h_g"],
        h_t=feats["h_t"],
        h_fused=feats["h_fused"],
        z_g=feats["z_g"],
        z_t=feats["z_t"],
        plays_csv=args.plays_csv,
    )
    report_path = args.out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[eval] Evaluation report saved to {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
