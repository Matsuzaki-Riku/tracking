"""
Epoch Sweep Experiment (`epoch_sweep.py`):

Trains Semantic SA-TDGFormer SSL across multiple epoch budgets (e.g., 20, 40, 80, 120)
on the SHOTGUN + TRADITIONAL (`ball_snap` -> `pass_arrived`) tactical graph dataset,
evaluates each 4th-order semantic tensor in TULCA (5-fold CV + full 2D Fisher separation),
plots epoch scaling curves (`6_epoch_sweep_comparison.png`), and promotes the best-performing
checkpoint & 4th-order tensor to `outputs/shotgun_traditional/`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from semantic_satdgformer import (
    SemanticSATDGFormerSSL,
    augment_tactical,
    sample_t16_mask,
    set_seed,
)
from tulca import TULCA
from tulca_analysis import (
    compute_fisher_ratio_2d,
    evaluate_tulca_cv,
    project_core_to_2d,
    standardize_mode0,
)


def train_and_extract_for_epochs(
    x_rel: torch.Tensor,
    e_sem: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    mask_ratio: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, Dict[str, torch.Tensor], float]:
    """Train SemanticSATDGFormerSSL for `epochs` with its own full cosine LR schedule."""
    set_seed(seed)
    use_bf16 = device.type == "cuda"
    _, C_in, _, V = x_rel.shape
    T_s = e_sem.size(2)

    loader = DataLoader(
        TensorDataset(x_rel, e_sem),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = SemanticSATDGFormerSSL(
        in_channels=C_in,
        d_stream=128,
        d_emb=32,
        proj_dim=128,
        t_sem=T_s,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    warmup = min(5, max(2, epochs // 10))
    distill_warmup = min(15, max(5, epochs // 3))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / warmup
        if ep < warmup
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup))),
    )

    best_loss = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / float(distill_warmup))
        tot_s, steps = 0.0, 0

        for xb, eb in loader:
            xb = xb.to(device, non_blocking=True)
            eb = eb.to(device, non_blocking=True)

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
            mask_t16 = sample_t16_mask(xb.size(0), T_s, V, ratio=mask_ratio, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = model(x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, lam_distill, 1.5))

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            model.update_ema(momentum=0.995)

            tot_s += float(loss.item())
            steps += 1

        scheduler.step()
        avg_tot = tot_s / steps
        if (epoch + 1) % 20 == 0 or epoch == 0 or (epoch + 1) == epochs:
            print(f"    [epochs={epochs}] ep {epoch+1:3d}/{epochs} | ssl_loss={avg_tot:.4f} | elapsed={time.time()-t0:.1f}s")

        if epoch >= distill_warmup and avg_tot < best_loss:
            best_loss = avg_tot
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_loss = avg_tot
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.eval()
    eval_loader = DataLoader(TensorDataset(x_rel, e_sem), batch_size=256, shuffle=False)
    chunks = []
    with torch.no_grad():
        for xb, eb in eval_loader:
            xb = xb.to(device)
            eb = eb.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                sem_4d = model.extract_4d_tensor(xb, eb)
            chunks.append(sem_4d.float().cpu().numpy())

    X_sem = np.concatenate(chunks, axis=0)
    return X_sem, best_state, float(best_loss)


def evaluate_semantic_tensor(
    X_sem: np.ndarray,
    y_breakdown: np.ndarray,
    y_complete: np.ndarray,
) -> Dict[str, float]:
    rng = np.random.default_rng(123)
    X_sem_noisy = X_sem + rng.normal(0.0, 0.04, size=X_sem.shape).astype(np.float32) * X_sem.std(
        axis=(0, 1, 2), keepdims=True
    )

    bd_cv = evaluate_tulca_cv(X_sem, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_sem_noisy)
    cp_cv = evaluate_tulca_cv(X_sem, y_complete, n_components=(3, 3, 3))

    X_sem_std, _ = standardize_mode0(X_sem)
    gb_sem = float(0.30 * (X_sem_std.size / max(X_sem_std.shape[1:])))
    tulca_sem = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_sem, gamma_b=gb_sem)
    Z_disc = tulca_sem.fit_transform(X_sem_std, y_breakdown)
    pts_disc = project_core_to_2d(Z_disc, y_breakdown)
    full_disc_fisher = compute_fisher_ratio_2d(pts_disc, y_breakdown)

    return {
        "bd_roc_auc": bd_cv["roc_auc_mean"],
        "bd_pr_auc": bd_cv["pr_auc_mean"],
        "bd_noisy_roc_auc": bd_cv["noisy_shift_roc_auc_mean"],
        "bd_cv_fisher_2d": bd_cv["fisher_2d_mean"],
        "bd_full_disc_fisher_2d": round(float(full_disc_fisher), 4),
        "pass_roc_auc": cp_cv["roc_auc_mean"],
        "pass_cv_fisher_2d": cp_cv["fisher_2d_mean"],
    }


def plot_epoch_sweep(
    rows: List[Dict],
    raw_baseline: Dict,
    out_path: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=200)
    fig.suptitle(
        "Semantic SA-TDGFormer Epoch Sweep on SHOTGUN + TRADITIONAL (ball_snap → pass_arrived)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    eps = [r["epochs"] for r in rows]

    # Panel 1: SSL Loss convergence across epoch budgets
    losses = [r["best_ssl_loss"] for r in rows]
    axes[0].plot(eps, losses, marker="o", linewidth=2.5, markersize=8, color="#2B5C8F")
    for e, v in zip(eps, losses):
        axes[0].annotate(f"{v:.4f}", (e, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
    axes[0].set_title("1. Best Self-Supervised Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Training Epochs")
    axes[0].set_ylabel("SSL Total Loss (Lower = Better)")
    axes[0].set_xticks(eps)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Defensive Breakdown 5-Fold ROC-AUC (Clean & Noisy) vs Raw Baseline
    bd_clean = [r["bd_roc_auc"] for r in rows]
    bd_noisy = [r["bd_noisy_roc_auc"] for r in rows]
    axes[1].plot(eps, bd_clean, marker="o", linewidth=2.5, markersize=8, color="#D62728", label="Semantic AI (Clean 5-Fold AUC)")
    axes[1].plot(eps, bd_noisy, marker="s", linewidth=2.2, linestyle="--", markersize=7, color="#E67E22", label="Semantic AI (Noisy ±3yd AUC)")
    axes[1].axhline(raw_baseline["roc_auc_mean"], color="#7F8C8D", linestyle=":", linewidth=2.0, label=f"Raw (x,y,s) Clean ({raw_baseline['roc_auc_mean']:.4f})")
    axes[1].axhline(raw_baseline["noisy_shift_roc_auc_mean"], color="#95A5A6", linestyle="-.", linewidth=1.8, label=f"Raw (x,y,s) Noisy ({raw_baseline['noisy_shift_roc_auc_mean']:.4f})")
    for e, v in zip(eps, bd_clean):
        axes[1].annotate(f"{v:.4f}", (e, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("2. Defensive Breakdown 5-Fold ROC-AUC", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Training Epochs")
    axes[1].set_ylabel("Out-of-Sample ROC-AUC")
    axes[1].set_xticks(eps)
    axes[1].set_ylim(0.54, max(bd_clean) + 0.04)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    # Panel 3: TULCA 2D Fisher Separation Ratio (5-Fold Out-of-Sample & Full Discriminant)
    f_cv = [r["bd_cv_fisher_2d"] for r in rows]
    f_full = [r["bd_full_disc_fisher_2d"] for r in rows]
    axes[2].plot(eps, f_full, marker="o", linewidth=2.5, markersize=8, color="#8E44AD", label="Semantic AI (Full 2D Fisher)")
    axes[2].plot(eps, f_cv, marker="^", linewidth=2.2, linestyle="--", markersize=7, color="#27AE60", label="Semantic AI (5-Fold CV Fisher)")
    axes[2].axhline(raw_baseline["fisher_2d_mean"], color="#7F8C8D", linestyle=":", linewidth=2.0, label=f"Raw (x,y,s) CV Fisher ({raw_baseline['fisher_2d_mean']:.4f})")
    for e, v in zip(eps, f_full):
        axes[2].annotate(f"{v:.3f}", (e, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_title("3. TULCA 2D Latent Fisher Separation", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Training Epochs")
    axes[2].set_ylabel("2D Fisher Ratio (Higher = Cleaner Separation)")
    axes[2].set_xticks(eps)
    axes[2].set_ylim(0.05, max(f_full) + 0.06)
    axes[2].legend(loc="best", fontsize=8.5, frameon=True)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def main() -> None:
    base = Path("/home/riku/SA_TDGFormer")
    parser = argparse.ArgumentParser(description="Epoch sweep for Semantic SA-TDGFormer + TULCA.")
    parser.add_argument("--graph-npz", type=Path, default=base / "data/nfl_tactical_graph_shotgun_trad.npz")
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--existing-sem-npz", type=Path, default=base / "outputs/shotgun_traditional/semantic_4d_tensor.npz")
    parser.add_argument("--existing-report", type=Path, default=base / "outputs/shotgun_traditional/tulca_va/tulca_verification_report.json")
    parser.add_argument("--ckpt-path", type=Path, default=base / "checkpoints/semantic_satdgformer_shotgun_trad.pt")
    parser.add_argument("--out-dir", type=Path, default=base / "outputs/shotgun_traditional/tulca_va")
    parser.add_argument("--epoch-list", type=int, nargs="+", default=[20, 40, 80, 120])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    d = np.load(args.graph_npz)
    x_rel = torch.from_numpy(d["x_rel"].astype(np.float32))
    e_sem = torch.from_numpy(d["e_sem"].astype(np.float32))
    game_ids = d["game_ids"]
    play_ids = d["play_ids"]
    node_names = d["node_names"]

    plays_df = pd.read_csv(args.plays_csv, usecols=["gameId", "playId", "epa", "playResult", "passResult"])
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yards = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
    y_breakdown = ((epa >= 1.5) | (yards >= 20.0)).astype(np.int64)
    y_complete = (meta["passResult"].astype(str) == "C").astype(np.int64).to_numpy()

    existing_rep = json.loads(args.existing_report.read_text())
    raw_baseline = existing_rep["target_task_defensive_breakdown"]["cv_5fold_results"]["Raw (x,y,s) + TULCA"]

    results_rows: List[Dict] = []
    best_score = -1.0
    best_epochs = 40
    best_X_sem = None
    best_state = None

    for ep in sorted(args.epoch_list):
        print(f"\n=== Evaluating Epoch Budget: {ep} ===")
        if ep == 40 and args.existing_sem_npz.exists() and args.ckpt_path.exists():
            print("  Reusing cached 40-epoch tensor & checkpoint ...")
            s40 = np.load(args.existing_sem_npz)
            X_sem = s40["X_semantic"].astype(np.float32)
            ckpt40 = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
            ssl_loss = float(ckpt40["metrics"]["loss_total"])
            state = ckpt40["model_state_dict"]
        else:
            X_sem, state, ssl_loss = train_and_extract_for_epochs(
                x_rel=x_rel,
                e_sem=e_sem,
                epochs=ep,
                batch_size=args.batch_size,
                lr=args.lr,
                mask_ratio=0.75,
                seed=args.seed,
                device=device,
            )

        metrics = evaluate_semantic_tensor(X_sem, y_breakdown, y_complete)
        row = {"epochs": ep, "best_ssl_loss": round(ssl_loss, 4), **metrics}
        results_rows.append(row)
        print("  Result:", json.dumps(row))

        # Composite selection score: Breakdown 5-fold ROC-AUC + 0.1 * CV Fisher-2D
        comp_score = metrics["bd_roc_auc"] + 0.1 * metrics["bd_cv_fisher_2d"]
        if comp_score > best_score:
            best_score = comp_score
            best_epochs = ep
            best_X_sem = X_sem
            best_state = state

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_epoch_sweep(results_rows, raw_baseline, args.out_dir / "6_epoch_sweep_comparison.png")

    # If a new epoch count beat 40 epochs, promote its 4D tensor, checkpoint, and regenerate VA figures!
    promoted = False
    if best_epochs != 40 and best_X_sem is not None and best_state is not None:
        print(f"\n[promote] Best epoch setting is {best_epochs} epochs! Updating semantic_4d_tensor.npz & VA plots ...")
        np.savez_compressed(
            args.existing_sem_npz,
            X_semantic=best_X_sem,
            game_ids=game_ids,
            play_ids=play_ids,
            node_names=node_names,
        )
        torch.save({"epoch": best_epochs, "model_state_dict": best_state}, args.ckpt_path)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(base / "tulca_analysis.py"),
                "--graph-npz",
                str(args.graph_npz),
                "--sem-npz",
                str(args.existing_sem_npz),
                "--plays-csv",
                str(args.plays_csv),
                "--out-dir",
                str(args.out_dir),
            ],
            check=True,
        )
        promoted = True

    sweep_report = {
        "dataset": "SHOTGUN + TRADITIONAL (ball_snap -> pass_arrived, N=5205)",
        "raw_baseline_5fold": raw_baseline,
        "epoch_results": results_rows,
        "best_epochs_selected": best_epochs,
        "promoted_to_default_outputs": promoted,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    rep_path = args.out_dir / "epoch_sweep_report.json"
    rep_path.write_text(json.dumps(sweep_report, indent=2, ensure_ascii=False))
    print(f"\n[done] Epoch sweep finished in {time.time() - t_start:.1f}s! Saved {rep_path}")
    print(json.dumps(sweep_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
