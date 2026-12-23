"""
Original SA-TDGFormer Multi-Angle Retraining Study & Head-to-Head Comparison
(`same_tactic_orig_satdgformer_study.py`).

Replaces the modified tactical-graph encoder (`Semantic SA-TDGFormer`) with the
authentic, original `SA-TDGFormer` learning method (`models.py` + `sample.py` +
`augmentations.py` + `train_and_extract.py`):
  - Input: raw normalized (x, y, speed) tensor (B, 3, 64, 14)
  - GnetBackbone: AGCN + TDCN (d_g = 256)
  - TnetBackbone: Factorized Spatio-Temporal Transformer (d_t = 256, patch_t=4)
  - Augmentations: augment_skeleton_weak / augment_skeleton_strong
  - Masking: sample_tube_or_block_mask (ratio = 0.80)
  - Loss: Symmetric InfoNCE + Asymmetric EMA Distillation + Masked Motion Prediction

Runs the exact same 5-angle within-same-tactic benchmark on No-Blitz (N = 2,492):
  Angle 1: Pretrained-All9985, Global-NoBlitz, Tactic-Scratch, Warm-Start,
           Zero-Leak 5-Fold Outcome-Aware FT (+ Direct D=512, Flat 512d, Gnet/Tnet diagnostics)
           + Clean vs Shift-Only (3yd) vs Shift (3yd)+Jitter (1yd) Robustness
           + TULCA mode attention (M_pos, M_time)
  Angle 2: Cumulative Time-Horizon curves (T1-4 -> T1-8 -> T1-12 -> T1-16)
  Angle 3: Asymmetric Entity-Subtensor Attribution (Full-14, No-Ball-13, Inside-9,
           Outside-4, Defense-7, Offense-6)
  Angle 4: Cross-Tactic Zero-Shot Transfer Matrices (4x4 Defense, 3x3 Offense,
           2x2 Warm-Start Encoder Specificity)
  Angle 5: Strict 1-to-1 Matched Tactical-Twin Cohort Divergence (3x1_Trips, 1High_Press)

Head-to-head comparisons are loaded directly from
`outputs/same_tactic_deep_retrain/deep_retrain_report.json` (Semantic SA-TDGFormer).

Outputs in `outputs/same_tactic_orig_satdgformer/`:
  - `orig_satdgformer_report.json`
  - `1_orig_vs_semantic_paradigms.png`
  - `2_orig_horizons_and_entities.png`
  - `3_orig_transfer_and_attention.png`
  - `4_orig_twins_and_latent.png`
"""

from __future__ import annotations

import json
import math
import random
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorly as tl
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from augmentations import (
    augment_skeleton_strong,
    augment_skeleton_weak,
    sample_tube_or_block_mask,
)
from models import FootballSATDGFormerSSL, build_football_satdgformer
from noblitz_comprehensive_experiments import prepare_graph_tensors
from sample import compute_motion_target
from same_tactic_deep_retrain_study import (
    DEF_SHELL_SHORT,
    DEF_SHELLS,
    HORIZONS,
    NODE_LABELS_SHORT,
    OFF_FORM_SHORT,
    OFF_FORMS,
    SUBSYSTEMS,
    TWIN_HORIZONS,
    build_matched_twins,
    fit_tulca,
    paired_cohens_d,
    supervised_contrastive_loss_fp32,
)
from same_tactic_success_vs_failure_study import classify_tactics
from tulca_analysis import compute_fisher_ratio_2d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
ALL_NPZ_PATH = BASE_DIR / "data/nfl_plays_T64.npz"
NB_NPZ_PATH = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
BEST_ALL_CKPT = BASE_DIR / "checkpoints/best_model.pt"
SEM_REPORT_PATH = BASE_DIR / "outputs/same_tactic_deep_retrain/deep_retrain_report.json"
SJ_NOISY_PATH = BASE_DIR / "outputs/same_tactic_deep_retrain/cache/noblitz_noisy_shift_jitter.npz"

OUT_DIR = BASE_DIR / "outputs/same_tactic_orig_satdgformer"
CKPT_DIR = OUT_DIR / "checkpoints"
CACHE_DIR = OUT_DIR / "cache"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return dev


def make_orig_model(device: torch.device, num_nodes: int = 14, num_frames: int = 64) -> FootballSATDGFormerSSL:
    return build_football_satdgformer(
        in_channels=3,
        num_nodes=num_nodes,
        num_frames=num_frames,
        d_g=256,
        d_t=256,
        proj_dim=128,
        tau=0.1,
        tnet_depth=4,
        tnet_heads=8,
        dropout=0.1,
    ).to(device)


def rescale_to_stats(
    x: np.ndarray,
    src_xy_rms: float, src_s_mean: float, src_s_std: float,
    dst_xy_rms: float, dst_s_mean: float, dst_s_std: float,
) -> np.ndarray:
    """Rescale (N, 3, T, V) tensor from src normalization stats to dst stats."""
    out = x.astype(np.float32).copy()
    out[:, 0:2] = out[:, 0:2] * (src_xy_rms / dst_xy_rms)
    s_raw = out[:, 2] * src_s_std + src_s_mean
    out[:, 2] = (s_raw - dst_s_mean) / dst_s_std
    return out


def build_shift_only_array(x_clean: np.ndarray, xy_rms: float, seed: int = 123) -> np.ndarray:
    """Pure global play translation N(0, 3.0 yd) with zero per-frame jitter."""
    out = x_clean.astype(np.float32).copy()
    N = out.shape[0]
    rng = np.random.default_rng(seed)
    shift_xy = rng.normal(0.0, 3.0 / xy_rms, size=(N, 2, 1, 1)).astype(np.float32)
    out[:, 0:2] = out[:, 0:2] + shift_xy
    return out


@torch.no_grad()
def extract_orig_4d_and_flat(
    model: FootballSATDGFormerSSL,
    x_np: np.ndarray,
    device: torch.device,
    use_online_gnet: bool = False,
    batch_size: int = 256,
    as_fp16: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract both:
      - X_4d_512 : (N, V=14, T=16, D=512) combining Gnet (256,16,14) + pooled Tnet (256,16,14)
      - h_fused  : (N, 512) exact train_and_extract.py flat vector
    """
    model.eval()
    use_bf16 = device.type == "cuda"
    N = x_np.shape[0]
    chunks_4d = []
    chunks_flat = []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(x_np[s:e].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feat_g = model.gnet(xb) if use_online_gnet else model.gnet_ema(xb)   # (B, 256, 16, 14)
            feat_t = model.tnet(xb)                                              # (B, 256, 64, 14)
            B, Dt, T, V = feat_t.shape
            feat_t_p = feat_t.view(B, Dt, 16, T // 16, V).mean(dim=3)            # (B, 256, 16, 14)
            f4d = torch.cat([feat_g, feat_t_p], dim=1).permute(0, 3, 2, 1).contiguous()  # (B, 14, 16, 512)
            h_fused = torch.cat([feat_g.mean(dim=(2, 3)), feat_t.mean(dim=(2, 3))], dim=-1)
        chunks_4d.append(f4d.to(torch.float16 if as_fp16 else torch.float32).cpu().numpy())
        chunks_flat.append(h_fused.float().cpu().numpy())
    return np.concatenate(chunks_4d, axis=0), np.concatenate(chunks_flat, axis=0).astype(np.float32)


def train_orig_ssl(
    tag: str,
    x_all: np.ndarray,
    idxs: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    mask_ratio: float = 0.80,
    ema_momentum: float = 0.996,
    warmup_epochs: int = 5,
    warmup_distill: float = 20.0,
    min_best_epoch: int = 15,
    seed: int = 42,
    weight_decay: float = 1e-4,
) -> Tuple[FootballSATDGFormerSSL, float, float]:
    """Exact original SA-TDGFormer SSL training loop following loop.py & train_and_extract.py."""
    t0 = time.time()
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    x_gpu = torch.from_numpy(x_all[idxs].astype(np.float32)).to(device)
    N = x_gpu.size(0)

    model = make_orig_model(device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / max(1, warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / max(1.0, warmup_distill))
        tot_sum = 0.0
        con_sum = 0.0
        dis_sum = 0.0
        mmp_sum = 0.0
        steps = 0
        perm = torch.randperm(N, device=device)

        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            x = x_gpu[idx]
            x_v1 = augment_skeleton_weak(x)
            x_v2 = augment_skeleton_strong(x)
            mask = sample_tube_or_block_mask(x_v2.shape, ratio=mask_ratio, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = model(x_v1, x_v2, mask, lambdas=(1.0, lam_distill, 1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            model.update_ema(momentum=ema_momentum)

            tot_sum += float(loss.item())
            con_sum += float(logs["con"])
            dis_sum += float(logs["distill"])
            mmp_sum += float(logs["mmp"])
            steps += 1

        scheduler.step()
        avg_loss = tot_sum / max(1, steps)
        if epoch >= min_best_epoch and avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) in (1, max(1, epochs // 2), epochs):
            print(
                f"    [{tag}] ep {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} "
                f"(c={con_sum/max(1,steps):.3f}, d={dis_sum/max(1,steps):.3f}, m={mmp_sum/max(1,steps):.3f}) | "
                f"best={best_loss:.4f} | {time.time()-t0:.1f}s"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_loss, time.time() - t0


def finetune_orig_outcome_aware_fold(
    x_clean: np.ndarray,
    x_shift: np.ndarray,
    x_sj: np.ndarray,
    global_state: Dict[str, torch.Tensor],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    y_tr_np: np.ndarray,
    epochs: int = 16,
    lr: float = 3.5e-4,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-leakage outcome-aware semi-supervised fine-tuning on a SINGLE train fold
    using original SA-TDGFormer backbones + MMP physics regularizer.
    Returns: (X_tr_4d, X_te_4d, X_te_shift_4d, X_te_sj_4d, direct_head_prob_te)
    """
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    model = make_orig_model(device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})

    for p in model.parameters():
        p.requires_grad = False
    for m in [
        model.gnet.blocks[4:],
        model.tnet.blocks[2:],
        model.tnet.norm_out,
        model.tnet.upsample,
        model.motion_decoder,
    ]:
        for p in m.parameters():
            p.requires_grad = True

    cls_head = nn.Linear(512, 1).to(device)
    sup_proj = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 64)).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(cls_head.parameters()) + list(sup_proj.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    x_tr_gpu = torch.from_numpy(x_clean[tr_idx].astype(np.float32)).to(device)
    y_tr_gpu = torch.from_numpy(y_tr_np.astype(np.float32)).to(device)
    N_tr = x_tr_gpu.size(0)

    n_pos = float(max(1.0, y_tr_np.sum()))
    n_neg = float(max(1.0, len(y_tr_np) - y_tr_np.sum()))
    pos_weight = torch.tensor([n_neg / n_pos], device=device, dtype=torch.float32)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for _ in range(epochs):
        model.train()
        cls_head.train()
        sup_proj.train()
        perm = torch.randperm(N_tr, device=device)

        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            xb = x_tr_gpu[idx]
            yb = y_tr_gpu[idx]
            x_aug = augment_skeleton_weak(xb)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                fg = model.gnet(x_aug)                  # (B, 256, 16, 14)
                ft = model.tnet(x_aug)                  # (B, 256, 64, 14)
                pred_mot = model.motion_decoder(ft)     # (B, 3, 64, 14)

            fg_f = fg.float()
            ft_f = ft.float()
            h_fused = torch.cat([fg_f.mean(dim=(2, 3)), ft_f.mean(dim=(2, 3))], dim=-1)
            loss_bce = bce_fn(cls_head(h_fused).squeeze(-1), yb)
            z_sup = F.normalize(sup_proj(h_fused), dim=-1)
            loss_supcon = supervised_contrastive_loss_fp32(z_sup, yb, tau=0.15)
            target_mot = compute_motion_target(xb.float(), delta=1)
            loss_mmp = F.mse_loss(pred_mot.float(), target_mot)

            loss = 1.0 * loss_bce + 0.5 * loss_supcon + 0.35 * loss_mmp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

        scheduler.step()

    X_tr_4d, _ = extract_orig_4d_and_flat(model, x_clean[tr_idx], device, use_online_gnet=True, as_fp16=False)
    X_te_4d, h_te_flat = extract_orig_4d_and_flat(model, x_clean[te_idx], device, use_online_gnet=True, as_fp16=False)
    X_te_shift_4d, _ = extract_orig_4d_and_flat(model, x_shift[te_idx], device, use_online_gnet=True, as_fp16=False)
    X_te_sj_4d, _ = extract_orig_4d_and_flat(model, x_sj[te_idx], device, use_online_gnet=True, as_fp16=False)

    cls_head.eval()
    with torch.no_grad():
        prob_te = torch.sigmoid(cls_head(torch.from_numpy(h_te_flat).to(device)).squeeze(-1)).cpu().numpy()

    return X_tr_4d, X_te_4d, X_te_shift_4d, X_te_sj_4d, prob_te


def fold_pca_feature_mode(
    X_tr: np.ndarray,
    X_others: List[np.ndarray],
    n_comp: int = 32,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Exact, fast covariance PCA fitted strictly on X_tr along the feature mode (last axis).
    Zero leakage: mean and projection matrix come solely from X_tr.
    """
    D = X_tr.shape[-1]
    if n_comp is None or D <= n_comp:
        return X_tr, X_others

    flat_tr = np.asarray(X_tr, dtype=np.float32).reshape(-1, D)
    mu = flat_tr.mean(axis=0, keepdims=True)
    # Compute covariance in float64 using fast PyTorch GPU matmul when available
    if torch.cuda.is_available():
        with torch.no_grad():
            t = torch.from_numpy(flat_tr - mu).cuda()
            cov = (t.T @ t) / max(1, t.shape[0] - 1)
            _, eigvecs = torch.linalg.eigh(cov.double())
            W = eigvecs[:, -n_comp:].flip(dims=[1]).float().cpu().numpy()  # (D, n_comp)
    else:
        xc = (flat_tr - mu).astype(np.float64)
        cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
        _, eigvecs = np.linalg.eigh(cov)
        W = eigvecs[:, -n_comp:][:, ::-1].astype(np.float32)

    out_tr = ((flat_tr - mu) @ W).reshape(*X_tr.shape[:-1], n_comp).astype(np.float32)
    outs = []
    for Xo in X_others:
        fl = np.asarray(Xo, dtype=np.float32).reshape(-1, D)
        outs.append(((fl - mu) @ W).reshape(*Xo.shape[:-1], n_comp).astype(np.float32))
    return out_tr, outs


def eval_single_fold_orig_tulca(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    X_te_shift_raw: Optional[np.ndarray] = None,
    X_te_sj_raw: Optional[np.ndarray] = None,
    pca_dim: Optional[int] = 32,
    core_max: int = 4,
    seed: int = 42,
    return_pts: bool = False,
) -> Dict:
    X_tr_f = np.asarray(X_tr_raw, dtype=np.float32)
    X_te_f = np.asarray(X_te_raw, dtype=np.float32)
    mu = X_tr_f.mean(axis=0, keepdims=True)
    sd = X_tr_f.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)

    X_tr_s = (X_tr_f - mu) / sd
    others = [(X_te_f - mu) / sd]
    has_sh = X_te_shift_raw is not None
    has_sj = X_te_sj_raw is not None
    if has_sh:
        others.append((np.asarray(X_te_shift_raw, dtype=np.float32) - mu) / sd)
    if has_sj:
        others.append((np.asarray(X_te_sj_raw, dtype=np.float32) - mu) / sd)

    X_tr_p, others_p = fold_pca_feature_mode(X_tr_s, others, n_comp=pca_dim)
    X_te_p = others_p[0]

    tm = fit_tulca(X_tr_p, y_tr, core_max=core_max)
    F_tr = tl.unfold(tm.transform(X_tr_p), 0)
    F_te = tl.unfold(tm.transform(X_te_p), 0)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y_tr)
    prob = clf.predict_proba(F_te)[:, 1]
    pts_te = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)

    ep = np.sum(tm.Ms_[0] ** 2, axis=1)
    et = np.sum(tm.Ms_[1] ** 2, axis=1)
    out = {
        "roc": float(roc_auc_score(y_te, prob)),
        "pr": float(average_precision_score(y_te, prob)),
        "fisher": float(compute_fisher_ratio_2d(pts_te, y_te)),
        "m_pos_energy": (ep / max(ep.sum(), 1e-12)).tolist(),
        "m_time_energy": (et / max(et.sum(), 1e-12)).tolist(),
    }
    ptr = 1
    if has_sh:
        F_sh = tl.unfold(tm.transform(others_p[ptr]), 0)
        out["shift_roc"] = float(roc_auc_score(y_te, clf.predict_proba(F_sh)[:, 1]))
        ptr += 1
    if has_sj:
        F_sj = tl.unfold(tm.transform(others_p[ptr]), 0)
        out["sj_roc"] = float(roc_auc_score(y_te, clf.predict_proba(F_sj)[:, 1]))
    if return_pts:
        out["pts_te"] = pts_te.astype(np.float32)
        out["y_te"] = y_te.astype(np.int64)
    return out


def eval_cv5_orig_tulca(
    X: np.ndarray,
    y: np.ndarray,
    X_shift: Optional[np.ndarray] = None,
    X_sj: Optional[np.ndarray] = None,
    pca_dim: Optional[int] = 32,
    core_max: int = 4,
    seed: int = 42,
    save_fold0_pts: bool = False,
    return_attn: bool = False,
) -> Tuple[Dict, Optional[Tuple[np.ndarray, np.ndarray]], Optional[Dict[str, List[float]]]]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, fishers, sh_rocs, sj_rocs = [], [], [], [], []
    mpos_list, mtime_list = [], []
    fold0_pts = None

    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        res = eval_single_fold_orig_tulca(
            X[tr], X[te], y[tr], y[te],
            X_te_shift_raw=X_shift[te] if X_shift is not None else None,
            X_te_sj_raw=X_sj[te] if X_sj is not None else None,
            pca_dim=pca_dim, core_max=core_max, seed=seed,
            return_pts=(save_fold0_pts and k == 0),
        )
        rocs.append(res["roc"])
        prs.append(res["pr"])
        fishers.append(res["fisher"])
        if X_shift is not None:
            sh_rocs.append(res["shift_roc"])
        if X_sj is not None:
            sj_rocs.append(res["sj_roc"])
        if return_attn:
            mpos_list.append(res["m_pos_energy"])
            mtime_list.append(res["m_time_energy"])
        if save_fold0_pts and k == 0:
            fold0_pts = (res["pts_te"], res["y_te"])

    summary = {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_roc_std": round(float(np.std(rocs)), 4),
        "cv5_pr_auc": round(float(np.mean(prs)), 4),
        "cv5_unseen_2d_fisher": round(float(np.mean(fishers)), 4),
    }
    if X_shift is not None:
        summary["cv5_shift_only_roc_auc"] = round(float(np.mean(sh_rocs)), 4)
        summary["shift_drop"] = round(float(np.mean(rocs) - np.mean(sh_rocs)), 4)
    if X_sj is not None:
        summary["cv5_noisy_roc_auc"] = round(float(np.mean(sj_rocs)), 4)
        summary["noise_drop"] = round(float(np.mean(rocs) - np.mean(sj_rocs)), 4)

    attn = None
    if return_attn:
        attn = {
            "m_pos": [round(float(v), 5) for v in np.mean(mpos_list, axis=0)],
            "m_time": [round(float(v), 5) for v in np.mean(mtime_list, axis=0)],
        }
    return summary, fold0_pts, attn


def eval_cv5_flat_lr(
    H: np.ndarray,
    y: np.ndarray,
    H_shift: Optional[np.ndarray] = None,
    H_sj: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, sh_rocs, sj_rocs = [], [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        sc = StandardScaler().fit(H[tr])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(sc.transform(H[tr]), y[tr])
        p = clf.predict_proba(sc.transform(H[te]))[:, 1]
        rocs.append(float(roc_auc_score(y[te], p)))
        prs.append(float(average_precision_score(y[te], p)))
        if H_shift is not None:
            sh_rocs.append(float(roc_auc_score(y[te], clf.predict_proba(sc.transform(H_shift[te]))[:, 1])))
        if H_sj is not None:
            sj_rocs.append(float(roc_auc_score(y[te], clf.predict_proba(sc.transform(H_sj[te]))[:, 1])))
    out = {
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_roc_std": round(float(np.std(rocs)), 4),
        "cv5_pr_auc": round(float(np.mean(prs)), 4),
    }
    if H_shift is not None:
        out["cv5_shift_only_roc_auc"] = round(float(np.mean(sh_rocs)), 4)
    if H_sj is not None:
        out["cv5_noisy_roc_auc"] = round(float(np.mean(sj_rocs)), 4)
    return out


def eval_zero_shot_transfer_matrix_orig(
    X: np.ndarray,
    y: np.ndarray,
    groups: List[str],
    group_series: np.ndarray,
    pca_dim: int = 32,
    core_max: int = 4,
    seed: int = 42,
) -> Dict:
    G = len(groups)
    mat = np.zeros((G, G), dtype=np.float64)
    for i, ga in enumerate(groups):
        ia = np.flatnonzero(group_series == ga)
        Xa, ya = X[ia].astype(np.float32), y[ia]
        diag_res, _, _ = eval_cv5_orig_tulca(Xa, ya, pca_dim=pca_dim, core_max=core_max, seed=seed)
        mat[i, i] = diag_res["cv5_roc_auc"]

        mu = Xa.mean(axis=0, keepdims=True)
        sd = np.where(Xa.std(axis=0, keepdims=True) < 1e-8, 1.0, Xa.std(axis=0, keepdims=True))
        Xa_s = (Xa - mu) / sd
        other_list = []
        other_keys = []
        for j, gb in enumerate(groups):
            if i == j:
                continue
            ib = np.flatnonzero(group_series == gb)
            other_list.append((X[ib].astype(np.float32) - mu) / sd)
            other_keys.append((j, ib))

        Xa_p, others_p = fold_pca_feature_mode(Xa_s, other_list, n_comp=pca_dim)
        tm = fit_tulca(Xa_p, ya, core_max=core_max)
        F_a = tl.unfold(tm.transform(Xa_p), 0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_a, ya)
        for (j, ib), Xb_p in zip(other_keys, others_p):
            F_b = tl.unfold(tm.transform(Xb_p), 0)
            mat[i, j] = float(roc_auc_score(y[ib], clf.predict_proba(F_b)[:, 1]))

    off_mask = ~np.eye(G, dtype=bool)
    return {
        "groups": groups,
        "matrix": np.round(mat, 4).tolist(),
        "mean_diag": round(float(mat[np.eye(G, dtype=bool)].mean()), 4),
        "mean_offdiag": round(float(mat[off_mask].mean()), 4),
        "generalization_gap": round(float(mat[np.eye(G, dtype=bool)].mean() - mat[off_mask].mean()), 4),
    }


def load_or_extract_cache(
    cache_path: Path,
    model_fn,
    x_clean: np.ndarray,
    x_shift: np.ndarray,
    x_sj: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    if cache_path.exists():
        z = np.load(cache_path)
        return (
            z["X_clean"], z["X_shift"], z["X_sj"],
            z["H_clean"], z["H_shift"], z["H_sj"],
            float(z["train_sec"]), float(z["best_loss"]),
        )
    model, best_loss, train_sec = model_fn()
    Xc, Hc = extract_orig_4d_and_flat(model, x_clean, device, use_online_gnet=False, as_fp16=True)
    Xsh, Hsh = extract_orig_4d_and_flat(model, x_shift, device, use_online_gnet=False, as_fp16=True)
    Xsj, Hsj = extract_orig_4d_and_flat(model, x_sj, device, use_online_gnet=False, as_fp16=True)
    np.savez_compressed(
        cache_path,
        X_clean=Xc, X_shift=Xsh, X_sj=Xsj,
        H_clean=Hc, H_shift=Hsh, H_sj=Hsj,
        train_sec=train_sec, best_loss=best_loss,
    )
    del model
    torch.cuda.empty_cache()
    return Xc, Xsh, Xsj, Hc, Hsh, Hsj, train_sec, best_loss


def main() -> None:
    t_start = time.time()
    for d in (OUT_DIR, CKPT_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    device = get_device()
    print(f"=== Original SA-TDGFormer Multi-Angle Retraining Study | device={device} ===")

    # -------------------------------------------------------------------------
    # STEP 1: Load data, shift-only & shift+jitter arrays, Pretrained & Global
    # -------------------------------------------------------------------------
    print("\n[Step 1] Loading No-Blitz raw (x,y,s) tensors & noise stress-test sets...")
    z_nb = np.load(NB_NPZ_PATH)
    z_all = np.load(ALL_NPZ_PATH)
    z_sj = np.load(SJ_NOISY_PATH)
    assert np.array_equal(z_nb["game_ids"].astype(np.int64), z_sj["game_ids"].astype(np.int64))

    nb_xy_rms, nb_s_mean, nb_s_std = float(z_nb["xy_rms"]), float(z_nb["s_mean"]), float(z_nb["s_std"])
    all_xy_rms, all_s_mean, all_s_std = float(z_all["xy_rms"]), float(z_all["s_mean"]), float(z_all["s_std"])

    x_clean = z_nb["data"].astype(np.float32)    # (2492, 3, 64, 14)
    x_sj = z_sj["data"].astype(np.float32)       # exact ±3yd shift + ±1yd jitter from prev study

    shift_path = CACHE_DIR / "noblitz_shift_only_3yd.npz"
    if shift_path.exists():
        x_shift = np.load(shift_path)["data"].astype(np.float32)
    else:
        x_shift = build_shift_only_array(x_clean, nb_xy_rms, seed=123)
        save_dict = {k: z_nb[k] for k in z_nb.files}
        save_dict["data"] = x_shift
        np.savez_compressed(shift_path, **save_dict)

    # Physical yards array for matched twin construction + Raw baseline tensors
    arr_yd = x_clean.copy()
    arr_yd[:, 0:2] *= nb_xy_rms
    b_nb = prepare_graph_tensors(NB_NPZ_PATH, "full_14")
    b_nb_sj = prepare_graph_tensors(SJ_NOISY_PATH, "full_14")
    b_nb_sh = prepare_graph_tensors(shift_path, "full_14")
    X_raw = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sh = np.transpose(b_nb_sh["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sj = np.transpose(b_nb_sj["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)

    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    tactics_df = classify_tactics(NB_NPZ_PATH)
    meta = tactics_df.merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult"]],
        on=["gameId", "playId"],
        how="left",
    )
    assert np.array_equal(meta["gameId"].to_numpy(np.int64), z_nb["game_ids"].astype(np.int64))
    y_bd = ((pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0) >= 1.5)
            | (pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0) >= 20.0)).to_numpy(dtype=np.int64)
    N_all = len(y_bd)
    print(f"  Loaded N={N_all}, BD={int(y_bd.sum())} ({100.0*y_bd.mean():.1f}%)")

    # Load previous Semantic SA-TDGFormer report for head-to-head comparison
    sem_report = json.load(open(SEM_REPORT_PATH, "r", encoding="utf-8"))

    # 1A. Existing Pretrained All-9985 original SA-TDGFormer checkpoint (rescaled to All9985 stats!)
    print("  Extracting Orig_Pretrained_All9985 embeddings (rescaled to nfl_plays_T64.npz stats)...")
    def _load_pretrained():
        m = make_orig_model(device)
        ck = torch.load(BEST_ALL_CKPT, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        return m, float(ck["metrics"]["loss_total"]), 0.0

    x_clean_a = rescale_to_stats(x_clean, nb_xy_rms, nb_s_mean, nb_s_std, all_xy_rms, all_s_mean, all_s_std)
    x_shift_a = rescale_to_stats(x_shift, nb_xy_rms, nb_s_mean, nb_s_std, all_xy_rms, all_s_mean, all_s_std)
    x_sj_a = rescale_to_stats(x_sj, nb_xy_rms, nb_s_mean, nb_s_std, all_xy_rms, all_s_mean, all_s_std)

    Xp_c, Xp_sh, Xp_sj, Hp_c, Hp_sh, Hp_sj, _, pre_loss = load_or_extract_cache(
        CACHE_DIR / "orig_pretrained_all9985.npz", _load_pretrained, x_clean_a, x_shift_a, x_sj_a, device
    )
    pre_cv5, _, _ = eval_cv5_orig_tulca(Xp_c, y_bd, X_shift=Xp_sh, X_sj=Xp_sj)
    pre_flat = eval_cv5_flat_lr(Hp_c, y_bd, H_shift=Hp_sh, H_sj=Hp_sj)
    print(f"  Orig_Pretrained_All9985 Global ROC={pre_cv5['cv5_roc_auc']:.4f} | Shift={pre_cv5['cv5_shift_only_roc_auc']:.4f} | SJ={pre_cv5['cv5_noisy_roc_auc']:.4f} | Flat512={pre_flat['cv5_roc_auc']:.4f}")

    # 1B. Train & cache Global No-Blitz Original SA-TDGFormer checkpoint
    global_ckpt_path = CKPT_DIR / "orig_global_noblitz_ssl.pt"
    def _train_global():
        print("  Training Orig_Global_NoBlitz SSL (60 epochs, batch=128, mask=0.80)...")
        m, bl, ts = train_orig_ssl(
            "Orig_Global_NoBlitz", x_clean, np.arange(N_all),
            epochs=60, lr=1.0e-3, batch_size=128,
            init_state=None, mask_ratio=0.80, ema_momentum=0.996,
            warmup_epochs=5, warmup_distill=20.0, min_best_epoch=15, seed=42,
        )
        torch.save({k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, global_ckpt_path)
        return m, bl, ts

    Xg_c, Xg_sh, Xg_sj, Hg_c, Hg_sh, Hg_sj, glob_sec, glob_loss = load_or_extract_cache(
        CACHE_DIR / "orig_global_noblitz.npz", _train_global, x_clean, x_shift, x_sj, device
    )
    if not global_ckpt_path.exists():
        # Should not happen unless cache existed without ckpt
        raise FileNotFoundError(f"Missing checkpoint {global_ckpt_path}")
    global_state = torch.load(global_ckpt_path, map_location="cpu", weights_only=False)

    g_cv5, _, _ = eval_cv5_orig_tulca(Xg_c, y_bd, X_shift=Xg_sh, X_sj=Xg_sj)
    g_flat = eval_cv5_flat_lr(Hg_c, y_bd, H_shift=Hg_sh, H_sj=Hg_sj)
    raw_glob_cv5, _, _ = eval_cv5_orig_tulca(X_raw, y_bd, X_shift=X_raw_sh, X_sj=X_raw_sj, pca_dim=None)
    print(f"  Orig_Global_NoBlitz Global ROC={g_cv5['cv5_roc_auc']:.4f} | Shift={g_cv5['cv5_shift_only_roc_auc']:.4f} | SJ={g_cv5['cv5_noisy_roc_auc']:.4f} | Flat512={g_flat['cv5_roc_auc']:.4f} | Raw={raw_glob_cv5['cv5_roc_auc']:.4f}")

    cohorts: List[Tuple[str, str, np.ndarray]] = [
        ("3x1_Trips", "3x1 Trips (Same Offense)", np.flatnonzero((meta["off_form"] == "3x1_Trips").to_numpy())),
        ("1High_Press", "1H-Press Cov1 (Same Def Man)", np.flatnonzero((meta["def_shell"] == "1High_Press (Cov1/P3)").to_numpy())),
        ("2High_Off", "2H-Off Cov4 (Same Def Zone)", np.flatnonzero((meta["def_shell"] == "2High_Off (Cov4/T2)").to_numpy())),
        ("3x1_Trips_x_2High", "3x1 × 2-High (Exact Matchup)", np.flatnonzero(((meta["off_form"] == "3x1_Trips") & (meta["shell_2"] == "2-High")).to_numpy())),
    ]

    report: Dict = {
        "global_summary": {
            "raw_noblitz_cv5": raw_glob_cv5,
            "orig_pretrained_all9985": {"pre_loss": round(pre_loss, 4), "tulca_cv5": pre_cv5, "flat_512d_lr": pre_flat},
            "orig_global_noblitz": {"train_sec": round(glob_sec, 1), "best_loss": round(glob_loss, 4), "tulca_cv5": g_cv5, "flat_512d_lr": g_flat},
            "semantic_global_base_ref": sem_report["global_base_ssl"]["cv5_global"],
        },
        "angle1_paradigms": {},
        "angle1_diagnostics": {},
        "angle1_attention": {},
        "angle2_horizons": {},
        "angle3_entity_subtensors": {},
        "angle4_transfer": {},
        "angle5_matched_twins": {},
        "head_to_head_vs_semantic": {},
    }

    saved_plot_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    warm_ckpts_transfer: Dict[str, Dict[str, torch.Tensor]] = {}
    warm_tensors_by_cohort: Dict[str, np.ndarray] = {}

    # -------------------------------------------------------------------------
    # STEP 2 & 3: Angle 1 (Paradigms + Diagnostics), Angle 2, Angle 3
    # -------------------------------------------------------------------------
    for c_idx, (ckey, clbl, idxs) in enumerate(cohorts):
        y_c = y_bd[idxs]
        print(f"\n[Cohort {c_idx+1}/4] {ckey} | N={len(idxs)}, BD={int(y_c.sum())} ({100.0*y_c.mean():.1f}%)")

        # Raw baseline (now with Shift-Only too!)
        res_raw, _, _ = eval_cv5_orig_tulca(X_raw[idxs], y_c, X_shift=X_raw_sh[idxs], X_sj=X_raw_sj[idxs], pca_dim=None)

        # 1. Pretrained All-9985
        res_pre, _, _ = eval_cv5_orig_tulca(Xp_c[idxs], y_c, X_shift=Xp_sh[idxs], X_sj=Xp_sj[idxs])
        res_pre_flat = eval_cv5_flat_lr(Hp_c[idxs], y_c, H_shift=Hp_sh[idxs], H_sj=Hp_sj[idxs])

        # 2. Global No-Blitz (+ diagnostics: Flat 512d, Direct D=512 TULCA, Gnet-only, Tnet-only)
        res_glob, glob_pts0, glob_attn = eval_cv5_orig_tulca(
            Xg_c[idxs], y_c, X_shift=Xg_sh[idxs], X_sj=Xg_sj[idxs],
            save_fold0_pts=(ckey == "3x1_Trips_x_2High"), return_attn=True,
        )
        res_glob_flat = eval_cv5_flat_lr(Hg_c[idxs], y_c, H_shift=Hg_sh[idxs], H_sj=Hg_sj[idxs])
        res_glob_d512, _, _ = eval_cv5_orig_tulca(Xg_c[idxs], y_c, pca_dim=None)
        res_glob_gnet, _, _ = eval_cv5_orig_tulca(Xg_c[idxs, :, :, :256], y_c, pca_dim=32)
        res_glob_tnet, _, _ = eval_cv5_orig_tulca(Xg_c[idxs, :, :, 256:], y_c, pca_dim=32)

        # 3. Tactic-Scratch Original SSL
        scr_ckpt = CKPT_DIR / f"orig_scratch_{ckey}.pt"
        def _train_scr():
            m, bl, ts = train_orig_ssl(
                f"Orig_Scratch_{ckey}", x_clean, idxs,
                epochs=50, lr=1.0e-3, batch_size=128,
                init_state=None, mask_ratio=0.80, ema_momentum=0.992,
                warmup_epochs=4, warmup_distill=15.0, min_best_epoch=10, seed=42 + c_idx,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, scr_ckpt)
            return m, bl, ts

        Xs_c, Xs_sh, Xs_sj, Hs_c, Hs_sh, Hs_sj, scr_sec, scr_loss = load_or_extract_cache(
            CACHE_DIR / f"orig_scratch_{ckey}.npz", _train_scr, x_clean[idxs], x_shift[idxs], x_sj[idxs], device
        )
        res_scr, _, _ = eval_cv5_orig_tulca(Xs_c, y_c, X_shift=Xs_sh, X_sj=Xs_sj)
        res_scr_flat = eval_cv5_flat_lr(Hs_c, y_c)
        res_scr["train_sec"] = round(scr_sec, 1)
        res_scr["best_loss"] = round(scr_loss, 4)
        res_scr["flat_512d_roc_auc"] = res_scr_flat["cv5_roc_auc"]

        # 4. Warm-Start Tactic Original SSL
        wm_ckpt = CKPT_DIR / f"orig_warmstart_{ckey}.pt"
        def _train_wm():
            m, bl, ts = train_orig_ssl(
                f"Orig_WarmStart_{ckey}", x_clean, idxs,
                epochs=30, lr=3.0e-4, batch_size=128,
                init_state=global_state, mask_ratio=0.80, ema_momentum=0.990,
                warmup_epochs=3, warmup_distill=8.0, min_best_epoch=5, seed=142 + c_idx,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, wm_ckpt)
            return m, bl, ts

        Xw_c, Xw_sh, Xw_sj, Hw_c, Hw_sh, Hw_sj, wm_sec, wm_loss = load_or_extract_cache(
            CACHE_DIR / f"orig_warmstart_{ckey}.npz", _train_wm, x_clean[idxs], x_shift[idxs], x_sj[idxs], device
        )
        if ckey in ("1High_Press", "2High_Off"):
            warm_ckpts_transfer[ckey] = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
        warm_tensors_by_cohort[ckey] = Xw_c

        res_wm, wm_pts0, wm_attn = eval_cv5_orig_tulca(
            Xw_c, y_c, X_shift=Xw_sh, X_sj=Xw_sj,
            save_fold0_pts=(ckey == "3x1_Trips_x_2High"), return_attn=True,
        )
        res_wm_flat = eval_cv5_flat_lr(Hw_c, y_c)
        res_wm["train_sec"] = round(wm_sec, 1)
        res_wm["best_loss"] = round(wm_loss, 4)
        res_wm["flat_512d_roc_auc"] = res_wm_flat["cv5_roc_auc"]

        # 5. Zero-Leak 5-Fold Outcome-Aware Semi-Supervised FT
        print(f"    [Orig_Outcome_Aware_FT] running 5-fold zero-leak FT for {ckey}...")
        t_oa = time.time()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oa_rocs, oa_prs, oa_fish, oa_sh, oa_sj, oa_head = [], [], [], [], [], []
        oa_mpos, oa_mtime = [], []
        oa_horiz: Dict[int, List[float]] = {h: [] for h in HORIZONS}
        oa_horiz_f: Dict[int, List[float]] = {h: [] for h in HORIZONS}
        oa_sub: Dict[str, List[float]] = {k: [] for k in SUBSYSTEMS}
        oa_sub_f: Dict[str, List[float]] = {k: [] for k in SUBSYSTEMS}
        oa_pts0 = None

        for fold_k, (tr, te) in enumerate(skf.split(np.zeros(len(y_c)), y_c)):
            Xtr_k, Xte_k, Xsh_k, Xsj_k, ph_k = finetune_orig_outcome_aware_fold(
                x_clean, x_shift, x_sj, global_state,
                idxs[tr], idxs[te], y_c[tr],
                epochs=16, lr=3.5e-4, batch_size=128, seed=42 + fold_k + c_idx * 10,
            )
            oa_head.append(float(roc_auc_score(y_c[te], ph_k)))
            fr = eval_single_fold_orig_tulca(
                Xtr_k, Xte_k, y_c[tr], y_c[te],
                X_te_shift_raw=Xsh_k, X_te_sj_raw=Xsj_k,
                pca_dim=32, core_max=4, seed=42,
                return_pts=(ckey == "3x1_Trips_x_2High" and fold_k == 0),
            )
            oa_rocs.append(fr["roc"])
            oa_prs.append(fr["pr"])
            oa_fish.append(fr["fisher"])
            oa_sh.append(fr["shift_roc"])
            oa_sj.append(fr["sj_roc"])
            oa_mpos.append(fr["m_pos_energy"])
            oa_mtime.append(fr["m_time_energy"])
            if ckey == "3x1_Trips_x_2High" and fold_k == 0:
                oa_pts0 = (fr["pts_te"], fr["y_te"])

            for h in HORIZONS:
                if h == 16:
                    oa_horiz[h].append(fr["roc"])
                    oa_horiz_f[h].append(fr["fisher"])
                else:
                    hr = eval_single_fold_orig_tulca(Xtr_k[:, :, :h, :], Xte_k[:, :, :h, :], y_c[tr], y_c[te], pca_dim=32, core_max=4, seed=42)
                    oa_horiz[h].append(hr["roc"])
                    oa_horiz_f[h].append(hr["fisher"])

            for sk, v_idx in SUBSYSTEMS.items():
                if sk == "Full-14":
                    oa_sub[sk].append(fr["roc"])
                    oa_sub_f[sk].append(fr["fisher"])
                else:
                    sr = eval_single_fold_orig_tulca(Xtr_k[:, v_idx, :, :], Xte_k[:, v_idx, :, :], y_c[tr], y_c[te], pca_dim=32, core_max=4, seed=42)
                    oa_sub[sk].append(sr["roc"])
                    oa_sub_f[sk].append(sr["fisher"])

        res_oa = {
            "n": int(len(y_c)),
            "n_pos": int((y_c == 1).sum()),
            "cv5_roc_auc": round(float(np.mean(oa_rocs)), 4),
            "cv5_roc_std": round(float(np.std(oa_rocs)), 4),
            "cv5_pr_auc": round(float(np.mean(oa_prs)), 4),
            "cv5_unseen_2d_fisher": round(float(np.mean(oa_fish)), 4),
            "cv5_shift_only_roc_auc": round(float(np.mean(oa_sh)), 4),
            "shift_drop": round(float(np.mean(oa_rocs) - np.mean(oa_sh)), 4),
            "cv5_noisy_roc_auc": round(float(np.mean(oa_sj)), 4),
            "noise_drop": round(float(np.mean(oa_rocs) - np.mean(oa_sj)), 4),
            "direct_head_cv5_roc_auc": round(float(np.mean(oa_head)), 4),
            "train_sec": round(time.time() - t_oa, 1),
        }

        if ckey == "3x1_Trips_x_2High":
            saved_plot_pts["Orig_Global"] = glob_pts0
            saved_plot_pts["Orig_WarmStart"] = wm_pts0
            saved_plot_pts["Orig_Outcome_Aware_FT"] = oa_pts0

        report["angle1_paradigms"][ckey] = {
            "label": clbl,
            "Raw_TULCA": res_raw,
            "Rule_TULCA_ref": sem_report["angle1_paradigms"][ckey]["Rule_TULCA"],
            "Orig_Pretrained_All9985": res_pre,
            "Orig_Global_NoBlitz": res_glob,
            "Orig_Tactic_Scratch": res_scr,
            "Orig_WarmStart_Tactic": res_wm,
            "Orig_Outcome_Aware_FT": res_oa,
        }
        report["angle1_diagnostics"][ckey] = {
            "Orig_Pretrained_Flat512_LR": res_pre_flat,
            "Orig_Global_Flat512_LR": res_glob_flat,
            "Orig_Global_Direct_D512_TULCA": res_glob_d512,
            "Orig_Global_Gnet_Only_TULCA": res_glob_gnet,
            "Orig_Global_Tnet_Only_TULCA": res_glob_tnet,
        }
        report["angle1_attention"][ckey] = {
            "Orig_Global_NoBlitz": glob_attn,
            "Orig_WarmStart_Tactic": wm_attn,
            "Orig_Outcome_Aware_FT": {
                "m_pos": [round(float(v), 5) for v in np.mean(oa_mpos, axis=0)],
                "m_time": [round(float(v), 5) for v in np.mean(oa_mtime, axis=0)],
            },
        }

        # Angle 2: Horizons
        h_dict: Dict[str, Dict] = {}
        for h in HORIZONS:
            r_h, _, _ = eval_cv5_orig_tulca(X_raw[idxs, :, :h, :], y_c, pca_dim=None)
            g_h, _, _ = eval_cv5_orig_tulca(Xg_c[idxs, :, :h, :], y_c, pca_dim=32)
            w_h, _, _ = eval_cv5_orig_tulca(Xw_c[:, :, :h, :], y_c, pca_dim=32)
            h_dict[f"T1-{h}"] = {
                "Raw_TULCA": r_h,
                "Orig_Global_NoBlitz": g_h,
                "Orig_WarmStart_Tactic": w_h,
                "Orig_Outcome_Aware_FT": {
                    "cv5_roc_auc": round(float(np.mean(oa_horiz[h])), 4),
                    "cv5_unseen_2d_fisher": round(float(np.mean(oa_horiz_f[h])), 4),
                },
            }
        report["angle2_horizons"][ckey] = h_dict

        # Angle 3: Entity Subtensors
        s_dict: Dict[str, Dict] = {}
        for sk, v_idx in SUBSYSTEMS.items():
            r_s, _, _ = eval_cv5_orig_tulca(X_raw[idxs][:, v_idx, :, :], y_c, pca_dim=None)
            g_s, _, _ = eval_cv5_orig_tulca(Xg_c[idxs][:, v_idx, :, :], y_c, pca_dim=32)
            w_s, _, _ = eval_cv5_orig_tulca(Xw_c[:, v_idx, :, :], y_c, pca_dim=32)
            s_dict[sk] = {
                "Raw_TULCA": r_s,
                "Orig_Global_NoBlitz": g_s,
                "Orig_WarmStart_Tactic": w_s,
                "Orig_Outcome_Aware_FT": {
                    "cv5_roc_auc": round(float(np.mean(oa_sub[sk])), 4),
                    "cv5_unseen_2d_fisher": round(float(np.mean(oa_sub_f[sk])), 4),
                },
            }
        report["angle3_entity_subtensors"][ckey] = s_dict

        # Head-to-head delta vs Semantic SA-TDGFormer
        sr_c = sem_report["angle1_paradigms"][ckey]
        report["head_to_head_vs_semantic"][ckey] = {
            "Global_Orig_minus_Sem": round(res_glob["cv5_roc_auc"] - sr_c["Global_Frozen_SSL"]["cv5_roc_auc"], 4),
            "Scratch_Orig_minus_Sem": round(res_scr["cv5_roc_auc"] - sr_c["Tactic_Scratch_SSL"]["cv5_roc_auc"], 4),
            "WarmStart_Orig_minus_Sem": round(res_wm["cv5_roc_auc"] - sr_c["WarmStart_Tactic_SSL"]["cv5_roc_auc"], 4),
            "OA_FT_Orig_minus_Sem": round(res_oa["cv5_roc_auc"] - sr_c["Outcome_Aware_FT"]["cv5_roc_auc"], 4),
            "Sem_Global_ROC": sr_c["Global_Frozen_SSL"]["cv5_roc_auc"],
            "Sem_Scratch_ROC": sr_c["Tactic_Scratch_SSL"]["cv5_roc_auc"],
            "Sem_WarmStart_ROC": sr_c["WarmStart_Tactic_SSL"]["cv5_roc_auc"],
            "Sem_OA_FT_ROC": sr_c["Outcome_Aware_FT"]["cv5_roc_auc"],
            "Sem_OA_FT_Fisher": sr_c["Outcome_Aware_FT"]["cv5_unseen_2d_fisher"],
            "Sem_Global_Noisy_SJ": sr_c["Global_Frozen_SSL"]["cv5_noisy_roc_auc"],
            "Sem_OA_FT_Noisy_SJ": sr_c["Outcome_Aware_FT"]["cv5_noisy_roc_auc"],
        }

        print(
            f"  => {ckey} ROC: Raw={res_raw['cv5_roc_auc']:.3f} | Pre9985={res_pre['cv5_roc_auc']:.3f} | "
            f"Glob={res_glob['cv5_roc_auc']:.3f} (D512={res_glob_d512['cv5_roc_auc']:.3f}, Flat={res_glob_flat['cv5_roc_auc']:.3f}) | "
            f"Scr={res_scr['cv5_roc_auc']:.3f} | Warm={res_wm['cv5_roc_auc']:.3f} | "
            f"OA={res_oa['cv5_roc_auc']:.3f} (Head={res_oa['direct_head_cv5_roc_auc']:.3f}) | "
            f"SemGlob={sr_c['Global_Frozen_SSL']['cv5_roc_auc']:.3f} / SemOA={sr_c['Outcome_Aware_FT']['cv5_roc_auc']:.3f}"
        )

    # -------------------------------------------------------------------------
    # STEP 4: Angle 4 — Cross-Tactic Zero-Shot Transfer Matrices
    # -------------------------------------------------------------------------
    print("\n[Angle 4] Computing Cross-Tactic Zero-Shot Transfer Matrices...")
    def_col = meta["def_shell"].to_numpy()
    off_col = meta["off_form"].to_numpy()

    def_orig_mat = eval_zero_shot_transfer_matrix_orig(Xg_c, y_bd, DEF_SHELLS, def_col, pca_dim=32)
    off_orig_mat = eval_zero_shot_transfer_matrix_orig(Xg_c, y_bd, OFF_FORMS, off_col, pca_dim=32)

    spec_res = {}
    for enc_key, enc_state in warm_ckpts_transfer.items():
        m_tmp = make_orig_model(device)
        m_tmp.load_state_dict({k: v.to(device) for k, v in enc_state.items()})
        m_tmp.eval()
        spec_res[enc_key] = {}
        for tgt_key, tgt_shell in [("1High_Press", "1High_Press (Cov1/P3)"), ("2High_Off", "2High_Off (Cov4/T2)")]:
            itgt = np.flatnonzero(def_col == tgt_shell)
            Xt, _ = extract_orig_4d_and_flat(m_tmp, x_clean[itgt], device, use_online_gnet=False, as_fp16=False)
            cv_t, _, _ = eval_cv5_orig_tulca(Xt, y_bd[itgt], pca_dim=32)
            spec_res[enc_key][tgt_key] = cv_t["cv5_roc_auc"]
        del m_tmp
        torch.cuda.empty_cache()

    report["angle4_transfer"] = {
        "defense_4x4_orig": def_orig_mat,
        "defense_4x4_raw_ref": sem_report["angle4_transfer"]["defense_4x4_raw"],
        "defense_4x4_semantic_ref": sem_report["angle4_transfer"]["defense_4x4_semantic"],
        "offense_3x3_orig": off_orig_mat,
        "offense_3x3_raw_ref": sem_report["angle4_transfer"]["offense_3x3_raw"],
        "offense_3x3_semantic_ref": sem_report["angle4_transfer"]["offense_3x3_semantic"],
        "warmstart_encoder_specificity": spec_res,
    }
    print(f"  Defense 4x4 off-diag: Orig={def_orig_mat['mean_offdiag']:.4f} vs Sem={sem_report['angle4_transfer']['defense_4x4_semantic']['mean_offdiag']:.4f} vs Raw={sem_report['angle4_transfer']['defense_4x4_raw']['mean_offdiag']:.4f}")
    print(f"  Offense 3x3 off-diag: Orig={off_orig_mat['mean_offdiag']:.4f} vs Sem={sem_report['angle4_transfer']['offense_3x3_semantic']['mean_offdiag']:.4f} vs Raw={sem_report['angle4_transfer']['offense_3x3_raw']['mean_offdiag']:.4f}")
    print(f"  WarmStart encoder specificity: {spec_res}")

    # -------------------------------------------------------------------------
    # STEP 5: Angle 5 — Strict 1-to-1 Matched Tactical-Twin Divergence
    # -------------------------------------------------------------------------
    print("\n[Angle 5] Running Strict 1-to-1 Matched Tactical-Twin Divergence...")
    for ckey, cohort_idxs in [
        ("3x1_Trips", np.flatnonzero((meta["off_form"] == "3x1_Trips").to_numpy())),
        ("1High_Press", np.flatnonzero((meta["def_shell"] == "1High_Press (Cov1/P3)").to_numpy())),
    ]:
        pos_g, neg_g, mean_yd = build_matched_twins(arr_yd, cohort_idxs, y_bd, t_match_end=11)
        M = len(pos_g)
        twin_idxs = np.concatenate([pos_g, neg_g])
        y_twin = np.concatenate([np.ones(M, dtype=np.int64), np.zeros(M, dtype=np.int64)])
        g2l = {int(g): i for i, g in enumerate(cohort_idxs)}
        twin_local = np.array([g2l[int(g)] for g in twin_idxs], dtype=np.int64)
        Xw_twin = warm_tensors_by_cohort[ckey][twin_local].astype(np.float32)

        pair_kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds_list = list(pair_kf.split(np.arange(M), np.zeros(M)))
        horizon_curves: Dict[str, Dict[str, float]] = {f"T1-{h}": {} for h in TWIN_HORIZONS}

        for h in TWIN_HORIZONS:
            r_l, g_l, w_l = [], [], []
            for p_tr, p_te in folds_list:
                tr_l = np.concatenate([p_tr, p_tr + M])
                te_l = np.concatenate([p_te, p_te + M])
                r_l.append(eval_single_fold_orig_tulca(X_raw[twin_idxs[tr_l], :, :h, :], X_raw[twin_idxs[te_l], :, :h, :], y_twin[tr_l], y_twin[te_l], pca_dim=None)["roc"])
                g_l.append(eval_single_fold_orig_tulca(Xg_c[twin_idxs[tr_l], :, :h, :], Xg_c[twin_idxs[te_l], :, :h, :], y_twin[tr_l], y_twin[te_l], pca_dim=32)["roc"])
                w_l.append(eval_single_fold_orig_tulca(Xw_twin[tr_l, :, :h, :], Xw_twin[te_l, :, :h, :], y_twin[tr_l], y_twin[te_l], pca_dim=32)["roc"])
            horizon_curves[f"T1-{h}"]["Raw_TULCA"] = round(float(np.mean(r_l)), 4)
            horizon_curves[f"T1-{h}"]["Orig_Global_NoBlitz"] = round(float(np.mean(g_l)), 4)
            horizon_curves[f"T1-{h}"]["Orig_WarmStart_Tactic"] = round(float(np.mean(w_l)), 4)

        oa_twin_h: Dict[int, List[float]] = {h: [] for h in TWIN_HORIZONS}
        for fk, (p_tr, p_te) in enumerate(folds_list):
            tr_l = np.concatenate([p_tr, p_tr + M])
            te_l = np.concatenate([p_te, p_te + M])
            Xtr_oa, Xte_oa, _, _, _ = finetune_orig_outcome_aware_fold(
                x_clean, x_shift, x_sj, global_state,
                twin_idxs[tr_l], twin_idxs[te_l], y_twin[tr_l],
                epochs=14, lr=3.0e-4, batch_size=64, seed=200 + fk,
            )
            for h in TWIN_HORIZONS:
                oa_twin_h[h].append(
                    eval_single_fold_orig_tulca(Xtr_oa[:, :, :h, :], Xte_oa[:, :, :h, :], y_twin[tr_l], y_twin[te_l], pca_dim=32)["roc"]
                )
        for h in TWIN_HORIZONS:
            horizon_curves[f"T1-{h}"]["Orig_Outcome_Aware_FT"] = round(float(np.mean(oa_twin_h[h])), 4)

        # Frame-by-frame (T1..T16) paired Cohen's d curve
        orig_d_curve, orig_p_curve = [], []
        cush_d_curve, press_d_curve = [], []
        xr_pos = b_nb["x_rel_phys_t16"][pos_g]
        xr_neg = b_nb["x_rel_phys_t16"][neg_g]

        for t in range(16):
            # Node-mean + node-std compressed to 64d inside each fold via covariance PCA for stability
            Ft_raw = np.concatenate([Xw_twin[:, :, t, :].mean(axis=1), Xw_twin[:, :, t, :].std(axis=1)], axis=1)
            oof_scores = np.zeros(2 * M, dtype=np.float64)
            for p_tr, p_te in folds_list:
                tr_l = np.concatenate([p_tr, p_tr + M])
                te_l = np.concatenate([p_te, p_te + M])
                sc = StandardScaler().fit(Ft_raw[tr_l])
                pca_t = PCA(n_components=min(32, len(tr_l) - 2), random_state=42).fit(sc.transform(Ft_raw[tr_l]))
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                    pca_t.transform(sc.transform(Ft_raw[tr_l])), y_twin[tr_l]
                )
                oof_scores[te_l] = lda.decision_function(pca_t.transform(sc.transform(Ft_raw[te_l])))
            diff_o = oof_scores[:M] - oof_scores[M:]
            orig_d_curve.append(round(paired_cohens_d(diff_o), 4))
            try:
                pv = float(stats.wilcoxon(diff_o).pvalue)
            except ValueError:
                pv = 1.0
            orig_p_curve.append(round(pv, 6))

            diff_cush = xr_pos[:, 1, t, 2:7].mean(axis=1) - xr_neg[:, 1, t, 2:7].mean(axis=1)
            diff_press = -(xr_pos[:, 0, t, 2:7].mean(axis=1) - xr_neg[:, 0, t, 2:7].mean(axis=1))
            cush_d_curve.append(round(paired_cohens_d(diff_cush), 4))
            press_d_curve.append(round(paired_cohens_d(diff_press), 4))

        report["angle5_matched_twins"][ckey] = {
            "n_pairs": int(M),
            "n_total": int(2 * M),
            "mean_t0_10_player_diff_yd": round(mean_yd, 3),
            "horizon_roc": horizon_curves,
            "paired_d_curve": {
                "timesteps": [f"T{t+1}" for t in range(16)],
                "orig_warmstart_oof_d": orig_d_curve,
                "orig_warmstart_wilcoxon_p": orig_p_curve,
                "phys_cushion_d": cush_d_curve,
                "phys_neg_pressure_d": press_d_curve,
            },
        }
        print(f"  Twins {ckey}: M={M} pairs | T1-3 Warm={horizon_curves['T1-3']['Orig_WarmStart_Tactic']:.3f} -> T1-16 Warm={horizon_curves['T1-16']['Orig_WarmStart_Tactic']:.3f} / OA={horizon_curves['T1-16']['Orig_Outcome_Aware_FT']:.3f}")

    # Save JSON report
    json_path = OUT_DIR / "orig_satdgformer_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved JSON report -> {json_path}")

    # Generate 4 multi-panel figures
    print("[Step 6] Generating 4 multi-panel figures...")
    plot_fig1(report, OUT_DIR / "1_orig_vs_semantic_paradigms.png")
    plot_fig2(report, OUT_DIR / "2_orig_horizons_and_entities.png")
    plot_fig3(report, OUT_DIR / "3_orig_transfer_and_attention.png")
    plot_fig4(report, saved_plot_pts, OUT_DIR / "4_orig_twins_and_latent.png")

    print(f"\n=== Completed in {time.time() - t_start:.1f}s ===")


def plot_fig1(report: Dict, out_path: Path) -> None:
    cohorts = ["3x1_Trips", "1High_Press", "2High_Off", "3x1_Trips_x_2High"]
    x_labels = ["3x1 Trips\n(Offense)", "1H-Press\n(Cov1 Man)", "2H-Off\n(Cov4 Zone)", "3x1 × 2H\n(Matchup)"]
    methods = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8"),
        ("Orig_Pretrained_All9985", "Orig Pretrained-9985", "#64748b"),
        ("Orig_Global_NoBlitz", "Orig Global No-Blitz", "#3b82f6"),
        ("Orig_Tactic_Scratch", "Orig Scratch SSL", "#f59e0b"),
        ("Orig_WarmStart_Tactic", "Orig Warm-Start SSL", "#10b981"),
        ("Orig_Outcome_Aware_FT", "Orig Outcome-Aware FT", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.2), gridspec_kw={"width_ratios": [1.35, 1.15, 1.25]})
    fig.suptitle(
        "Angle 1: Original SA-TDGFormer vs Semantic SA-TDGFormer Inside Fixed Tactics (5-Fold CV)",
        fontsize=14, fontweight="bold", y=0.98,
    )
    x = np.arange(len(cohorts))
    w = 0.132

    # Panel A: ROC-AUC + Semantic reference diamonds
    ax = axes[0]
    for i, (mk, ml, col) in enumerate(methods):
        vals = [report["angle1_paradigms"][c][mk]["cv5_roc_auc"] for c in cohorts]
        bars = ax.bar(x + (i - 2.5) * w, vals, width=w, color=col, label=ml, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if mk in ("Orig_Global_NoBlitz", "Orig_WarmStart_Tactic", "Orig_Outcome_Aware_FT"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold")
    # Overlay Semantic SA-TDGFormer reference markers
    sem_g = [report["head_to_head_vs_semantic"][c]["Sem_Global_ROC"] for c in cohorts]
    sem_o = [report["head_to_head_vs_semantic"][c]["Sem_OA_FT_ROC"] for c in cohorts]
    ax.plot(x + (2 - 2.5) * w, sem_g, "D", color="#1e3a8a", ms=6.2, markeredgecolor="white", markeredgewidth=0.7, label="Sem Global (Ref)", zorder=6)
    ax.plot(x + (5 - 2.5) * w, sem_o, "D", color="#7f1d1d", ms=6.2, markeredgecolor="white", markeredgewidth=0.7, label="Sem OA-FT (Ref)", zorder=6)
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.set_ylim(0.45, 0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_title("(A) Clean ROC-AUC (Diamonds = Semantic Ref)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 4D TULCA vs Flat 512d LR + Gnet/Tnet + Unseen 2D Fisher
    ax = axes[1]
    diag_bars = [
        ("Flat 512d LR", [report["angle1_diagnostics"][c]["Orig_Global_Flat512_LR"]["cv5_roc_auc"] for c in cohorts], "#94a3b8"),
        ("Gnet-Only TULCA", [report["angle1_diagnostics"][c]["Orig_Global_Gnet_Only_TULCA"]["cv5_roc_auc"] for c in cohorts], "#60a5fa"),
        ("Tnet-Only TULCA", [report["angle1_diagnostics"][c]["Orig_Global_Tnet_Only_TULCA"]["cv5_roc_auc"] for c in cohorts], "#a78bfa"),
        ("PCA32+4D TULCA", [report["angle1_paradigms"][c]["Orig_Global_NoBlitz"]["cv5_roc_auc"] for c in cohorts], "#2563eb"),
        ("Direct D512 TULCA", [report["angle1_diagnostics"][c]["Orig_Global_Direct_D512_TULCA"]["cv5_roc_auc"] for c in cohorts], "#0f766e"),
    ]
    wd = 0.16
    for i, (lbl, vals, col) in enumerate(diag_bars):
        offs = x + (i - 2.0) * wd
        bars = ax.bar(offs, vals, width=wd, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if i in (0, 3, 4):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold")
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.set_ylim(0.45, 0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_title("(B) Architecture & Tensor Diagnostics (Global)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Shift-Only (3yd) vs Shift+Jitter (3yd+1yd) vs Clean
    ax = axes[2]
    rob_specs = [
        ("Raw", [report["angle1_paradigms"][c]["Raw_TULCA"]["cv5_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Raw_TULCA"]["cv5_shift_only_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Raw_TULCA"]["cv5_noisy_roc_auc"] for c in cohorts], "#94a3b8"),
        ("Orig Glob", [report["angle1_paradigms"][c]["Orig_Global_NoBlitz"]["cv5_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Orig_Global_NoBlitz"]["cv5_shift_only_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Orig_Global_NoBlitz"]["cv5_noisy_roc_auc"] for c in cohorts], "#3b82f6"),
        ("Orig OA", [report["angle1_paradigms"][c]["Orig_Outcome_Aware_FT"]["cv5_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Orig_Outcome_Aware_FT"]["cv5_shift_only_roc_auc"] for c in cohorts],
         [report["angle1_paradigms"][c]["Orig_Outcome_Aware_FT"]["cv5_noisy_roc_auc"] for c in cohorts], "#dc2626"),
        ("Sem Glob*", [report["head_to_head_vs_semantic"][c]["Sem_Global_ROC"] for c in cohorts],
         [report["head_to_head_vs_semantic"][c]["Sem_Global_ROC"] for c in cohorts],  # shift-invariant!
         [report["head_to_head_vs_semantic"][c]["Sem_Global_Noisy_SJ"] for c in cohorts], "#1e3a8a"),
        ("Sem OA*", [report["head_to_head_vs_semantic"][c]["Sem_OA_FT_ROC"] for c in cohorts],
         [report["head_to_head_vs_semantic"][c]["Sem_OA_FT_ROC"] for c in cohorts],
         [report["head_to_head_vs_semantic"][c]["Sem_OA_FT_Noisy_SJ"] for c in cohorts], "#7f1d1d"),
    ]
    wr = 0.165
    for i, (lbl, cln, shf, sjt, col) in enumerate(rob_specs):
        offs = x + (i - 2.0) * wr
        ax.bar(offs, shf, width=wr, color=col, alpha=0.88, edgecolor="white", linewidth=0.5, label=lbl)
        ax.plot(offs, cln, marker="_", markersize=8.5, markeredgewidth=2.0, color="#111827", linestyle="none")
        ax.plot(offs, sjt, marker="v", markersize=4.8, color="#fbbf24", markeredgecolor="#111827", markeredgewidth=0.5, linestyle="none")
        for ox, sv in zip(offs, shf):
            if i in (0, 1, 2):
                ax.text(ox, sv - 0.028, f"{sv:.2f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold", rotation=90)
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.set_ylim(0.42, 0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("ROC-AUC (Bar=Shift 3yd, Line=Clean, ▼=Shift+Jit)", fontsize=8.9, fontweight="bold")
    ax.set_title("(C) Translation & Jitter Robustness (*=Shift-Invariant)", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=True, fontsize=8.6, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2(report: Dict, out_path: Path) -> None:
    cohorts = ["3x1_Trips", "1High_Press", "2High_Off", "3x1_Trips_x_2High"]
    ctitles = ["3x1 Trips (Same Offense)", "1H-Press Cov1 (Same Def Man)", "2H-Off Cov4 (Same Def Zone)", "3x1 × 2-High (Exact Matchup)"]
    h_keys = [f"T1-{h}" for h in HORIZONS]
    hx = np.arange(len(HORIZONS))

    fig = plt.figure(figsize=(18.0, 10.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)
    fig.suptitle(
        "Original SA-TDGFormer — Angles 2 & 3: Horizons (Non-Causal) & Zero-Ball Entity-Subtensor Attribution",
        fontsize=14, fontweight="bold", y=0.98,
    )

    line_specs = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8", "--", "s"),
        ("Orig_Global_NoBlitz", "Orig Global SSL", "#3b82f6", "-", "o"),
        ("Orig_WarmStart_Tactic", "Orig Warm-Start SSL", "#10b981", "-", "^"),
        ("Orig_Outcome_Aware_FT", "Orig Outcome-Aware FT", "#dc2626", "-", "D"),
    ]
    for i, (ck, ct) in enumerate(zip(cohorts, ctitles)):
        ax = fig.add_subplot(gs[0, i])
        for mk, ml, col, ls, mkr in line_specs:
            vals = [report["angle2_horizons"][ck][hk][mk]["cv5_roc_auc"] for hk in h_keys]
            ax.plot(hx, vals, color=col, ls=ls, marker=mkr, lw=2.1, ms=6.2, label=ml)
        ax.axhline(0.5, color="#1f2937", ls=":", lw=0.9, alpha=0.6)
        ax.set_xticks(hx)
        ax.set_xticklabels(["T1–4\n(1.6s)", "T1–8\n(3.2s)", "T1–12\n(4.8s)", "T1–16\n(Full)"], fontsize=8.3)
        ax.set_ylim(0.45, 0.85)
        ax.set_title(ct, fontsize=9.8, fontweight="bold")
        if i == 0:
            ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)

    sub_keys = list(SUBSYSTEMS.keys())
    cshort = ["3x1 Trips", "1H-Press\n(Cov1)", "2H-Off\n(Cov4)", "3x1 ×\n2-High"]
    mat_wm = np.array([[report["angle3_entity_subtensors"][ck][sk]["Orig_WarmStart_Tactic"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])
    mat_oa = np.array([[report["angle3_entity_subtensors"][ck][sk]["Orig_Outcome_Aware_FT"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])
    mat_raw = np.array([[report["angle3_entity_subtensors"][ck][sk]["Raw_TULCA"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])

    ax_l = fig.add_subplot(gs[1, 0:2])
    sns.heatmap(
        mat_wm, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.50, vmax=0.76,
        xticklabels=cshort, yticklabels=sub_keys, ax=ax_l,
        cbar_kws={"label": "5-Fold ROC-AUC"}, linewidths=0.6, linecolor="white",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
    )
    ax_l.set_title("(B) Entity-Subtensor ROC: Orig Warm-Start SSL (Unsupervised)", fontsize=11, fontweight="bold", pad=8)

    ax_r = fig.add_subplot(gs[1, 2:4])
    mat_delta = mat_oa - mat_raw
    annot_r = np.array([[f"{mat_oa[r, c]:.3f}\n({mat_delta[r, c]:+.3f})" for c in range(len(cohorts))] for r in range(len(sub_keys))])
    sns.heatmap(
        mat_delta, annot=annot_r, fmt="", cmap="RdBu_r", center=0.0, vmin=-0.10, vmax=0.18,
        xticklabels=cshort, yticklabels=sub_keys, ax=ax_r,
        cbar_kws={"label": "Δ ROC-AUC (Orig OA-FT − Raw)"}, linewidths=0.6, linecolor="white",
        annot_kws={"fontsize": 8.8, "fontweight": "bold"},
    )
    ax_r.set_title("(C) Entity-Subtensor ROC: Orig Outcome-Aware FT (Δ vs Raw)", fontsize=11, fontweight="bold", pad=8)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.94))
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.07, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3(report: Dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(18.5, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.95, 1.3], hspace=0.40, wspace=0.30)
    fig.suptitle(
        "Original SA-TDGFormer — Angle 4 & Attention Shift: Transfer Matrices & TULCA Mode Energy",
        fontsize=14, fontweight="bold", y=0.98,
    )

    d_orig = np.array(report["angle4_transfer"]["defense_4x4_orig"]["matrix"])
    d_raw = np.array(report["angle4_transfer"]["defense_4x4_raw_ref"]["matrix"])
    annot_d = np.array([[f"{d_orig[i, j]:.3f}\n({d_orig[i, j]-d_raw[i, j]:+.3f})" for j in range(4)] for i in range(4)])

    ax_a = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        d_orig, annot=annot_d, fmt="", cmap="YlGnBu", vmin=0.52, vmax=0.76,
        xticklabels=DEF_SHELL_SHORT, yticklabels=DEF_SHELL_SHORT, ax=ax_a,
        linewidths=0.6, linecolor="white", cbar_kws={"label": "ROC-AUC"},
        annot_kws={"fontsize": 8.0, "fontweight": "bold"},
    )
    ax_a.set_xlabel("Test Defense Shell", fontsize=9.5, fontweight="bold")
    ax_a.set_ylabel("Train Defense Shell", fontsize=9.5, fontweight="bold")
    ax_a.set_title(
        f"(A) 4×4 Defense Transfer: Orig (Δ vs Raw)\nOff-Diag: Orig {report['angle4_transfer']['defense_4x4_orig']['mean_offdiag']:.3f} | Sem {report['angle4_transfer']['defense_4x4_semantic_ref']['mean_offdiag']:.3f} | Raw {report['angle4_transfer']['defense_4x4_raw_ref']['mean_offdiag']:.3f}",
        fontsize=9.4, fontweight="bold",
    )

    o_orig = np.array(report["angle4_transfer"]["offense_3x3_orig"]["matrix"])
    o_raw = np.array(report["angle4_transfer"]["offense_3x3_raw_ref"]["matrix"])
    annot_o = np.array([[f"{o_orig[i, j]:.3f}\n({o_orig[i, j]-o_raw[i, j]:+.3f})" for j in range(3)] for i in range(3)])

    ax_b = fig.add_subplot(gs[0, 1])
    sns.heatmap(
        o_orig, annot=annot_o, fmt="", cmap="YlGnBu", vmin=0.52, vmax=0.76,
        xticklabels=OFF_FORM_SHORT, yticklabels=OFF_FORM_SHORT, ax=ax_b,
        linewidths=0.6, linecolor="white", cbar_kws={"label": "ROC-AUC"},
        annot_kws={"fontsize": 8.8, "fontweight": "bold"},
    )
    ax_b.set_xlabel("Test Offense Formation", fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Train Offense Formation", fontsize=9.5, fontweight="bold")
    ax_b.set_title(
        f"(B) 3×3 Offense Transfer: Orig (Δ vs Raw)\nOff-Diag: Orig {report['angle4_transfer']['offense_3x3_orig']['mean_offdiag']:.3f} | Sem {report['angle4_transfer']['offense_3x3_semantic_ref']['mean_offdiag']:.3f} | Raw {report['angle4_transfer']['offense_3x3_raw_ref']['mean_offdiag']:.3f}",
        fontsize=9.4, fontweight="bold",
    )

    spec = report["angle4_transfer"]["warmstart_encoder_specificity"]
    enc_keys = ["1High_Press", "2High_Off"]
    sp_mat = np.array([[spec[ek][tk] for tk in enc_keys] for ek in enc_keys])
    ax_c = fig.add_subplot(gs[1, 0])
    sns.heatmap(
        sp_mat, annot=True, fmt=".4f", cmap="PuBuGn", vmin=0.58, vmax=0.74,
        xticklabels=["Eval: 1H-Press", "Eval: 2H-Off"],
        yticklabels=["Orig WarmStart:\n1H-Press", "Orig WarmStart:\n2H-Off"],
        ax=ax_c, linewidths=1.0, linecolor="white", cbar=False,
        annot_kws={"fontsize": 11.5, "fontweight": "bold"},
    )
    ax_c.set_title("(C) Orig Warm-Start Encoder Specialization\n(Same vs Cross Coverage 5-Fold ROC)", fontsize=10, fontweight="bold")

    ax_d = fig.add_subplot(gs[0, 2])
    att_1h = report["angle1_attention"]["1High_Press"]
    nx = np.arange(14)
    bw = 0.27
    ax_d.bar(nx - bw, att_1h["Orig_Global_NoBlitz"]["m_pos"], width=bw, color="#3b82f6", label="Orig Global")
    ax_d.bar(nx, att_1h["Orig_WarmStart_Tactic"]["m_pos"], width=bw, color="#10b981", label="Orig Warm-Start")
    ax_d.bar(nx + bw, att_1h["Orig_Outcome_Aware_FT"]["m_pos"], width=bw, color="#dc2626", label="Orig OA-FT")
    ax_d.set_xticks(nx)
    ax_d.set_xticklabels(NODE_LABELS_SHORT, rotation=45, ha="right", fontsize=7.6)
    ax_d.set_ylabel("Normalized Energy", fontsize=9.5, fontweight="bold")
    ax_d.set_title("(D) 1H-Press (Cov1): TULCA Node Attention (M_pos)", fontsize=10.2, fontweight="bold")
    ax_d.legend(fontsize=8.0, loc="upper right")
    ax_d.grid(axis="y", alpha=0.3)

    ax_e = fig.add_subplot(gs[1, 1:3])
    att_m = report["angle1_attention"]["3x1_Trips_x_2High"]
    tx = np.arange(16)
    ax_e.plot(tx, att_m["Orig_Global_NoBlitz"]["m_time"], marker="o", lw=2.2, color="#3b82f6", label="Orig Global SSL")
    ax_e.plot(tx, att_m["Orig_WarmStart_Tactic"]["m_time"], marker="^", lw=2.2, color="#10b981", label="Orig Warm-Start SSL")
    ax_e.plot(tx, att_m["Orig_Outcome_Aware_FT"]["m_time"], marker="D", lw=2.2, color="#dc2626", label="Orig Outcome-Aware FT (5F)")
    ax_e.set_xticks(tx)
    ax_e.set_xticklabels([f"T{t+1}" for t in range(16)], fontsize=8.5)
    ax_e.set_ylabel("Normalized Temporal Energy", fontsize=9.5, fontweight="bold")
    ax_e.set_xlabel("Semantic Timestep (T1 = Snap → T16 = Ball Arrival)", fontsize=9.5, fontweight="bold")
    ax_e.set_title("(E) 3x1 × 2-High Exact Matchup: TULCA Temporal Attention (M_time)", fontsize=10.5, fontweight="bold")
    ax_e.legend(fontsize=9.0, loc="upper right")
    ax_e.grid(alpha=0.3)

    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.07, right=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4(
    report: Dict,
    saved_plot_pts: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(18.5, 9.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)
    fig.suptitle(
        "Original SA-TDGFormer — Angle 5: 1-to-1 Matched Tactical-Twin Divergence & 2D TULCA Separation",
        fontsize=14, fontweight="bold", y=0.98,
    )

    h_keys = [f"T1-{h}" for h in TWIN_HORIZONS]
    hx = np.arange(len(TWIN_HORIZONS))
    lspecs = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8", "--", "s"),
        ("Orig_Global_NoBlitz", "Orig Global SSL", "#3b82f6", "-", "o"),
        ("Orig_WarmStart_Tactic", "Orig Warm-Start SSL", "#10b981", "-", "^"),
        ("Orig_Outcome_Aware_FT", "Orig Outcome-Aware FT", "#dc2626", "-", "D"),
    ]

    tw_3x1 = report["angle5_matched_twins"]["3x1_Trips"]
    ax = fig.add_subplot(gs[0, 0])
    for mk, ml, col, ls, mkr in lspecs:
        vals = [tw_3x1["horizon_roc"][hk][mk] for hk in h_keys]
        ax.plot(hx, vals, color=col, ls=ls, marker=mkr, lw=2.2, ms=6.5, label=ml)
    ax.axhline(0.5, color="#111827", ls=":", lw=1.1, alpha=0.6, label="Chance (0.50)")
    ax.set_xticks(hx)
    ax.set_xticklabels(["T1–3\n(Snap)", "T1–6\n(Stem)", "T1–10\n(Break)", "T1–16\n(Arrival)"], fontsize=8.8)
    ax.set_ylim(0.42, 0.85)
    ax.set_ylabel("Pair-Grouped 5-Fold ROC-AUC", fontsize=9.8, fontweight="bold")
    ax.set_title(f"(A) 3x1 Trips Twins ({tw_3x1['n_pairs']} Pairs, err={tw_3x1['mean_t0_10_player_diff_yd']:.2f}yd)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.3)

    tw_1h = report["angle5_matched_twins"]["1High_Press"]
    ax = fig.add_subplot(gs[0, 1])
    for mk, ml, col, ls, mkr in lspecs:
        vals = [tw_1h["horizon_roc"][hk][mk] for hk in h_keys]
        ax.plot(hx, vals, color=col, ls=ls, marker=mkr, lw=2.2, ms=6.5, label=ml)
    ax.axhline(0.5, color="#111827", ls=":", lw=1.1, alpha=0.6)
    ax.set_xticks(hx)
    ax.set_xticklabels(["T1–3\n(Snap)", "T1–6\n(Stem)", "T1–10\n(Break)", "T1–16\n(Arrival)"], fontsize=8.8)
    ax.set_ylim(0.42, 0.85)
    ax.set_title(f"(B) 1H-Press Twins ({tw_1h['n_pairs']} Pairs, err={tw_1h['mean_t0_10_player_diff_yd']:.2f}yd)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    tx = np.arange(16)
    ax.plot(tx, tw_3x1["paired_d_curve"]["orig_warmstart_oof_d"], color="#10b981", lw=2.4, marker="^", ms=5.5, label="3x1 Orig OOF (d)")
    ax.plot(tx, tw_1h["paired_d_curve"]["orig_warmstart_oof_d"], color="#059669", lw=2.0, ls="--", marker="o", ms=4.5, label="1H-Press Orig OOF (d)")
    ax.plot(tx, tw_3x1["paired_d_curve"]["phys_cushion_d"], color="#f59e0b", lw=2.0, label="3x1 Phys Cushion (d)")
    ax.plot(tx, tw_3x1["paired_d_curve"]["phys_neg_pressure_d"], color="#6366f1", lw=2.0, ls=":", label="3x1 Phys −Pressure (d)")
    ax.axhline(0.0, color="#111827", ls=":", lw=1.0, alpha=0.6)
    ax.axhline(0.5, color="#dc2626", ls="--", lw=0.9, alpha=0.45)
    ax.text(15.2, 0.518, "Medium Effect (d=0.5)", fontsize=7.5, color="#dc2626", alpha=0.85, ha="right")
    ax.set_xticks(tx[::2])
    ax.set_xticklabels([f"T{t+1}" for t in tx[::2]], fontsize=8.5)
    ax.set_xlabel("Timestep (T1 = Snap → T16 = Arrival)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Paired Cohen's d (BD − Stop)", fontsize=9.8, fontweight="bold")
    ax.set_title("(C) Frame-by-Frame Twin Divergence (Non-Causal Orig vs Inst. Phys)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(-0.62, 0.70)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax.grid(alpha=0.3)

    scatter_specs = [
        ("Orig_Global", "(D) 3x1×2H Unseen Fold 0: Orig Global SSL"),
        ("Orig_WarmStart", "(E) 3x1×2H Unseen Fold 0: Orig Warm-Start SSL"),
        ("Orig_Outcome_Aware_FT", "(F) 3x1×2H Unseen Fold 0: Orig Outcome-Aware FT"),
    ]
    for col_i, (skey, stitle) in enumerate(scatter_specs):
        ax = fig.add_subplot(gs[1, col_i])
        pts, yte = saved_plot_pts[skey]
        m0 = yte == 0
        m1 = yte == 1
        ax.scatter(pts[m0, 0], pts[m0, 1], c="#2563eb", alpha=0.55, s=34, label="Defense Stop (y=0)", edgecolors="white", linewidths=0.4)
        ax.scatter(pts[m1, 0], pts[m1, 1], c="#dc2626", alpha=0.85, s=48, marker="^", label="Breakdown (y=1)", edgecolors="white", linewidths=0.4)
        c0 = pts[m0].mean(axis=0)
        c1 = pts[m1].mean(axis=0)
        ax.scatter([c0[0]], [c0[1]], c="#1d4ed8", s=160, marker="X", edgecolors="black", linewidths=1.0, zorder=6)
        ax.scatter([c1[0]], [c1[1]], c="#b91c1c", s=160, marker="X", edgecolors="black", linewidths=1.0, zorder=6)
        f_val = compute_fisher_ratio_2d(pts, yte)
        ax.set_title(f"{stitle}\nUnseen 2D Fisher = {f_val:.3f}", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("TULCA Core PC1", fontsize=9.0)
        if col_i == 0:
            ax.set_ylabel("TULCA Core PC2", fontsize=9.0)
            ax.legend(fontsize=8.2, loc="best")
        ax.grid(alpha=0.3)

    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.06, right=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
