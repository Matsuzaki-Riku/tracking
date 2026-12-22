"""
Deep Multi-Angle Retraining Study: Within-Same-Tactic Success vs Failure Detection
(`same_tactic_deep_retrain_study.py`).

Rigorous 5-angle investigation on No-Blitz developing passes (N = 2,492):
  Angle 1: 6-Paradigm Retraining Comparison across 4 core fixed tactics
           (Raw, Rule, Global Frozen SSL, Tactic-Scratch SSL, Warm-Start Tactic-SSL,
            Zero-Leak 5-Fold Outcome-Aware Semi-Supervised Fine-Tune) + Clean vs Noisy-Shift+Jitter
            + TULCA mode attention shift (M_pos, M_time).
  Angle 2: Cumulative Time-Horizon Early Detection (T1-T4 -> T1-T8 -> T1-T12 -> T1-T16).
  Angle 3: Asymmetric Entity-Subtensor Attribution (Full-14, No-Ball-13, Inside-9,
           Outside-4, Defense-7, Offense-6).
  Angle 4: Cross-Tactic Zero-Shot Transfer Matrix (4x4 Defense Shells, 3x3 Offense Formations,
           plus Retrained Encoder Specificity Matrix for 1High_Press vs 2High_Off).
  Angle 5: Strict 1-to-1 Matched Tactical-Twin Cohort Divergence (zero pre-snap confounding;
           grouped pair-level 5-Fold CV at T1-T3 -> T1-T16 + frame-by-frame paired Cohen's d curve).

Outputs in `outputs/same_tactic_deep_retrain/`:
  - `deep_retrain_report.json`
  - `1_retraining_paradigms_comparison.png`
  - `2_horizon_and_entity_attribution.png`
  - `3_cross_tactic_transfer_and_attention.png`
  - `4_matched_twin_divergence_and_latent.png`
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
from tulca import TULCA

from noblitz_comprehensive_experiments import (
    ConfigurableSemanticSSL,
    augment_tactical,
    prepare_graph_tensors,
    sample_t16_mask,
)
from same_tactic_success_vs_failure_study import classify_tactics
from tulca_analysis import compute_fisher_ratio_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
NB_NPZ_PATH = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
OUT_DIR = BASE_DIR / "outputs/same_tactic_deep_retrain"
CKPT_DIR = OUT_DIR / "checkpoints"
CACHE_DIR = OUT_DIR / "cache"

SUBSYSTEMS: Dict[str, List[int]] = {
    "Full-14": list(range(14)),
    "No-Ball-13": list(range(1, 14)),
    "Inside-9": [1, 3, 4, 5, 8, 9, 10, 11, 12],
    "Outside-4": [2, 6, 7, 13],
    "Defense-7": [7, 8, 9, 10, 11, 12, 13],
    "Offense-6": [1, 2, 3, 4, 5, 6],
}

HORIZONS = [4, 8, 12, 16]
TWIN_HORIZONS = [3, 6, 10, 16]

DEF_SHELLS = [
    "1High_Press (Cov1/P3)",
    "1High_Off (Cov3)",
    "2High_Press (Cov2)",
    "2High_Off (Cov4/T2)",
]
DEF_SHELL_SHORT = ["1H-Press\n(Cov1)", "1H-Off\n(Cov3)", "2H-Press\n(Cov2)", "2H-Off\n(Cov4)"]

OFF_FORMS = ["3x1_Trips", "2x2_Balanced", "Condensed_Bunch"]
OFF_FORM_SHORT = ["3x1 Trips", "2x2 Balanced", "Bunch"]

# Short node labels ordered geometrically: y-ascending = Offense Right (-y) -> Offense Left (+y)
NODE_LABELS_SHORT = [
    "Ball", "QB",
    "WR1(R)", "WR2", "WR3", "WR4", "WR5(L)",
    "CB1(R)", "D2", "D3", "D4", "D5", "D6", "CB2(L)",
]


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


def make_model(bundle: Dict, device: torch.device) -> ConfigurableSemanticSSL:
    _, C_in, _, V = bundle["x_rel"].shape
    C_edge = bundle["e_sem"].shape[1]
    T_s = bundle["e_sem"].shape[2]
    return ConfigurableSemanticSSL(
        A_init=bundle["A_init"],
        num_nodes=V,
        in_channels=C_in,
        num_edge_ch=C_edge,
        d_stream=128,
        d_emb=32,
        proj_dim=128,
        t_sem=T_s,
        stream_mode="dual",
        predict_future=True,
    ).to(device)


@torch.no_grad()
def extract_4d(
    model: ConfigurableSemanticSSL,
    x_rel_np: np.ndarray,
    e_sem_np: np.ndarray,
    device: torch.device,
    use_online_gnet: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    use_bf16 = device.type == "cuda"
    N = x_rel_np.shape[0]
    chunks = []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(x_rel_np[s:e]).to(device)
        eb = torch.from_numpy(e_sem_np[s:e].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if use_online_gnet:
                fg = model.gnet(xb, eb)
                ft = model.tnet(xb, eb)
                sem = model._neck(fg, ft).permute(0, 3, 2, 1).contiguous()
            else:
                sem = model.extract_4d_tensor(xb, eb)
        chunks.append(sem.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def train_ssl_model(
    tag: str,
    bundle: Dict,
    idxs: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    ema_momentum: float = 0.995,
    min_best_epoch: int = 10,
    seed: int = 42,
    warmup_epochs: int = 4,
    weight_decay: float = 1e-4,
) -> Tuple[ConfigurableSemanticSSL, float, float]:
    t0 = time.time()
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    x_gpu = torch.from_numpy(bundle["x_rel"][idxs]).to(device)
    e_gpu = torch.from_numpy(bundle["e_sem"][idxs].astype(np.float32)).to(device)
    N, _, _, V = x_gpu.shape
    T_s = e_gpu.size(2)

    model = make_model(bundle, device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / max(1, warmup_epochs)
        if ep < warmup_epochs
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup_epochs) / max(1, epochs - warmup_epochs))),
    )

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / max(1.0, 15.0 if init_state is None else 8.0))
        tot_gpu = torch.zeros((), device=device)
        steps = 0
        perm = torch.randperm(N, device=device)

        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            xb = x_gpu[idx]
            eb = e_gpu[idx]
            bs = idx.numel()

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
            mask_t16 = sample_t16_mask(bs, T_s, V, ratio=0.75, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _, _, _ = model(x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, lam_distill, 1.5))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            model.update_ema(momentum=ema_momentum)

            tot_gpu += loss.detach()
            steps += 1

        scheduler.step()
        avg_loss = float((tot_gpu / max(1, steps)).item())
        if epoch >= min_best_epoch and avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) in (1, max(1, epochs // 2), epochs):
            print(f"    [{tag}] ep {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} | best={best_loss:.4f} | {time.time()-t0:.1f}s")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_loss, time.time() - t0


def supervised_contrastive_loss_fp32(z_norm: torch.Tensor, y: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Standard SupCon loss computed strictly in float32 for numerical stability."""
    z = z_norm.float()
    yf = y.float().view(-1, 1)
    B = z.size(0)
    if B < 4:
        return z.sum() * 0.0
    sim = torch.matmul(z, z.t()) / tau
    logits_mask = torch.ones((B, B), device=z.device, dtype=torch.bool)
    logits_mask.fill_diagonal_(False)
    pos_mask = (yf == yf.t()) & logits_mask
    if not pos_mask.any():
        return z.sum() * 0.0

    # For numerical stability subtract row max over valid non-self entries
    sim_masked = sim.masked_fill(~logits_mask, -1e9)
    sim_max = sim_masked.max(dim=1, keepdim=True).values.detach()
    logits = sim - sim_max
    exp_logits = torch.exp(logits) * logits_mask.float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))

    pos_counts = pos_mask.float().sum(dim=1)
    valid = pos_counts > 0
    mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / pos_counts.clamp(min=1.0)
    return -mean_log_prob_pos[valid].mean()


def finetune_outcome_aware_fold(
    bundle: Dict,
    bundle_noisy: Dict,
    global_state: Dict[str, torch.Tensor],
    tr_idx_global: np.ndarray,
    te_idx_global: np.ndarray,
    y_tr_np: np.ndarray,
    epochs: int = 18,
    lr: float = 4.0e-4,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-leakage outcome-aware semi-supervised fine-tuning on a SINGLE train fold.
    Returns: (X_sem_tr, X_sem_te, X_sem_te_noisy, direct_head_prob_te)
    """
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    model = make_model(bundle, device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})

    # Freeze early stem & first 2 Gnet/TDCN layers & first half of Tnet blocks
    for p in model.parameters():
        p.requires_grad = False
    for m in [
        model.gnet.gcn_layers[2:],
        model.gnet.tdcn_layers[2:],
        model.tnet.blocks[len(model.tnet.blocks) // 2 :],
        model.tnet.norm_out,
        model.semantic_neck,
        model.semantic_norm,
        model.tactical_decoder,
    ]:
        for p in m.parameters():
            p.requires_grad = True

    cls_head = nn.Linear(32, 1).to(device)
    sup_proj = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(cls_head.parameters()) + list(sup_proj.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    x_tr_gpu = torch.from_numpy(bundle["x_rel"][tr_idx_global]).to(device)
    e_tr_gpu = torch.from_numpy(bundle["e_sem"][tr_idx_global].astype(np.float32)).to(device)
    y_tr_gpu = torch.from_numpy(y_tr_np.astype(np.float32)).to(device)

    N_tr, C, T, V = x_tr_gpu.shape
    T_s = e_tr_gpu.size(2)
    n_pos = float(max(1.0, y_tr_np.sum()))
    n_neg = float(max(1.0, len(y_tr_np) - y_tr_np.sum()))
    pos_weight = torch.tensor([n_neg / n_pos], device=device, dtype=torch.float32)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch in range(epochs):
        model.train()
        cls_head.train()
        sup_proj.train()
        perm = torch.randperm(N_tr, device=device)

        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            xb = x_tr_gpu[idx]
            eb = e_tr_gpu[idx]
            yb = y_tr_gpu[idx]
            bs = idx.numel()

            x_aug, e_aug = augment_tactical(xb, eb, noise_std=0.04, edge_drop=0.08, scale_jitter=0.05)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                fg = model.gnet(x_aug, e_aug)
                ft = model.tnet(x_aug, e_aug)
                sem = model._neck(fg, ft)  # (B, 32, T_s, V)
                pred_tac = model.tactical_decoder(sem)

            # Compute discriminative & reconstruction losses in float32 for precision safety
            sem_f = sem.float()
            h_play = sem_f.mean(dim=(2, 3))
            logits = cls_head(h_play).squeeze(-1)
            loss_bce = bce_fn(logits, yb)
            z_sup = F.normalize(sup_proj(h_play), dim=-1)
            loss_supcon = supervised_contrastive_loss_fp32(z_sup, yb, tau=0.15)

            x_t16 = xb.float().view(bs, C, T_s, T // T_s, V).mean(dim=3)
            delta_future = torch.zeros_like(x_t16)
            delta_future[:, :, :-2, :] = x_t16[:, :, 2:, :] - x_t16[:, :, :-2, :]
            delta_future[:, :, -2:, :] = x_t16[:, :, -1:, :] - x_t16[:, :, -2:, :]
            target_tac = torch.cat([x_t16, delta_future], dim=1)
            loss_recon = F.mse_loss(pred_tac.float(), target_tac)

            loss = 1.0 * loss_bce + 0.5 * loss_supcon + 0.35 * loss_recon
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        scheduler.step()

    # Consistently extract with online (gnet, tnet) that were fine-tuned!
    X_sem_tr = extract_4d(model, bundle["x_rel"][tr_idx_global], bundle["e_sem"][tr_idx_global], device, use_online_gnet=True)
    X_sem_te = extract_4d(model, bundle["x_rel"][te_idx_global], bundle["e_sem"][te_idx_global], device, use_online_gnet=True)
    X_sem_te_noisy = extract_4d(
        model, bundle_noisy["x_rel"][te_idx_global], bundle_noisy["e_sem"][te_idx_global], device, use_online_gnet=True
    )

    cls_head.eval()
    with torch.no_grad():
        h_te = torch.from_numpy(X_sem_te).to(device).mean(dim=(1, 2))
        prob_te = torch.sigmoid(cls_head(h_te).squeeze(-1)).cpu().numpy()

    return X_sem_tr, X_sem_te, X_sem_te_noisy, prob_te


def fit_tulca(X_tr: np.ndarray, y_tr: np.ndarray, core_max: int = 4) -> TULCA:
    X_use = np.asarray(X_tr, dtype=np.float64)
    eff_cs = np.array([min(core_max, s) for s in X_use.shape[1:]], dtype=int)
    gb = 0.30 * (X_use.size / max(X_use.shape[1:]))
    ga = 1e-3 * gb
    tm = TULCA(
        n_components=eff_cs,
        w_tg=np.array([0.0, 0.0]),
        w_bg=np.array([1.0, 1.0]),
        w_bw=np.array([1.0, 1.0]),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    try:
        tm.fit(X_use, y_tr)
    except np.linalg.LinAlgError:
        rng = np.random.default_rng(0)
        tm.fit(X_use + rng.normal(0, 1e-5, size=X_use.shape), y_tr)
    return tm


def eval_single_fold_tulca(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    X_te_noisy_raw: Optional[np.ndarray] = None,
    core_max: int = 4,
    seed: int = 42,
    return_pts: bool = False,
) -> Dict:
    # Standardize mode 0 with training stats (and apply exact same stats to noisy test)
    mu = X_tr_raw.mean(axis=0, keepdims=True)
    sd = X_tr_raw.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd

    tm = fit_tulca(X_tr, y_tr, core_max=core_max)
    Z_tr = tm.transform(X_tr)
    Z_te = tm.transform(X_te)
    F_tr = tl.unfold(Z_tr, 0)
    F_te = tl.unfold(Z_te, 0)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y_tr)
    prob = clf.predict_proba(F_te)[:, 1]
    pca = PCA(n_components=2, random_state=seed).fit(F_tr)
    pts_te = pca.transform(F_te)

    out = {
        "roc": float(roc_auc_score(y_te, prob)),
        "pr": float(average_precision_score(y_te, prob)),
        "fisher": float(compute_fisher_ratio_2d(pts_te, y_te)),
        "m_pos_energy": (np.sum(tm.Ms_[0] ** 2, axis=1) / max(np.sum(tm.Ms_[0] ** 2), 1e-12)).tolist(),
        "m_time_energy": (np.sum(tm.Ms_[1] ** 2, axis=1) / max(np.sum(tm.Ms_[1] ** 2), 1e-12)).tolist(),
    }
    if X_te_noisy_raw is not None:
        X_ten = (X_te_noisy_raw - mu) / sd
        F_ten = tl.unfold(tm.transform(X_ten), 0)
        prob_n = clf.predict_proba(F_ten)[:, 1]
        out["noisy_roc"] = float(roc_auc_score(y_te, prob_n))
    if return_pts:
        out["pts_te"] = pts_te.astype(np.float32)
        out["y_te"] = y_te.astype(np.int64)
    return out


def eval_cv5_tulca(
    X: np.ndarray,
    y: np.ndarray,
    X_noisy: Optional[np.ndarray] = None,
    core_max: int = 4,
    seed: int = 42,
    save_fold0_pts: bool = False,
) -> Tuple[Dict, Optional[Tuple[np.ndarray, np.ndarray]]]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, fishers, noisy_rocs = [], [], [], []
    fold0_pts = None
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        res = eval_single_fold_tulca(
            X[tr], X[te], y[tr], y[te],
            X_te_noisy_raw=X_noisy[te] if X_noisy is not None else None,
            core_max=core_max, seed=seed,
            return_pts=(save_fold0_pts and k == 0),
        )
        rocs.append(res["roc"])
        prs.append(res["pr"])
        fishers.append(res["fisher"])
        if X_noisy is not None:
            noisy_rocs.append(res["noisy_roc"])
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
    if X_noisy is not None:
        summary["cv5_noisy_roc_auc"] = round(float(np.mean(noisy_rocs)), 4)
        summary["noise_drop"] = round(float(np.mean(rocs) - np.mean(noisy_rocs)), 4)
    return summary, fold0_pts


def eval_mode_attention_full(X: np.ndarray, y: np.ndarray, core_max: int = 4) -> Dict[str, List[float]]:
    mu = X.mean(axis=0, keepdims=True)
    sd = np.where(X.std(axis=0, keepdims=True) < 1e-8, 1.0, X.std(axis=0, keepdims=True))
    tm = fit_tulca((X - mu) / sd, y, core_max=core_max)
    ep = np.sum(tm.Ms_[0] ** 2, axis=1)
    et = np.sum(tm.Ms_[1] ** 2, axis=1)
    return {
        "m_pos": [round(float(v), 5) for v in ep / max(ep.sum(), 1e-12)],
        "m_time": [round(float(v), 5) for v in et / max(et.sum(), 1e-12)],
    }


def eval_zero_shot_transfer_matrix(
    X: np.ndarray,
    y: np.ndarray,
    groups: List[str],
    group_series: np.ndarray,
    core_max: int = 4,
    seed: int = 42,
) -> Dict:
    G = len(groups)
    mat = np.zeros((G, G), dtype=np.float64)
    for i, ga in enumerate(groups):
        ia = np.flatnonzero(group_series == ga)
        Xa, ya = X[ia], y[ia]
        # Diagonal: 5-fold CV
        diag_res, _ = eval_cv5_tulca(Xa, ya, core_max=core_max, seed=seed)
        mat[i, i] = diag_res["cv5_roc_auc"]
        # Fit once on A for zero-shot off-diagonal evaluation
        mu = Xa.mean(axis=0, keepdims=True)
        sd = np.where(Xa.std(axis=0, keepdims=True) < 1e-8, 1.0, Xa.std(axis=0, keepdims=True))
        Xa_s = (Xa - mu) / sd
        tm = fit_tulca(Xa_s, ya, core_max=core_max)
        F_a = tl.unfold(tm.transform(Xa_s), 0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_a, ya)
        for j, gb in enumerate(groups):
            if i == j:
                continue
            ib = np.flatnonzero(group_series == gb)
            Xb_s = (X[ib] - mu) / sd
            F_b = tl.unfold(tm.transform(Xb_s), 0)
            prob_b = clf.predict_proba(F_b)[:, 1]
            mat[i, j] = float(roc_auc_score(y[ib], prob_b))
    off_mask = ~np.eye(G, dtype=bool)
    return {
        "groups": groups,
        "matrix": np.round(mat, 4).tolist(),
        "mean_diag": round(float(mat[np.eye(G, dtype=bool)].mean()), 4),
        "mean_offdiag": round(float(mat[off_mask].mean()), 4),
        "generalization_gap": round(float(mat[np.eye(G, dtype=bool)].mean() - mat[off_mask].mean()), 4),
    }


def build_matched_twins(
    arr_yd: np.ndarray,
    idxs: np.ndarray,
    y_all: np.ndarray,
    t_match_end: int = 11,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Greedy 1-to-1 nearest-neighbor matching (without replacement) strictly on
    pre-snap / early post-snap (t=0..t_match_end-1) 13-player (x, y) coords (no ball).
    Returns (pos_global_idxs, neg_global_idxs, mean_player_dist_yd).
    """
    sub_pos = idxs[y_all[idxs] == 1]
    sub_neg = idxs[y_all[idxs] == 0]

    # (N, 2, t_match_end, 13)
    def get_feat(gidx):
        return arr_yd[gidx, 0:2, :t_match_end, 1:14]

    Fp_raw = get_feat(sub_pos)
    Fn_raw = get_feat(sub_neg)
    Fp = Fp_raw.reshape(len(sub_pos), -1)
    Fn = Fn_raw.reshape(len(sub_neg), -1)

    scaler = StandardScaler().fit(np.vstack([Fp, Fn]))
    Zp = scaler.transform(Fp)
    Zn = scaler.transform(Fn)

    # Pairwise Euclidean distance in standardized space
    diff = Zp[:, None, :] - Zn[None, :, :]
    dist_mat = np.sqrt((diff ** 2).sum(axis=-1))

    # Order BD plays by smallest available NN distance for tight greedy matching
    order = np.argsort(dist_mat.min(axis=1))
    used_neg = set()
    matched_pos, matched_neg, yd_errs = [], [], []
    for pi in order:
        col_order = np.argsort(dist_mat[pi])
        for ni in col_order:
            if ni not in used_neg:
                used_neg.add(ni)
                matched_pos.append(sub_pos[pi])
                matched_neg.append(sub_neg[ni])
                # Mean Euclidean yard discrepancy per (player, frame)
                d_xy = Fp_raw[pi] - Fn_raw[ni]  # (2, t, 13)
                yd_errs.append(float(np.sqrt((d_xy ** 2).sum(axis=0)).mean()))
                break

    return np.array(matched_pos, dtype=np.int64), np.array(matched_neg, dtype=np.int64), float(np.mean(yd_errs))


def paired_cohens_d(diff: np.ndarray) -> float:
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-8))


def build_noisy_npz_if_needed(nb_npz_path: Path, noisy_path: Path) -> Path:
    if noisy_path.exists():
        return noisy_path
    z = np.load(nb_npz_path)
    arr = z["data"].astype(np.float32).copy()
    xy_rms = float(z["xy_rms"])
    N, _, T, V = arr.shape
    rng = np.random.default_rng(123)
    shift_xy = rng.normal(0.0, 3.0 / xy_rms, size=(N, 2, 1, 1)).astype(np.float32)
    jitter_xy = rng.normal(0.0, 1.0 / xy_rms, size=(N, 2, T, V)).astype(np.float32)
    arr[:, 0:2, :, :] = arr[:, 0:2, :, :] + shift_xy + jitter_xy
    save_dict = {k: z[k] for k in z.files}
    save_dict["data"] = arr
    np.savez_compressed(noisy_path, **save_dict)
    return noisy_path


def main() -> None:
    t_start = time.time()
    for d in (OUT_DIR, CKPT_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    device = get_device()
    print(f"=== Deep Multi-Angle Retraining Study | device={device} ===")

    # -------------------------------------------------------------------------
    # STEP 1: Load data, create noisy bundle, train/load Global Base SSL ckpt
    # -------------------------------------------------------------------------
    print("\n[Step 1] Loading clean & physically-faithful noisy bundles...")
    b_nb = prepare_graph_tensors(NB_NPZ_PATH, "full_14")
    noisy_npz_path = build_noisy_npz_if_needed(NB_NPZ_PATH, CACHE_DIR / "noblitz_noisy_shift_jitter.npz")
    b_nb_noisy = prepare_graph_tensors(noisy_npz_path, "full_14")

    sem_orig_npz = np.load(BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz")
    assert np.array_equal(b_nb["game_ids"].astype(np.int64), sem_orig_npz["game_ids"].astype(np.int64))
    assert np.array_equal(b_nb["play_ids"].astype(np.int64), sem_orig_npz["play_ids"].astype(np.int64))
    X_sem_orig = sem_orig_npz["X_semantic"].astype(np.float32)

    X_raw = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_noisy = np.transpose(b_nb_noisy["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule = np.transpose(b_nb["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_noisy = np.transpose(b_nb_noisy["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    # Physical yards array for matched twin construction
    z_nb = np.load(NB_NPZ_PATH)
    arr_yd = z_nb["data"].astype(np.float32).copy()
    arr_yd[:, 0:2] *= float(z_nb["xy_rms"])

    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])
    tactics_df = classify_tactics(NB_NPZ_PATH)
    meta = tactics_df.merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(games_df, on="gameId", how="left")
    assert np.array_equal(meta["gameId"].to_numpy(np.int64), b_nb["game_ids"].astype(np.int64))
    y_bd = ((pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0) >= 1.5)
            | (pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0) >= 20.0)).to_numpy(dtype=np.int64)

    N_all = len(y_bd)
    print(f"  Loaded N={N_all}, BD={int(y_bd.sum())} ({100.0*y_bd.mean():.1f}%)")

    # Global Base SSL checkpoint (for warm-start fine-tuning)
    global_ckpt_path = CKPT_DIR / "global_noblitz_ssl.pt"
    global_cache_path = CACHE_DIR / "global_base_sem.npz"
    if global_ckpt_path.exists() and global_cache_path.exists():
        print("  Loading cached Global Base SSL checkpoint & embeddings...")
        global_state = torch.load(global_ckpt_path, map_location="cpu")
        gc = np.load(global_cache_path)
        X_sem_global = gc["X_clean"].astype(np.float32)
        X_sem_global_noisy = gc["X_noisy"].astype(np.float32)
        global_train_sec = float(gc["train_sec"])
        global_best_loss = float(gc["best_loss"])
    else:
        print("  Training Global Base SSL checkpoint (80 epochs, batch=256)...")
        model_g, global_best_loss, global_train_sec = train_ssl_model(
            "Global_Base", b_nb, np.arange(N_all),
            epochs=80, lr=1.6e-3, batch_size=256,
            init_state=None, ema_momentum=0.995, min_best_epoch=15, seed=42, warmup_epochs=5,
        )
        global_state = {k: v.detach().cpu().clone() for k, v in model_g.state_dict().items()}
        torch.save(global_state, global_ckpt_path)
        X_sem_global = extract_4d(model_g, b_nb["x_rel"], b_nb["e_sem"], device, use_online_gnet=False)
        X_sem_global_noisy = extract_4d(model_g, b_nb_noisy["x_rel"], b_nb_noisy["e_sem"], device, use_online_gnet=False)
        np.savez_compressed(
            global_cache_path,
            X_clean=X_sem_global, X_noisy=X_sem_global_noisy,
            train_sec=global_train_sec, best_loss=global_best_loss,
        )
        del model_g
        torch.cuda.empty_cache()

    g_cv5, _ = eval_cv5_tulca(X_sem_global, y_bd, X_noisy=X_sem_global_noisy)
    g_orig_cv5, _ = eval_cv5_tulca(X_sem_orig, y_bd)
    print(f"  Global Base SSL 5-Fold ROC={g_cv5['cv5_roc_auc']:.4f} | Noisy={g_cv5['cv5_noisy_roc_auc']:.4f} | Orig_120ep={g_orig_cv5['cv5_roc_auc']:.4f} | train_sec={global_train_sec:.1f}s")

    cohorts: List[Tuple[str, str, np.ndarray]] = [
        ("3x1_Trips", "3x1 Trips\n(Same Offense)", np.flatnonzero((meta["off_form"] == "3x1_Trips").to_numpy())),
        ("1High_Press", "1H-Press Cov1\n(Same Def Man)", np.flatnonzero((meta["def_shell"] == "1High_Press (Cov1/P3)").to_numpy())),
        ("2High_Off", "2H-Off Cov4\n(Same Def Zone)", np.flatnonzero((meta["def_shell"] == "2High_Off (Cov4/T2)").to_numpy())),
        ("3x1_Trips_x_2High", "3x1 × 2-High\n(Exact Matchup)", np.flatnonzero(((meta["off_form"] == "3x1_Trips") & (meta["shell_2"] == "2-High")).to_numpy())),
    ]

    report: Dict = {
        "global_base_ssl": {
            "train_sec": round(global_train_sec, 1),
            "best_loss": round(global_best_loss, 4),
            "cv5_global": g_cv5,
            "orig_120ep_cv5_global": g_orig_cv5,
        },
        "angle1_paradigms": {},
        "angle1_attention": {},
        "angle2_horizons": {},
        "angle3_entity_subtensors": {},
        "angle4_transfer": {},
        "angle5_matched_twins": {},
    }

    saved_plot_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    warm_models_for_transfer: Dict[str, Dict[str, torch.Tensor]] = {}
    warm_tensors_by_cohort: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # -------------------------------------------------------------------------
    # STEP 2, 3, 4: Angle 1 (6 Paradigms), Angle 2 (Horizons), Angle 3 (Subtensors)
    # -------------------------------------------------------------------------
    for c_idx, (ckey, clbl, idxs) in enumerate(cohorts):
        y_c = y_bd[idxs]
        print(f"\n[Cohort {c_idx+1}/4] {ckey} | N={len(idxs)}, BD={int(y_c.sum())} ({100.0*y_c.mean():.1f}%)")

        # 1. Raw, 2. Rule, 3. Global Frozen (Base + Orig)
        res_raw, _ = eval_cv5_tulca(X_raw[idxs], y_c, X_noisy=X_raw_noisy[idxs])
        res_rule, _ = eval_cv5_tulca(X_rule[idxs], y_c, X_noisy=X_rule_noisy[idxs])
        res_glob, glob_pts0 = eval_cv5_tulca(
            X_sem_global[idxs], y_c, X_noisy=X_sem_global_noisy[idxs],
            save_fold0_pts=(ckey == "3x1_Trips_x_2High"),
        )
        res_glob_orig, _ = eval_cv5_tulca(X_sem_orig[idxs], y_c)

        # 4. Tactic-Scratch SSL (unsupervised from scratch on idxs only)
        scr_cache = CACHE_DIR / f"scratch_{ckey}.npz"
        scr_ckpt = CKPT_DIR / f"scratch_{ckey}.pt"
        if scr_cache.exists():
            sc = np.load(scr_cache)
            X_scr, X_scr_n = sc["X_clean"].astype(np.float32), sc["X_noisy"].astype(np.float32)
            scr_sec, scr_loss = float(sc["train_sec"]), float(sc["best_loss"])
        else:
            m_scr, scr_loss, scr_sec = train_ssl_model(
                f"Scratch_{ckey}", b_nb, idxs,
                epochs=50, lr=1.2e-3, batch_size=128,
                init_state=None, ema_momentum=0.992, min_best_epoch=10, seed=42 + c_idx, warmup_epochs=4,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m_scr.state_dict().items()}, scr_ckpt)
            X_scr = extract_4d(m_scr, b_nb["x_rel"][idxs], b_nb["e_sem"][idxs], device, use_online_gnet=False)
            X_scr_n = extract_4d(m_scr, b_nb_noisy["x_rel"][idxs], b_nb_noisy["e_sem"][idxs], device, use_online_gnet=False)
            np.savez_compressed(scr_cache, X_clean=X_scr, X_noisy=X_scr_n, train_sec=scr_sec, best_loss=scr_loss)
            del m_scr
            torch.cuda.empty_cache()

        res_scr, _ = eval_cv5_tulca(X_scr, y_c, X_noisy=X_scr_n)
        res_scr["train_sec"] = round(scr_sec, 1)
        res_scr["best_loss"] = round(scr_loss, 4)

        # 5. Warm-Start Tactic-SSL (initialized from global checkpoint, unsupervised FT on idxs only)
        wm_cache = CACHE_DIR / f"warmstart_{ckey}.npz"
        wm_ckpt = CKPT_DIR / f"warmstart_{ckey}.pt"
        if wm_cache.exists() and wm_ckpt.exists():
            wc = np.load(wm_cache)
            X_wm, X_wm_n = wc["X_clean"].astype(np.float32), wc["X_noisy"].astype(np.float32)
            wm_sec, wm_loss = float(wc["train_sec"]), float(wc["best_loss"])
            if ckey in ("1High_Press", "2High_Off"):
                warm_models_for_transfer[ckey] = torch.load(wm_ckpt, map_location="cpu")
        else:
            m_wm, wm_loss, wm_sec = train_ssl_model(
                f"WarmStart_{ckey}", b_nb, idxs,
                epochs=30, lr=3.0e-4, batch_size=128,
                init_state=global_state, ema_momentum=0.990, min_best_epoch=5, seed=142 + c_idx, warmup_epochs=3,
            )
            wm_state = {k: v.detach().cpu().clone() for k, v in m_wm.state_dict().items()}
            torch.save(wm_state, wm_ckpt)
            if ckey in ("1High_Press", "2High_Off"):
                warm_models_for_transfer[ckey] = wm_state
            X_wm = extract_4d(m_wm, b_nb["x_rel"][idxs], b_nb["e_sem"][idxs], device, use_online_gnet=False)
            X_wm_n = extract_4d(m_wm, b_nb_noisy["x_rel"][idxs], b_nb_noisy["e_sem"][idxs], device, use_online_gnet=False)
            np.savez_compressed(wm_cache, X_clean=X_wm, X_noisy=X_wm_n, train_sec=wm_sec, best_loss=wm_loss)
            del m_wm
            torch.cuda.empty_cache()

        warm_tensors_by_cohort[ckey] = (X_wm, X_wm_n)
        res_wm, wm_pts0 = eval_cv5_tulca(
            X_wm, y_c, X_noisy=X_wm_n, save_fold0_pts=(ckey == "3x1_Trips_x_2High")
        )
        res_wm["train_sec"] = round(wm_sec, 1)
        res_wm["best_loss"] = round(wm_loss, 4)

        # 6. Zero-Leak 5-Fold Outcome-Aware Semi-Supervised Fine-Tune
        print(f"    [Outcome-Aware FT] running 5-fold zero-leak FT for {ckey}...")
        t_oa = time.time()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oa_rocs, oa_prs, oa_fish, oa_noisy, oa_head_rocs = [], [], [], [], []
        oa_mpos_list, oa_mtime_list = [], []
        oa_horiz: Dict[int, List[float]] = {h: [] for h in HORIZONS}
        oa_horiz_f: Dict[int, List[float]] = {h: [] for h in HORIZONS}
        oa_sub: Dict[str, List[float]] = {k: [] for k in SUBSYSTEMS}
        oa_sub_f: Dict[str, List[float]] = {k: [] for k in SUBSYSTEMS}
        oa_pts0 = None

        for fold_k, (tr, te) in enumerate(skf.split(np.zeros(len(y_c)), y_c)):
            X_tr_k, X_te_k, X_ten_k, p_head_k = finetune_outcome_aware_fold(
                b_nb, b_nb_noisy, global_state,
                idxs[tr], idxs[te], y_c[tr],
                epochs=18, lr=4.0e-4, batch_size=128, seed=42 + fold_k + c_idx * 10,
            )
            oa_head_rocs.append(float(roc_auc_score(y_c[te], p_head_k)))
            f_res = eval_single_fold_tulca(
                X_tr_k, X_te_k, y_c[tr], y_c[te], X_te_noisy_raw=X_ten_k,
                core_max=4, seed=42, return_pts=(ckey == "3x1_Trips_x_2High" and fold_k == 0),
            )
            oa_rocs.append(f_res["roc"])
            oa_prs.append(f_res["pr"])
            oa_fish.append(f_res["fisher"])
            oa_noisy.append(f_res["noisy_roc"])
            oa_mpos_list.append(f_res["m_pos_energy"])
            oa_mtime_list.append(f_res["m_time_energy"])
            if ckey == "3x1_Trips_x_2High" and fold_k == 0:
                oa_pts0 = (f_res["pts_te"], f_res["y_te"])

            # Angle 2 horizons strictly inside fold k
            for h in HORIZONS:
                if h == 16:
                    oa_horiz[h].append(f_res["roc"])
                    oa_horiz_f[h].append(f_res["fisher"])
                else:
                    hr = eval_single_fold_tulca(X_tr_k[:, :, :h, :], X_te_k[:, :, :h, :], y_c[tr], y_c[te], core_max=4, seed=42)
                    oa_horiz[h].append(hr["roc"])
                    oa_horiz_f[h].append(hr["fisher"])

            # Angle 3 entity subtensors strictly inside fold k
            for sk, v_idx in SUBSYSTEMS.items():
                if sk == "Full-14":
                    oa_sub[sk].append(f_res["roc"])
                    oa_sub_f[sk].append(f_res["fisher"])
                else:
                    sr = eval_single_fold_tulca(X_tr_k[:, v_idx, :, :], X_te_k[:, v_idx, :, :], y_c[tr], y_c[te], core_max=4, seed=42)
                    oa_sub[sk].append(sr["roc"])
                    oa_sub_f[sk].append(sr["fisher"])

        res_oa = {
            "n": int(len(y_c)),
            "n_pos": int((y_c == 1).sum()),
            "cv5_roc_auc": round(float(np.mean(oa_rocs)), 4),
            "cv5_roc_std": round(float(np.std(oa_rocs)), 4),
            "cv5_pr_auc": round(float(np.mean(oa_prs)), 4),
            "cv5_unseen_2d_fisher": round(float(np.mean(oa_fish)), 4),
            "cv5_noisy_roc_auc": round(float(np.mean(oa_noisy)), 4),
            "noise_drop": round(float(np.mean(oa_rocs) - np.mean(oa_noisy)), 4),
            "direct_head_cv5_roc_auc": round(float(np.mean(oa_head_rocs)), 4),
            "train_sec": round(time.time() - t_oa, 1),
        }

        if ckey == "3x1_Trips_x_2High":
            saved_plot_pts["Global_Frozen"] = glob_pts0
            saved_plot_pts["WarmStart_SSL"] = wm_pts0
            saved_plot_pts["Outcome_Aware_FT"] = oa_pts0

        report["angle1_paradigms"][ckey] = {
            "label": clbl.replace("\n", " "),
            "Raw_TULCA": res_raw,
            "Rule_TULCA": res_rule,
            "Global_Frozen_SSL": res_glob,
            "Global_Orig_120ep": res_glob_orig,
            "Tactic_Scratch_SSL": res_scr,
            "WarmStart_Tactic_SSL": res_wm,
            "Outcome_Aware_FT": res_oa,
        }

        # Attention energy comparison (Global vs WarmStart vs Outcome-Aware)
        report["angle1_attention"][ckey] = {
            "Global_Frozen_SSL": eval_mode_attention_full(X_sem_global[idxs], y_c),
            "WarmStart_Tactic_SSL": eval_mode_attention_full(X_wm, y_c),
            "Outcome_Aware_FT": {
                "m_pos": [round(float(v), 5) for v in np.mean(oa_mpos_list, axis=0)],
                "m_time": [round(float(v), 5) for v in np.mean(oa_mtime_list, axis=0)],
            },
        }

        # Angle 2: Horizons for Raw, Global, WarmStart (+ already computed Outcome-Aware)
        h_dict: Dict[str, Dict] = {}
        for h in HORIZONS:
            r_h, _ = eval_cv5_tulca(X_raw[idxs, :, :h, :], y_c)
            g_h, _ = eval_cv5_tulca(X_sem_global[idxs, :, :h, :], y_c)
            w_h, _ = eval_cv5_tulca(X_wm[:, :, :h, :], y_c)
            h_dict[f"T1-{h}"] = {
                "Raw_TULCA": r_h,
                "Global_Frozen_SSL": g_h,
                "WarmStart_Tactic_SSL": w_h,
                "Outcome_Aware_FT": {
                    "cv5_roc_auc": round(float(np.mean(oa_horiz[h])), 4),
                    "cv5_unseen_2d_fisher": round(float(np.mean(oa_horiz_f[h])), 4),
                },
            }
        report["angle2_horizons"][ckey] = h_dict

        # Angle 3: Entity Subtensors
        s_dict: Dict[str, Dict] = {}
        for sk, v_idx in SUBSYSTEMS.items():
            r_s, _ = eval_cv5_tulca(X_raw[idxs][:, v_idx, :, :], y_c)
            g_s, _ = eval_cv5_tulca(X_sem_global[idxs][:, v_idx, :, :], y_c)
            w_s, _ = eval_cv5_tulca(X_wm[:, v_idx, :, :], y_c)
            s_dict[sk] = {
                "Raw_TULCA": r_s,
                "Global_Frozen_SSL": g_s,
                "WarmStart_Tactic_SSL": w_s,
                "Outcome_Aware_FT": {
                    "cv5_roc_auc": round(float(np.mean(oa_sub[sk])), 4),
                    "cv5_unseen_2d_fisher": round(float(np.mean(oa_sub_f[sk])), 4),
                },
            }
        report["angle3_entity_subtensors"][ckey] = s_dict

        print(
            f"  => {ckey} ROC: Raw={res_raw['cv5_roc_auc']:.3f} | Rule={res_rule['cv5_roc_auc']:.3f} | "
            f"Glob={res_glob['cv5_roc_auc']:.3f} | Scr={res_scr['cv5_roc_auc']:.3f} | "
            f"Warm={res_wm['cv5_roc_auc']:.3f} | OA={res_oa['cv5_roc_auc']:.3f} (Head={res_oa['direct_head_cv5_roc_auc']:.3f})"
        )

    # -------------------------------------------------------------------------
    # STEP 5: Angle 4 — Cross-Tactic Zero-Shot Transfer Matrices
    # -------------------------------------------------------------------------
    print("\n[Angle 4] Computing Cross-Tactic Zero-Shot Transfer Matrices...")
    def_col = meta["def_shell"].to_numpy()
    off_col = meta["off_form"].to_numpy()

    def_sem_mat = eval_zero_shot_transfer_matrix(X_sem_global, y_bd, DEF_SHELLS, def_col)
    def_raw_mat = eval_zero_shot_transfer_matrix(X_raw, y_bd, DEF_SHELLS, def_col)
    off_sem_mat = eval_zero_shot_transfer_matrix(X_sem_global, y_bd, OFF_FORMS, off_col)
    off_raw_mat = eval_zero_shot_transfer_matrix(X_raw, y_bd, OFF_FORMS, off_col)

    # Retrained Warm-Start encoder specificity (1High_Press vs 2High_Off)
    spec_res = {}
    target_shells = [("1High_Press", "1High_Press (Cov1/P3)"), ("2High_Off", "2High_Off (Cov4/T2)")]
    for enc_key, enc_state in warm_models_for_transfer.items():
        m_tmp = make_model(b_nb, device)
        m_tmp.load_state_dict({k: v.to(device) for k, v in enc_state.items()})
        m_tmp.eval()
        spec_res[enc_key] = {}
        for tgt_key, tgt_shell in target_shells:
            itgt = np.flatnonzero(def_col == tgt_shell)
            Xt = extract_4d(m_tmp, b_nb["x_rel"][itgt], b_nb["e_sem"][itgt], device, use_online_gnet=False)
            cv_t, _ = eval_cv5_tulca(Xt, y_bd[itgt])
            spec_res[enc_key][tgt_key] = cv_t["cv5_roc_auc"]
        del m_tmp
        torch.cuda.empty_cache()

    report["angle4_transfer"] = {
        "defense_4x4_semantic": def_sem_mat,
        "defense_4x4_raw": def_raw_mat,
        "offense_3x3_semantic": off_sem_mat,
        "offense_3x3_raw": off_raw_mat,
        "warmstart_encoder_specificity": spec_res,
    }
    print(f"  Defense 4x4 off-diag: Sem={def_sem_mat['mean_offdiag']:.4f} vs Raw={def_raw_mat['mean_offdiag']:.4f}")
    print(f"  Offense 3x3 off-diag: Sem={off_sem_mat['mean_offdiag']:.4f} vs Raw={off_raw_mat['mean_offdiag']:.4f}")
    print(f"  WarmStart encoder specificity: {spec_res}")

    # -------------------------------------------------------------------------
    # STEP 6: Angle 5 — Strict 1-to-1 Matched Tactical-Twin Divergence
    # -------------------------------------------------------------------------
    print("\n[Angle 5] Running Strict 1-to-1 Matched Tactical-Twin Divergence...")
    twin_targets = [
        ("3x1_Trips", np.flatnonzero((meta["off_form"] == "3x1_Trips").to_numpy())),
        ("1High_Press", np.flatnonzero((meta["def_shell"] == "1High_Press (Cov1/P3)").to_numpy())),
    ]
    for ckey, cohort_idxs in twin_targets:
        pos_g, neg_g, mean_yd = build_matched_twins(arr_yd, cohort_idxs, y_bd, t_match_end=11)
        M = len(pos_g)
        twin_idxs = np.concatenate([pos_g, neg_g])
        y_twin = np.concatenate([np.ones(M, dtype=np.int64), np.zeros(M, dtype=np.int64)])
        # Build lookup from global idx -> cohort local idx for WarmStart tensor
        g2l = {int(g): i for i, g in enumerate(cohort_idxs)}
        twin_local = np.array([g2l[int(g)] for g in twin_idxs], dtype=np.int64)
        X_wm_full, _ = warm_tensors_by_cohort[ckey]
        X_wm_twin = X_wm_full[twin_local]

        # Pair-grouped 5-Fold CV so matched BD & Stop twin ALWAYS stay in the same fold!
        pair_kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        pair_dummy = np.arange(M)
        horizon_curves: Dict[str, Dict[str, float]] = {f"T1-{h}": {} for h in TWIN_HORIZONS}

        # Run OA FT once per pair-grouped fold and slice horizons inside
        oa_twin_h: Dict[int, List[float]] = {h: [] for h in TWIN_HORIZONS}
        folds_list = list(pair_kf.split(pair_dummy, np.zeros(M)))

        for h in TWIN_HORIZONS:
            r_list, g_list, w_list = [], [], []
            for p_tr, p_te in folds_list:
                tr_l = np.concatenate([p_tr, p_tr + M])
                te_l = np.concatenate([p_te, p_te + M])
                r_list.append(eval_single_fold_tulca(X_raw[twin_idxs[tr_l], :, :h, :], X_raw[twin_idxs[te_l], :, :h, :], y_twin[tr_l], y_twin[te_l])["roc"])
                g_list.append(eval_single_fold_tulca(X_sem_global[twin_idxs[tr_l], :, :h, :], X_sem_global[twin_idxs[te_l], :, :h, :], y_twin[tr_l], y_twin[te_l])["roc"])
                w_list.append(eval_single_fold_tulca(X_wm_twin[tr_l, :, :h, :], X_wm_twin[te_l, :, :h, :], y_twin[tr_l], y_twin[te_l])["roc"])
            horizon_curves[f"T1-{h}"]["Raw_TULCA"] = round(float(np.mean(r_list)), 4)
            horizon_curves[f"T1-{h}"]["Global_Frozen_SSL"] = round(float(np.mean(g_list)), 4)
            horizon_curves[f"T1-{h}"]["WarmStart_Tactic_SSL"] = round(float(np.mean(w_list)), 4)

        for fk, (p_tr, p_te) in enumerate(folds_list):
            tr_l = np.concatenate([p_tr, p_tr + M])
            te_l = np.concatenate([p_te, p_te + M])
            Xtr_oa, Xte_oa, _, _ = finetune_outcome_aware_fold(
                b_nb, b_nb_noisy, global_state,
                twin_idxs[tr_l], twin_idxs[te_l], y_twin[tr_l],
                epochs=16, lr=3.5e-4, batch_size=64, seed=200 + fk,
            )
            for h in TWIN_HORIZONS:
                oa_twin_h[h].append(
                    eval_single_fold_tulca(Xtr_oa[:, :, :h, :], Xte_oa[:, :, :h, :], y_twin[tr_l], y_twin[te_l])["roc"]
                )
        for h in TWIN_HORIZONS:
            horizon_curves[f"T1-{h}"]["Outcome_Aware_FT"] = round(float(np.mean(oa_twin_h[h])), 4)

        # Frame-by-frame (T1..T16) paired Cohen's d divergence curve
        sem_d_curve, sem_p_curve = [], []
        cush_d_curve, press_d_curve = [], []
        # Physical receiver summary per timestep: cushion (ch1) & pressure (ch0) mean over receivers 2..6
        xr_pos = b_nb["x_rel_phys_t16"][pos_g]
        xr_neg = b_nb["x_rel_phys_t16"][neg_g]

        for t in range(16):
            # Out-of-fold LDA score on Warm-Start latent slice at single frame t (node-mean 32d + node-std 32d -> stable 64d)
            Ft = np.concatenate([X_wm_twin[:, :, t, :].mean(axis=1), X_wm_twin[:, :, t, :].std(axis=1)], axis=1)
            oof_scores = np.zeros(2 * M, dtype=np.float64)
            for p_tr, p_te in folds_list:
                tr_l = np.concatenate([p_tr, p_tr + M])
                te_l = np.concatenate([p_te, p_te + M])
                sc = StandardScaler().fit(Ft[tr_l])
                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Ft[tr_l]), y_twin[tr_l])
                oof_scores[te_l] = lda.decision_function(sc.transform(Ft[te_l]))
            diff_sem = oof_scores[:M] - oof_scores[M:]
            sem_d_curve.append(round(paired_cohens_d(diff_sem), 4))
            try:
                p_val = float(stats.wilcoxon(diff_sem).pvalue)
            except ValueError:
                p_val = 1.0
            sem_p_curve.append(round(p_val, 6))

            # Paired physical differences (BD - Stop; cushion positive = more open, pressure negative = less pressure)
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
                "warmstart_semantic_oof_d": sem_d_curve,
                "warmstart_semantic_wilcoxon_p": sem_p_curve,
                "phys_cushion_d": cush_d_curve,
                "phys_neg_pressure_d": press_d_curve,
            },
        }
        print(f"  Twins {ckey}: M={M} pairs, pre-snap err={mean_yd:.2f}yd | T1-3 Warm={horizon_curves['T1-3']['WarmStart_Tactic_SSL']:.3f} -> T1-16 Warm={horizon_curves['T1-16']['WarmStart_Tactic_SSL']:.3f} / OA={horizon_curves['T1-16']['Outcome_Aware_FT']:.3f}")

    # Save JSON report
    json_path = OUT_DIR / "deep_retrain_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved JSON report -> {json_path}")

    # -------------------------------------------------------------------------
    # STEP 7: Generate 4 Publication-Grade Multi-Panel Figures
    # -------------------------------------------------------------------------
    print("[Step 7] Generating 4 multi-panel figures...")
    plot_fig1_paradigms(report, OUT_DIR / "1_retraining_paradigms_comparison.png")
    plot_fig2_horizons_and_entities(report, OUT_DIR / "2_horizon_and_entity_attribution.png")
    plot_fig3_transfer_and_attention(report, OUT_DIR / "3_cross_tactic_transfer_and_attention.png")
    plot_fig4_twins_and_latent(report, saved_plot_pts, OUT_DIR / "4_matched_twin_divergence_and_latent.png")

    print(f"\n=== Completed in {time.time() - t_start:.1f}s ===")


def plot_fig1_paradigms(report: Dict, out_path: Path) -> None:
    cohorts = ["3x1_Trips", "1High_Press", "2High_Off", "3x1_Trips_x_2High"]
    x_labels = ["3x1 Trips\n(Offense)", "1H-Press\n(Cov1 Man)", "2H-Off\n(Cov4 Zone)", "3x1 × 2H\n(Matchup)"]
    methods = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8"),
        ("Rule_TULCA", "Rule Tactical", "#64748b"),
        ("Global_Frozen_SSL", "Global Frozen SSL", "#3b82f6"),
        ("Tactic_Scratch_SSL", "Scratch Tactic SSL", "#f59e0b"),
        ("WarmStart_Tactic_SSL", "Warm-Start Tactic SSL", "#10b981"),
        ("Outcome_Aware_FT", "Outcome-Aware FT (5F)", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.15, 1.1]})
    fig.suptitle(
        "Angle 1: 6-Paradigm Retraining Comparison Inside Fixed Tactics (5-Fold Out-of-Sample CV)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    x = np.arange(len(cohorts))
    w = 0.135

    # Panel A: ROC-AUC
    ax = axes[0]
    for i, (mk, ml, col) in enumerate(methods):
        vals = [report["angle1_paradigms"][c][mk]["cv5_roc_auc"] for c in cohorts]
        bars = ax.bar(x + (i - 2.5) * w, vals, width=w, color=col, label=ml, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if mk in ("Global_Frozen_SSL", "WarmStart_Tactic_SSL", "Outcome_Aware_FT"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90, fontweight="bold")
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.set_ylim(0.45, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_title("(A) Clean Separation (ROC-AUC)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Unseen 2D Fisher Ratio
    ax = axes[1]
    for i, (mk, ml, col) in enumerate(methods):
        vals = [report["angle1_paradigms"][c][mk]["cv5_unseen_2d_fisher"] for c in cohorts]
        bars = ax.bar(x + (i - 2.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if mk in ("Global_Frozen_SSL", "WarmStart_Tactic_SSL", "Outcome_Aware_FT"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Unseen 2D Fisher Ratio", fontsize=10, fontweight="bold")
    ax.set_title("(B) 2D TULCA Projection Separation", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(0.75, max(report["angle1_paradigms"][c][mk]["cv5_unseen_2d_fisher"] for c in cohorts for mk, _, _ in methods) * 1.22))
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Position-Shift (3yd) + Jitter (1yd) Noise Robustness
    ax = axes[2]
    rob_methods = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8"),
        ("Rule_TULCA", "Rule Tactical", "#64748b"),
        ("Global_Frozen_SSL", "Global Frozen", "#3b82f6"),
        ("WarmStart_Tactic_SSL", "Warm-Start SSL", "#10b981"),
        ("Outcome_Aware_FT", "Outcome-Aware FT", "#dc2626"),
    ]
    w2 = 0.16
    for i, (mk, ml, col) in enumerate(rob_methods):
        noisy_vals = [report["angle1_paradigms"][c][mk]["cv5_noisy_roc_auc"] for c in cohorts]
        clean_vals = [report["angle1_paradigms"][c][mk]["cv5_roc_auc"] for c in cohorts]
        offs = x + (i - 2.0) * w2
        ax.bar(offs, noisy_vals, width=w2, color=col, edgecolor="white", linewidth=0.5)
        ax.plot(offs, clean_vals, marker="_", markersize=9, markeredgewidth=2.0, color="#111827", linestyle="none")
        for ox, nv, cv in zip(offs, noisy_vals, clean_vals):
            if mk in ("Raw_TULCA", "WarmStart_Tactic_SSL", "Outcome_Aware_FT"):
                ax.text(ox, nv - 0.032, f"{nv:.2f}", ha="center", va="top", fontsize=6.1, color="white", fontweight="bold", rotation=90)
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.set_ylim(0.42, 0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("ROC-AUC (Bar=Noisy, Tick=Clean)", fontsize=10, fontweight="bold")
    ax.set_title("(C) Shift (3yd) + Jitter (1yd) Robustness", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_horizons_and_entities(report: Dict, out_path: Path) -> None:
    cohorts = ["3x1_Trips", "1High_Press", "2High_Off", "3x1_Trips_x_2High"]
    ctitles = ["3x1 Trips (Same Offense)", "1H-Press Cov1 (Same Def Man)", "2H-Off Cov4 (Same Def Zone)", "3x1 × 2-High (Exact Matchup)"]
    h_keys = [f"T1-{h}" for h in HORIZONS]
    h_x = np.arange(len(HORIZONS))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Angles 2 & 3: Cumulative Early-Detection Horizons & Zero-Ball Entity-Subtensor Attribution",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Top row: Horizon curves (show 2x2? Better: top row 2 aggregated/key cohorts? No, let's plot 4 curves as 2x2? Wait: bottom row needs 2 heatmaps!)
    # So make 2x3 or top row = 4 mini panels via GridSpec!
    plt.close(fig)
    fig = plt.figure(figsize=(18.0, 10.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)
    fig.suptitle(
        "Angles 2 & 3: Early-Detection Horizons (T1-T4 → T1-T16) & Zero-Ball Entity-Subtensor Attribution",
        fontsize=14, fontweight="bold", y=0.98,
    )

    line_specs = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8", "--", "s"),
        ("Global_Frozen_SSL", "Global Frozen SSL", "#3b82f6", "-", "o"),
        ("WarmStart_Tactic_SSL", "Warm-Start Tactic SSL", "#10b981", "-", "^"),
        ("Outcome_Aware_FT", "Outcome-Aware FT (5F)", "#dc2626", "-", "D"),
    ]
    for i, (ck, ct) in enumerate(zip(cohorts, ctitles)):
        ax = fig.add_subplot(gs[0, i])
        for mk, ml, col, ls, mkr in line_specs:
            vals = [report["angle2_horizons"][ck][hk][mk]["cv5_roc_auc"] for hk in h_keys]
            ax.plot(h_x, vals, color=col, ls=ls, marker=mkr, lw=2.1, ms=6.2, label=ml)
        ax.axhline(0.5, color="#1f2937", ls=":", lw=0.9, alpha=0.6)
        ax.set_xticks(h_x)
        ax.set_xticklabels(["T1–4\n(1.6s)", "T1–8\n(3.2s)", "T1–12\n(4.8s)", "T1–16\n(Full)"], fontsize=8.3)
        ax.set_ylim(0.45, 0.85)
        ax.set_title(ct, fontsize=9.8, fontweight="bold")
        if i == 0:
            ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)

    # Bottom row: 2 wide heatmaps (WarmStart Tactic SSL ROC & Delta: Outcome-Aware FT - Raw)
    sub_keys = list(SUBSYSTEMS.keys())
    cshort = ["3x1 Trips", "1H-Press\n(Cov1)", "2H-Off\n(Cov4)", "3x1 ×\n2-High"]

    mat_wm = np.array([[report["angle3_entity_subtensors"][ck][sk]["WarmStart_Tactic_SSL"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])
    mat_oa = np.array([[report["angle3_entity_subtensors"][ck][sk]["Outcome_Aware_FT"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])
    mat_raw = np.array([[report["angle3_entity_subtensors"][ck][sk]["Raw_TULCA"]["cv5_roc_auc"] for ck in cohorts] for sk in sub_keys])

    ax_l = fig.add_subplot(gs[1, 0:2])
    sns.heatmap(
        mat_wm, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.50, vmax=0.76,
        xticklabels=cshort, yticklabels=sub_keys, ax=ax_l,
        cbar_kws={"label": "5-Fold ROC-AUC"}, linewidths=0.6, linecolor="white",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
    )
    ax_l.set_title("(B) Entity-Subtensor ROC: Warm-Start Tactic-SSL (Pure Unsupervised)", fontsize=11, fontweight="bold", pad=8)

    ax_r = fig.add_subplot(gs[1, 2:4])
    mat_delta = mat_oa - mat_raw
    annot_r = np.array([[f"{mat_oa[r, c]:.3f}\n({mat_delta[r, c]:+.3f})" for c in range(len(cohorts))] for r in range(len(sub_keys))])
    sns.heatmap(
        mat_delta, annot=annot_r, fmt="", cmap="RdBu_r", center=0.0, vmin=-0.10, vmax=0.18,
        xticklabels=cshort, yticklabels=sub_keys, ax=ax_r,
        cbar_kws={"label": "Δ ROC-AUC (Outcome-Aware − Raw)"}, linewidths=0.6, linecolor="white",
        annot_kws={"fontsize": 8.8, "fontweight": "bold"},
    )
    ax_r.set_title("(C) Entity-Subtensor ROC: Outcome-Aware FT (Δ vs Raw)", fontsize=11, fontweight="bold", pad=8)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.94))
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.07, right=0.97)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_transfer_and_attention(report: Dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(18.5, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.95, 1.3], hspace=0.40, wspace=0.30)
    fig.suptitle(
        "Angle 4 & Attention Shift: Cross-Tactic Zero-Shot Transfer & TULCA Mode Energy Re-Allocation",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # Panel A: 4x4 Defense Shell Transfer (Semantic with Δ vs Raw)
    d_sem = np.array(report["angle4_transfer"]["defense_4x4_semantic"]["matrix"])
    d_raw = np.array(report["angle4_transfer"]["defense_4x4_raw"]["matrix"])
    d_diff = d_sem - d_raw
    annot_d = np.array([[f"{d_sem[i, j]:.3f}\n({d_diff[i, j]:+.3f})" for j in range(4)] for i in range(4)])

    ax_a = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        d_sem, annot=annot_d, fmt="", cmap="YlGnBu", vmin=0.52, vmax=0.76,
        xticklabels=DEF_SHELL_SHORT, yticklabels=DEF_SHELL_SHORT, ax=ax_a,
        linewidths=0.6, linecolor="white", cbar_kws={"label": "ROC-AUC"},
        annot_kws={"fontsize": 8.0, "fontweight": "bold"},
    )
    ax_a.set_xlabel("Test Defense Shell", fontsize=9.5, fontweight="bold")
    ax_a.set_ylabel("Train Defense Shell", fontsize=9.5, fontweight="bold")
    ax_a.set_title(
        f"(A) 4×4 Defense Transfer: Semantic (Δ vs Raw)\nOff-Diag Mean: Sem {report['angle4_transfer']['defense_4x4_semantic']['mean_offdiag']:.3f} vs Raw {report['angle4_transfer']['defense_4x4_raw']['mean_offdiag']:.3f}",
        fontsize=9.8, fontweight="bold",
    )

    # Panel B: 3x3 Offense Formation Transfer
    o_sem = np.array(report["angle4_transfer"]["offense_3x3_semantic"]["matrix"])
    o_raw = np.array(report["angle4_transfer"]["offense_3x3_raw"]["matrix"])
    o_diff = o_sem - o_raw
    annot_o = np.array([[f"{o_sem[i, j]:.3f}\n({o_diff[i, j]:+.3f})" for j in range(3)] for i in range(3)])

    ax_b = fig.add_subplot(gs[0, 1])
    sns.heatmap(
        o_sem, annot=annot_o, fmt="", cmap="YlGnBu", vmin=0.52, vmax=0.76,
        xticklabels=OFF_FORM_SHORT, yticklabels=OFF_FORM_SHORT, ax=ax_b,
        linewidths=0.6, linecolor="white", cbar_kws={"label": "ROC-AUC"},
        annot_kws={"fontsize": 8.8, "fontweight": "bold"},
    )
    ax_b.set_xlabel("Test Offense Formation", fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Train Offense Formation", fontsize=9.5, fontweight="bold")
    ax_b.set_title(
        f"(B) 3×3 Offense Transfer: Semantic (Δ vs Raw)\nOff-Diag Mean: Sem {report['angle4_transfer']['offense_3x3_semantic']['mean_offdiag']:.3f} vs Raw {report['angle4_transfer']['offense_3x3_raw']['mean_offdiag']:.3f}",
        fontsize=9.8, fontweight="bold",
    )

    # Panel C: WarmStart Encoder Specificity (2x2 bar/heatmap)
    spec = report["angle4_transfer"]["warmstart_encoder_specificity"]
    enc_keys = ["1High_Press", "2High_Off"]
    sp_mat = np.array([[spec[ek][tk] for tk in enc_keys] for ek in enc_keys])
    ax_c = fig.add_subplot(gs[1, 0])
    sns.heatmap(
        sp_mat, annot=True, fmt=".4f", cmap="PuBuGn", vmin=0.62, vmax=0.76,
        xticklabels=["Eval: 1H-Press", "Eval: 2H-Off"],
        yticklabels=["WarmStart:\n1H-Press", "WarmStart:\n2H-Off"],
        ax=ax_c, linewidths=1.0, linecolor="white", cbar=False,
        annot_kws={"fontsize": 11.5, "fontweight": "bold"},
    )
    ax_c.set_title("(C) Warm-Start Encoder Specialization\n(Same vs Cross Coverage 5-Fold ROC)", fontsize=10, fontweight="bold")

    # Panel D: TULCA M_pos node energy shift (1High_Press vs 2High_Off)
    ax_d = fig.add_subplot(gs[0, 2])
    att_1h = report["angle1_attention"]["1High_Press"]
    nx = np.arange(14)
    bw = 0.27
    ax_d.bar(nx - bw, att_1h["Global_Frozen_SSL"]["m_pos"], width=bw, color="#3b82f6", label="Global Frozen")
    ax_d.bar(nx, att_1h["WarmStart_Tactic_SSL"]["m_pos"], width=bw, color="#10b981", label="Warm-Start SSL")
    ax_d.bar(nx + bw, att_1h["Outcome_Aware_FT"]["m_pos"], width=bw, color="#dc2626", label="Outcome-Aware FT")
    ax_d.set_xticks(nx)
    ax_d.set_xticklabels(NODE_LABELS_SHORT, rotation=45, ha="right", fontsize=7.6)
    ax_d.set_ylabel("Normalized Energy", fontsize=9.5, fontweight="bold")
    ax_d.set_title("(D) 1H-Press (Cov1): TULCA Node Attention (M_pos)", fontsize=10.2, fontweight="bold")
    ax_d.legend(fontsize=8.0, loc="upper right")
    ax_d.grid(axis="y", alpha=0.3)

    # Panel E: TULCA M_time temporal energy shift (3x1_Trips_x_2High)
    ax_e = fig.add_subplot(gs[1, 1:3])
    att_m = report["angle1_attention"]["3x1_Trips_x_2High"]
    tx = np.arange(16)
    ax_e.plot(tx, att_m["Global_Frozen_SSL"]["m_time"], marker="o", lw=2.2, color="#3b82f6", label="Global Frozen SSL")
    ax_e.plot(tx, att_m["WarmStart_Tactic_SSL"]["m_time"], marker="^", lw=2.2, color="#10b981", label="Warm-Start Tactic-SSL")
    ax_e.plot(tx, att_m["Outcome_Aware_FT"]["m_time"], marker="D", lw=2.2, color="#dc2626", label="Outcome-Aware FT (5F Mean)")
    ax_e.set_xticks(tx)
    ax_e.set_xticklabels([f"T{t+1}" for t in range(16)], fontsize=8.5)
    ax_e.set_ylabel("Normalized Temporal Energy", fontsize=9.5, fontweight="bold")
    ax_e.set_xlabel("Semantic Timestep (T1 = Snap → T16 = Ball Arrival)", fontsize=9.5, fontweight="bold")
    ax_e.set_title("(E) 3x1 × 2-High Exact Matchup: TULCA Temporal Attention Shift (M_time)", fontsize=10.5, fontweight="bold")
    ax_e.legend(fontsize=9.0, loc="upper right")
    ax_e.grid(alpha=0.3)

    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.07, right=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_twins_and_latent(
    report: Dict,
    saved_plot_pts: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(18.5, 9.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)
    fig.suptitle(
        "Angle 5: Strict 1-to-1 Matched Tactical-Twin Divergence & Unseen 2D TULCA Latent Separation",
        fontsize=14, fontweight="bold", y=0.98,
    )

    h_keys = [f"T1-{h}" for h in TWIN_HORIZONS]
    hx = np.arange(len(TWIN_HORIZONS))
    lspecs = [
        ("Raw_TULCA", "Raw (x,y,s)", "#94a3b8", "--", "s"),
        ("Global_Frozen_SSL", "Global Frozen SSL", "#3b82f6", "-", "o"),
        ("WarmStart_Tactic_SSL", "Warm-Start Tactic SSL", "#10b981", "-", "^"),
        ("Outcome_Aware_FT", "Outcome-Aware FT (5F)", "#dc2626", "-", "D"),
    ]

    # Top-left: 3x1_Trips Matched Twins Horizon ROC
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
    ax.set_title(f"(A) 3x1 Trips Twins ({tw_3x1['n_pairs']} Pairs, Pre-Snap err={tw_3x1['mean_t0_10_player_diff_yd']:.2f}yd)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.3)

    # Top-middle: 1High_Press Matched Twins Horizon ROC
    tw_1h = report["angle5_matched_twins"]["1High_Press"]
    ax = fig.add_subplot(gs[0, 1])
    for mk, ml, col, ls, mkr in lspecs:
        vals = [tw_1h["horizon_roc"][hk][mk] for hk in h_keys]
        ax.plot(hx, vals, color=col, ls=ls, marker=mkr, lw=2.2, ms=6.5, label=ml)
    ax.axhline(0.5, color="#111827", ls=":", lw=1.1, alpha=0.6)
    ax.set_xticks(hx)
    ax.set_xticklabels(["T1–3\n(Snap)", "T1–6\n(Stem)", "T1–10\n(Break)", "T1–16\n(Arrival)"], fontsize=8.8)
    ax.set_ylim(0.42, 0.85)
    ax.set_title(f"(B) 1H-Press Twins ({tw_1h['n_pairs']} Pairs, Pre-Snap err={tw_1h['mean_t0_10_player_diff_yd']:.2f}yd)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)

    # Top-right: Frame-by-Frame Paired Cohen's d Curve (3x1_Trips + 1High_Press overlay)
    ax = fig.add_subplot(gs[0, 2])
    tx = np.arange(16)
    ax.plot(tx, tw_3x1["paired_d_curve"]["warmstart_semantic_oof_d"], color="#10b981", lw=2.4, marker="^", ms=5.5, label="3x1 Semantic OOF (d)")
    ax.plot(tx, tw_1h["paired_d_curve"]["warmstart_semantic_oof_d"], color="#059669", lw=2.0, ls="--", marker="o", ms=4.5, label="1H-Press Semantic OOF (d)")
    ax.plot(tx, tw_3x1["paired_d_curve"]["phys_cushion_d"], color="#f59e0b", lw=2.0, label="3x1 Phys Cushion (d)")
    ax.plot(tx, tw_3x1["paired_d_curve"]["phys_neg_pressure_d"], color="#6366f1", lw=2.0, ls=":", label="3x1 Phys −Pressure (d)")
    ax.axhline(0.0, color="#111827", ls=":", lw=1.0, alpha=0.6)
    ax.axhline(0.5, color="#dc2626", ls="--", lw=0.9, alpha=0.45)
    ax.text(15.2, 0.518, "Medium Effect (d=0.5)", fontsize=7.5, color="#dc2626", alpha=0.85, ha="right")
    ax.set_xticks(tx[::2])
    ax.set_xticklabels([f"T{t+1}" for t in tx[::2]], fontsize=8.5)
    ax.set_xlabel("Timestep (T1 = Snap → T16 = Arrival)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Paired Cohen's d (BD − Stop)", fontsize=9.8, fontweight="bold")
    ax.set_title("(C) Frame-by-Frame Twin Divergence (Non-Causal Sem vs Inst. Phys)", fontsize=9.6, fontweight="bold")
    ax.set_ylim(-0.60, 0.68)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax.grid(alpha=0.3)

    # Bottom row: Unseen Fold-0 2D TULCA Scatter for 3x1_Trips x 2-High Exact Matchup
    scatter_specs = [
        ("Global_Frozen", "(D) 3x1×2H Unseen Fold 0: Global Frozen SSL"),
        ("WarmStart_SSL", "(E) 3x1×2H Unseen Fold 0: Warm-Start Tactic-SSL"),
        ("Outcome_Aware_FT", "(F) 3x1×2H Unseen Fold 0: Outcome-Aware FT"),
    ]
    for col_i, (skey, stitle) in enumerate(scatter_specs):
        ax = fig.add_subplot(gs[1, col_i])
        pts, yte = saved_plot_pts[skey]
        m0 = yte == 0
        m1 = yte == 1
        ax.scatter(pts[m0, 0], pts[m0, 1], c="#2563eb", alpha=0.55, s=34, label="Defense Stop (y=0)", edgecolors="white", linewidths=0.4)
        ax.scatter(pts[m1, 0], pts[m1, 1], c="#dc2626", alpha=0.85, s=48, marker="^", label="Breakdown (y=1)", edgecolors="white", linewidths=0.4)
        # Plot class centroids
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
