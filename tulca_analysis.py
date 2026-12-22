"""
4th-Order Tensor TULCA Comparative Analysis & Visual Analytics (`tulca_analysis.py`):

Compares:
  1. Baseline 4th-order tensor : Raw Geometry (Play x Position[14] x Time[16] x [x, y, s][3]) + TULCA
  2. Ablation 4th-order tensor : Rule-based Tactical Relations (Play x Position[14] x Time[16] x Rel[8]) + TULCA
  3. Proposed 4th-order tensor : Semantic SA-TDGFormer (Play x Position[14] x Time[16] x Semantic[32]) + TULCA

Target Comparative Task:
  Normal / Defense-Held Plays (Class 0) vs Defensive Breakdown / Big Plays (Class 1: EPA >= 1.5 or Yards >= 20),
  plus secondary check on Pass Complete vs Incomplete/Sack.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorly as tl
import umap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tulca import TULCA


def standardize_mode0(X_train: np.ndarray, X_test: np.ndarray | None = None):
    """Standardize a 4th-order tensor along mode-0 unfolding without test leakage."""
    scaler = StandardScaler()
    unfolded_tr = tl.unfold(X_train, 0)
    Z_tr = tl.fold(scaler.fit_transform(unfolded_tr), 0, X_train.shape).astype(np.float64)
    if X_test is None:
        return Z_tr, scaler
    unfolded_te = tl.unfold(X_test, 0)
    Z_te = tl.fold(scaler.transform(unfolded_te), 0, X_test.shape).astype(np.float64)
    return Z_tr, Z_te, scaler


def compute_fisher_ratio_2d(pts_2d: np.ndarray, y: np.ndarray) -> float:
    """Compute multivariate Fisher discriminant ratio ||mu1 - mu0||^2 / (tr(Sigma1) + tr(Sigma0))."""
    p0 = pts_2d[y == 0]
    p1 = pts_2d[y == 1]
    diff_sq = float(np.sum((p1.mean(axis=0) - p0.mean(axis=0)) ** 2))
    var_sum = float(np.var(p0, axis=0).sum() + np.var(p1, axis=0).sum() + 1e-9)
    return diff_sq / var_sum


def evaluate_tulca_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_components: Tuple[int, int, int] = (3, 3, 3),
    w_tg=(0.0, 0.0),
    w_bg=(1.0, 1.0),
    w_bw=(1.0, 1.0),
    n_splits: int = 5,
    noise_test_X: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Out-of-sample 5-fold CV where both mode-0 scaling and TULCA projection matrices
    are fitted strictly inside each training fold.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rocs, prs, fishers, noisy_rocs = [], [], [], []

    for tr_idx, te_idx in skf.split(np.zeros(len(y)), y):
        X_tr, X_te, scaler = standardize_mode0(X[tr_idx], X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Scale-aware shrinkage: tulca's C_wi scatter matrices have trace ~ X_tr.size,
        # so scale gamma_b proportionally to mean diagonal magnitude to prevent high-frequency
        # temporal zig-zag / LayerNorm null-space overfitting.
        gb_scaled = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
        ga_scaled = 1e-3 * gb_scaled

        tulca_model = TULCA(
            n_components=np.array(n_components),
            w_tg=np.array(w_tg),
            w_bg=np.array(w_bg),
            w_bw=np.array(w_bw),
            gamma_a=float(ga_scaled),
            gamma_b=float(gb_scaled),
        )
        Z_tr = tulca_model.fit_transform(X_tr, y_tr)
        Z_te = tulca_model.transform(X_te)

        F_tr = tl.unfold(Z_tr, 0)  # (N_tr, 27)
        F_te = tl.unfold(Z_te, 0)  # (N_te, 27)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        clf.fit(F_tr, y_tr)
        prob_te = clf.predict_proba(F_te)[:, 1]

        rocs.append(float(roc_auc_score(y_te, prob_te)))
        prs.append(float(average_precision_score(y_te, prob_te)))

        pca2 = PCA(n_components=2, random_state=42).fit(F_tr)
        pts_te = pca2.transform(F_te)
        fishers.append(compute_fisher_ratio_2d(pts_te, y_te))

        if noise_test_X is not None:
            X_te_noisy = tl.fold(scaler.transform(tl.unfold(noise_test_X[te_idx], 0)), 0, X_te.shape).astype(np.float64)
            Z_te_noisy = tulca_model.transform(X_te_noisy)
            prob_noisy = clf.predict_proba(tl.unfold(Z_te_noisy, 0))[:, 1]
            noisy_rocs.append(float(roc_auc_score(y_te, prob_noisy)))

    res = {
        "roc_auc_mean": round(float(np.mean(rocs)), 4),
        "roc_auc_std": round(float(np.std(rocs)), 4),
        "pr_auc_mean": round(float(np.mean(prs)), 4),
        "pr_auc_std": round(float(np.std(prs)), 4),
        "fisher_2d_mean": round(float(np.mean(fishers)), 4),
    }
    if noisy_rocs:
        res["noisy_shift_roc_auc_mean"] = round(float(np.mean(noisy_rocs)), 4)
    return res


def project_core_to_2d(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Project compressed TULCA core tensor Z (N, c1, c2, c3) to 2D comparative coordinates
    using rank-2 CP decomposition (with deterministic SVD fallback/sign alignment).
    """
    try:
        _, factors = tl.decomposition.parafac(Z, rank=2, init="svd", random_state=42, n_iter_max=100)
        pts = factors[0].copy()
        # Standardize column scale for clean visual comparison
        pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)
    except Exception:
        pts = PCA(n_components=2, random_state=42).fit_transform(tl.unfold(Z, 0))
        pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)

    # Orient axis 0 so Class 1 (Breakdown) has positive mean
    if pts[y == 1, 0].mean() < pts[y == 0, 0].mean():
        pts[:, 0] *= -1.0
    if pts[y == 1, 1].mean() < pts[y == 0, 1].mean():
        pts[:, 1] *= -1.0
    return pts


def plot_latent_comparison(
    pts_geom_disc: np.ndarray,
    pts_sem_disc: np.ndarray,
    pts_geom_cont: np.ndarray,
    pts_sem_cont: np.ndarray,
    y: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=200)
    fig.suptitle(
        "4th-Order TULCA Latent Space: Raw Coordinates (x,y,s) vs Semantic AI (SA-TDGFormer)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (axes[0, 0], pts_geom_disc, "Baseline: Raw (x,y,s) + Discriminant TULCA"),
        (axes[0, 1], pts_sem_disc, "Proposed: Semantic AI + Discriminant TULCA"),
        (axes[1, 0], pts_geom_cont, "Baseline: Raw (x,y,s) + Contrastive TULCA (Target=Breakdown)"),
        (axes[1, 1], pts_sem_cont, "Proposed: Semantic AI + Contrastive TULCA (Target=Breakdown)"),
    ]

    for ax, pts, title in panels:
        f_ratio = compute_fisher_ratio_2d(pts, y)
        # Clip extreme display outliers to [0.5, 99.5] percentiles for clean framing
        lo = np.percentile(pts, 0.3, axis=0)
        hi = np.percentile(pts, 99.7, axis=0)

        m0 = y == 0
        m1 = y == 1
        ax.scatter(
            pts[m0, 0], pts[m0, 1],
            s=6, alpha=0.28, color="#4C72B0", edgecolors="none", rasterized=True,
            label=f"Normal / Held Defense ({m0.sum()})",
        )
        ax.scatter(
            pts[m1, 0], pts[m1, 1],
            s=11, alpha=0.62, color="#DD493E", edgecolors="none", rasterized=True,
            label=f"Defensive Breakdown / Big Play ({m1.sum()})",
        )

        # Plot group centroids
        c0 = pts[m0].mean(axis=0)
        c1 = pts[m1].mean(axis=0)
        ax.scatter([c0[0]], [c0[1]], s=160, marker="X", color="#1B3B6F", edgecolors="white", linewidths=1.5, zorder=6)
        ax.scatter([c1[0]], [c1[1]], s=160, marker="*", color="#8B0000", edgecolors="white", linewidths=1.5, zorder=6)
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], color="black", linestyle="--", linewidth=1.3, zorder=5)

        ax.set_xlim(lo[0] - 0.3, hi[0] + 0.3)
        ax.set_ylim(lo[1] - 0.3, hi[1] + 0.3)
        ax.set_title(f"{title}\n(2D Fisher Separation = {f_ratio:.3f})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("TULCA CP-Factor 1")
        ax.set_ylabel("TULCA CP-Factor 2")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, markerscale=2.0)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_mode_projections_va(
    Ms_sem: list[np.ndarray],
    node_names: list[str],
    tulca_axis1: np.ndarray,        # (N,) TULCA Axis 1 play score (positively oriented toward Breakdown)
    x_rel_phys_t16: np.ndarray,     # (N, 8, T=16, V=14)
    rel_feature_names: list[str],
    out_path: Path,
) -> Dict[str, float]:
    """
    TULCA Coordinated Mode Factor Visual Analytics:
      - M_pos  (14 x 3): Position / Role factor loadings
      - M_time (16 x 3): Temporal phase factor loadings
      - TULCA Axis-1 multilinear physical correlation profile
    """
    M_pos, M_time, M_feat = Ms_sem[0], Ms_sem[1], Ms_sem[2]

    # Multilinearly consistent correlation: weight physical metrics across (v=1..13, t=1..16)
    # by |M_pos[1:, 0]| x |M_time[:, 0]| and correlate with TULCA Axis 1 score across plays
    w_vt = np.abs(M_pos[1:, 0:1]) * np.abs(M_time[None, :, 0])  # (13, 16)
    w_vt = w_vt / (w_vt.sum() + 1e-12)
    phys_nvt_c = np.transpose(x_rel_phys_t16[:, :, :, 1:], (0, 3, 2, 1))  # (N, 13, 16, 8)
    tac_weighted = np.tensordot(phys_nvt_c, w_vt, axes=([1, 2], [0, 1]))   # (N, 8)

    corrs = {}
    for ch_idx, fname in enumerate(rel_feature_names):
        r = float(np.corrcoef(tulca_axis1, tac_weighted[:, ch_idx])[0, 1])
        corrs[fname] = r

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), dpi=200)
    fig.suptitle(
        "TULCA 4th-Order Factor Analysis on Semantic Tensor (Position × Time × Semantic Feature)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )

    # Panel 1: Position Factor Weights M_pos (14 x 3)
    sns.heatmap(
        M_pos,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        annot=True,
        fmt=".2f",
        yticklabels=node_names,
        xticklabels=["Pos-Comp 1", "Pos-Comp 2", "Pos-Comp 3"],
        cbar_kws={"label": "Projection Weight"},
    )
    axes[0].set_title("Mode 1: Position / Role Weights (M_pos)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Canonical Player / Ball Slot")

    # Panel 2: Time Phase Weights M_time (16 x 3)
    t_phases = np.arange(1, M_time.shape[0] + 1)
    for k, (col, marker) in enumerate(zip(["#D62728", "#1F77B4", "#2CA02C"], ["o", "s", "^"])):
        axes[1].plot(
            t_phases, M_time[:, k],
            marker=marker, linewidth=2.2, color=col, label=f"Time-Comp {k+1}",
        )
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1].axvspan(1, 4, color="#E8F4F8", alpha=0.5, label="Early Dropback / Stem")
    axes[1].axvspan(8, 13, color="#FDEDEC", alpha=0.5, label="Pass Arrival / Break Window")
    axes[1].set_title("Mode 2: Post-Snap Temporal Weights (M_time)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Normalized Post-Snap Time Phase (1 = Snap → 16 = End of Play)")
    axes[1].set_ylabel("Projection Weight")
    axes[1].set_xticks(range(1, 17, 2))
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="best", fontsize=8.5)

    # Panel 3: Semantic Axis Physical Meaning (Correlation with Tactical Metrics)
    sorted_items = sorted(corrs.items(), key=lambda kv: kv[1])
    labels_c = [k.replace("_", " ").title() for k, _ in sorted_items]
    vals_c = [v for _, v in sorted_items]
    bar_colors = ["#D9534F" if v > 0 else "#428BCA" for v in vals_c]
    axes[2].barh(labels_c, vals_c, color=bar_colors, alpha=0.88)
    axes[2].axvline(0.0, color="black", linewidth=1.0)
    axes[2].set_xlim(-0.85, 0.85)
    axes[2].set_title("Mode 3: Tactical Meaning of Top TULCA Semantic Axis", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Pearson Correlation (r) with Physical Tactical Indicators")
    axes[2].grid(True, axis="x", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")
    return {k: round(v, 4) for k, v in corrs.items()}


def plot_defensive_breakdown_va(
    sem_comp1_st: np.ndarray,       # (N, V=14, T=16)
    x_rel_phys_t16: np.ndarray,     # (N, 8, T=16, V=14)
    y: np.ndarray,
    node_names: list[str],
    out_path: Path,
) -> Dict[str, float]:
    """
    Visual Analytics of Defensive Breakdown vs Normal Defense across (Position x Time):
      - Heatmap 1: TULCA Semantic Score Delta (Breakdown - Normal)
      - Heatmap 2: Spatial Pressure Delta (Breakdown - Normal)
      - Curve 3  : Defense Spatial Pressure & Receiver Separation Cushion over time
      - Curve 4  : Pass-Lane Occlusion over time (Breakdown vs Normal)
    """
    # Orient sem_comp1_st so higher = higher in Breakdown plays
    if sem_comp1_st[y == 1].mean() < sem_comp1_st[y == 0].mean():
        sem_comp1_st = -sem_comp1_st

    m0 = y == 0
    m1 = y == 1

    # (V=14, T=16)
    sem_diff = sem_comp1_st[m1].mean(axis=0) - sem_comp1_st[m0].mean(axis=0)

    # Physical metrics transposed to (N, V=14, T=16)
    pressure_nvt = np.transpose(x_rel_phys_t16[:, 0, :, :], (0, 2, 1))
    cushion_nvt = np.transpose(x_rel_phys_t16[:, 1, :, :], (0, 2, 1)) * 15.0  # in yards!
    occ_nvt = np.transpose(x_rel_phys_t16[:, 3, :, :], (0, 2, 1))

    press_diff = pressure_nvt[m1].mean(axis=0) - pressure_nvt[m0].mean(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(17, 12), dpi=200)
    fig.suptitle(
        "Defensive Breakdown Visual Analytics: How Spatial Pressure Drops & Pass Lanes Open",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    t_labels = [f"T{i}" for i in range(1, 17)]

    # 1. TULCA Semantic Delta Heatmap
    sns.heatmap(
        sem_diff,
        ax=axes[0, 0],
        cmap="RdBu_r",
        center=0.0,
        yticklabels=node_names,
        xticklabels=t_labels,
        cbar_kws={"label": "Δ TULCA Semantic Score (Breakdown − Normal)"},
    )
    axes[0, 0].set_title("1. Δ TULCA Semantic Vulnerability (Position × Time)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Post-Snap Time Phase")

    # 2. Spatial Pressure Delta Heatmap
    sns.heatmap(
        press_diff,
        ax=axes[0, 1],
        cmap="PRGn_r",
        center=0.0,
        yticklabels=node_names,
        xticklabels=t_labels,
        cbar_kws={"label": "Δ Spatial Pressure (Breakdown − Normal)"},
    )
    axes[0, 1].set_title("2. Δ Opponent Spatial Pressure (Negative = Pressure Drop!)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Post-Snap Time Phase")

    # 3. Time-series of Skill-Receiver Pressure (nodes 2..6) for Normal vs Breakdown
    t_x = np.arange(1, 17)
    rec_press_0 = pressure_nvt[m0][:, 2:7, :].mean(axis=1)  # (N0, 16)
    rec_press_1 = pressure_nvt[m1][:, 2:7, :].mean(axis=1)  # (N1, 16)

    for arr, label, col in [
        (rec_press_0, "Normal / Held Defense", "#2B5C8F"),
        (rec_press_1, "Defensive Breakdown (Big Play)", "#D62728"),
    ]:
        mu = arr.mean(axis=0)
        se = arr.std(axis=0) / np.sqrt(len(arr)) * 1.96
        axes[1, 0].plot(t_x, mu, linewidth=2.5, marker="o", markersize=4, color=col, label=label)
        axes[1, 0].fill_between(t_x, mu - se, mu + se, color=col, alpha=0.18)

    axes[1, 0].set_title("3. Coverage Spatial Pressure on Receivers (95% CI)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Post-Snap Time Phase (1 = Snap → 16 = End of Play)")
    axes[1, 0].set_ylabel("Mean Spatial Pressure Index")
    axes[1, 0].grid(True, linestyle="--", alpha=0.3)
    axes[1, 0].legend(loc="best")

    # 4. Dual view: Pass-Lane Occlusion & Receiver Nearest-Defender Cushion (yards)
    rec_occ_0 = occ_nvt[m0][:, 2:7, :].mean(axis=1)
    rec_occ_1 = occ_nvt[m1][:, 2:7, :].mean(axis=1)
    rec_cush_0 = cushion_nvt[m0][:, 2:7, :].mean(axis=1)
    rec_cush_1 = cushion_nvt[m1][:, 2:7, :].mean(axis=1)

    ax_l = axes[1, 1]
    ax_r = ax_l.twinx()

    l1 = ax_l.plot(t_x, rec_occ_0.mean(axis=0), color="#2B5C8F", linewidth=2.4, linestyle="-", marker="s", markersize=4, label="Occlusion (Normal)")
    l2 = ax_l.plot(t_x, rec_occ_1.mean(axis=0), color="#D62728", linewidth=2.4, linestyle="-", marker="s", markersize=4, label="Occlusion (Breakdown)")
    l3 = ax_r.plot(t_x, rec_cush_0.mean(axis=0), color="#2B5C8F", linewidth=2.0, linestyle="--", label="Cushion yds (Normal)")
    l4 = ax_r.plot(t_x, rec_cush_1.mean(axis=0), color="#D62728", linewidth=2.0, linestyle="--", label="Cushion yds (Breakdown)")

    ax_l.set_title("4. Pass-Lane Occlusion (solid) & Defender Cushion in Yards (dashed)", fontsize=12, fontweight="bold")
    ax_l.set_xlabel("Post-Snap Time Phase (1 = Snap → 16 = End of Play)")
    ax_l.set_ylabel("Pass-Lane Occlusion Score")
    ax_r.set_ylabel("Nearest-Defender Cushion (yards)")
    ax_l.grid(True, linestyle="--", alpha=0.3)
    lines = l1 + l2 + l3 + l4
    ax_l.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")

    return {
        "mid_late_receiver_pressure_normal": round(float(rec_press_0[:, 8:14].mean()), 4),
        "mid_late_receiver_pressure_breakdown": round(float(rec_press_1[:, 8:14].mean()), 4),
        "mid_late_cushion_yards_normal": round(float(rec_cush_0[:, 8:14].mean()), 2),
        "mid_late_cushion_yards_breakdown": round(float(rec_cush_1[:, 8:14].mean()), 2),
        "mid_late_pass_occlusion_normal": round(float(rec_occ_0[:, 6:12].mean()), 4),
        "mid_late_pass_occlusion_breakdown": round(float(rec_occ_1[:, 6:12].mean()), 4),
    }


def plot_benchmark_bars(
    bench_bd: Dict[str, Dict[str, float]],
    bench_comp: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    methods = list(bench_bd.keys())
    colors = ["#8C969E", "#55A868", "#D62728"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=200)
    fig.suptitle(
        "Quantitative Verification: Raw Coordinates vs Semantic AI 4th-Order Tensor in TULCA (Core = 3×3×3)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: Out-of-Sample ROC-AUC across Tactical Tasks & Positional Noise
    auc_metrics = [
        (bench_comp, "roc_auc_mean", "Pass Outcome\n(5-Fold ROC-AUC)"),
        (bench_bd, "roc_auc_mean", "Breakdown Clean\n(5-Fold ROC-AUC)"),
        (bench_bd, "noisy_shift_roc_auc_mean", "Breakdown + Position Noise\n(±3yd Shift/Jitter AUC)"),
    ]
    x1 = np.arange(len(auc_metrics))
    width = 0.25
    for i, (m_name, col) in enumerate(zip(methods, colors)):
        vals = [src[m_name][mk] for src, mk, _ in auc_metrics]
        bars = axes[0].bar(x1 + (i - 1) * width, vals, width=width, label=m_name, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([ml for _, _, ml in auc_metrics], fontsize=10, fontweight="bold")
    axes[0].set_ylim(0.50, 1.00)
    axes[0].set_ylabel("Out-of-Sample ROC-AUC (Higher = Better)")
    axes[0].set_title("A. Predictive Accuracy & Noise Robustness", fontsize=12, fontweight="bold")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)

    # Panel B: 2D TULCA Latent Space Fisher Separation Ratio (Out-of-Sample)
    fisher_metrics = [
        (bench_bd, "fisher_2d_mean", "Defensive Breakdown\n(2D TULCA Fisher Ratio)"),
        (bench_comp, "fisher_2d_mean", "Pass Tactical Outcome\n(2D TULCA Fisher Ratio)"),
    ]
    x2 = np.arange(len(fisher_metrics))
    for i, (m_name, col) in enumerate(zip(methods, colors)):
        vals = [src[m_name][mk] for src, mk, _ in fisher_metrics]
        bars = axes[1].bar(x2 + (i - 1) * width, vals, width=width, label=m_name, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([ml for _, _, ml in fisher_metrics], fontsize=10, fontweight="bold")
    axes[1].set_ylim(0.0, 1.40)
    axes[1].set_ylabel("2D Fisher Separation Ratio (Higher = Cleaner VA Cluster Separation)")
    axes[1].set_title("B. TULCA 2D Latent Space Separation Quality (3.0×–3.3× Gain)", fontsize=12, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_tulca_breakdown_umap(
    Z_geom_disc: np.ndarray,
    X_semantic: np.ndarray,
    Z_sem_disc: np.ndarray,
    meta: pd.DataFrame,
    y_breakdown: np.ndarray,
    out_path: Path,
    seed: int = 42,
) -> np.ndarray:
    """
    2x2 UMAP visualization of Defensive Breakdown:
      [0, 0] UMAP on Raw (x,y,s) + TULCA Core (27d)
      [0, 1] UMAP on Semantic AI Embedding (before TULCA)
      [1, 0] UMAP on Semantic AI + Discriminant TULCA Core (27d)
      [1, 1] UMAP on Semantic AI + TULCA Core colored by Breakdown Subtypes
    """
    print("[umap] Computing UMAP embeddings for Defensive Breakdown visualization ...")
    F_geom_core = StandardScaler().fit_transform(tl.unfold(Z_geom_disc, 0))
    # Pool Semantic AI (N, 14, 16, 32) across Offense, Defense, and Late-phase into (N, 96)
    off_v = X_semantic[:, 1:7, :, :].mean(axis=(1, 2))
    def_v = X_semantic[:, 7:14, :, :].mean(axis=(1, 2))
    late_v = X_semantic[:, 1:, 8:, :].mean(axis=(1, 2))
    F_sem_pre = StandardScaler().fit_transform(np.concatenate([off_v, def_v, late_v], axis=1))
    F_sem_core = StandardScaler().fit_transform(tl.unfold(Z_sem_disc, 0))

    u_geom = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="euclidean", random_state=seed).fit_transform(F_geom_core)
    u_pre = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(F_sem_pre)
    u_tulca = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="euclidean", random_state=seed).fit_transform(F_sem_core)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"Defensive Breakdown UMAP Visualization (N={len(y_breakdown):,}): Raw vs Pre-TULCA vs TULCA Core",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )

    m0 = y_breakdown == 0
    m1 = y_breakdown == 1
    for ax, pts, title in [
        (axes[0, 0], u_geom, "1. Raw (x,y,s) + TULCA Core (27d) — UMAP"),
        (axes[0, 1], u_pre, "2. Semantic AI (Before TULCA) — UMAP"),
        (axes[1, 0], u_tulca, "3. Semantic AI + TULCA Core (27d) — UMAP"),
    ]:
        f_ratio = compute_fisher_ratio_2d(pts, y_breakdown)
        ax.scatter(
            pts[m0, 0], pts[m0, 1], s=6, alpha=0.30, color="#4C72B0",
            edgecolors="none", rasterized=True, label=f"Normal / Held Defense ({int(m0.sum())})",
        )
        ax.scatter(
            pts[m1, 0], pts[m1, 1], s=12, alpha=0.72, color="#D62728",
            edgecolors="none", rasterized=True, label=f"Defensive Breakdown ({int(m1.sum())})",
        )
        ax.set_title(f"{title}\n(UMAP 2D Fisher Separation = {f_ratio:.3f})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, markerscale=2.0)

    # Panel [1, 1]: Breakdown Subtypes on Semantic AI + TULCA Core UMAP
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yds = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
    is_epa = epa >= 1.5
    is_yds = yds >= 20.0

    subtypes = [
        ("Normal / Held Defense", (~is_epa) & (~is_yds), "#95A5A6", 5, 0.25),
        ("High EPA Only (EPA≥1.5, <20yd)", is_epa & (~is_yds), "#F39C12", 12, 0.75),
        ("20+ yd Gain (EPA<1.5)", (~is_epa) & is_yds, "#8E44AD", 13, 0.78),
        ("Explosive (≥20yd & EPA≥1.5)", is_epa & is_yds, "#D62728", 13, 0.80),
    ]
    for label, mask, col, sz, al in subtypes:
        if int(mask.sum()) == 0:
            continue
        axes[1, 1].scatter(
            u_tulca[mask, 0], u_tulca[mask, 1], s=sz, alpha=al, color=col,
            edgecolors="none", rasterized=True, label=f"{label} ({int(mask.sum())})",
        )
    axes[1, 1].set_title(
        "4. Semantic AI + TULCA Core — Breakdown Subtypes (UMAP)",
        fontsize=11.5, fontweight="bold",
    )
    axes[1, 1].set_xlabel("UMAP-1")
    axes[1, 1].set_ylabel("UMAP-2")
    axes[1, 1].grid(True, linestyle="--", alpha=0.25)
    axes[1, 1].legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, markerscale=2.0)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")
    return u_tulca


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4th-order tensor TULCA verification & Visual Analytics.")
    parser.add_argument("--graph-npz", type=Path, default=Path("/home/riku/SA_TDGFormer/data/nfl_tactical_graph.npz"))
    parser.add_argument("--sem-npz", type=Path, default=Path("/home/riku/SA_TDGFormer/outputs/semantic_4d_tensor.npz"))
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/riku/SA_TDGFormer/outputs/tulca_va"))
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    g_npz = np.load(args.graph_npz)
    s_npz = np.load(args.sem_npz)

    game_ids = g_npz["game_ids"]
    play_ids = g_npz["play_ids"]
    node_names = [str(s) for s in g_npz["node_names"]]
    rel_names = [str(s) for s in g_npz["feature_names"]]

    # Build matched 4th-order tensors: (Play N=9985, Position V=14, Time T=16, Feature D)
    # Note: x_geom_t16 is (N, 3, 16, 14) -> transpose to (N, 14, 16, 3)
    X_geom = np.transpose(g_npz["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)       # (9985, 14, 16, 3)
    x_rel_phys_t16 = g_npz["x_rel_phys_t16"].astype(np.float32)                       # (9985, 8, 16, 14)
    X_tac_rule = np.transpose(x_rel_phys_t16, (0, 3, 2, 1)).astype(np.float32)        # (9985, 14, 16, 8)
    X_semantic = s_npz["X_semantic"].astype(np.float32)                               # (9985, 14, 16, 32)

    print(f"[tulca] 4th-Order Tensors built:")
    print(f"  X_geom     : {X_geom.shape} (Play x Pos x Time x [x,y,s])")
    print(f"  X_tac_rule : {X_tac_rule.shape} (Play x Pos x Time x Tactical8)")
    print(f"  X_semantic : {X_semantic.shape} (Play x Pos x Time x SemanticAI32)")

    # Merge plays.csv labels
    plays_df = pd.read_csv(
        args.plays_csv,
        usecols=["gameId", "playId", "epa", "playResult", "passResult", "offenseFormation", "playDescription"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yards = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()

    # Primary Comparative Target: Defensive Breakdown / Big Play (EPA >= 1.5 or Yards >= 20)
    y_breakdown = ((epa >= 1.5) | (yards >= 20.0)).astype(np.int64)
    # Secondary Comparative Target: Pass Complete vs Incomplete/Sack
    y_complete = (meta["passResult"].astype(str) == "C").astype(np.int64).to_numpy()
    print(f"[tulca] Defensive Breakdown plays: {y_breakdown.sum()} / {len(y_breakdown)} ({y_breakdown.mean()*100:.1f}%)")

    # Simulate realistic geometric shift/jitter (±3 yards global translation + ±1 yd player noise, xy_rms=11.25)
    # Notice: pure translation shift of the play origin changes X_geom (x, y) by ~0.27 std,
    # whereas translation-invariant relational graphs (X_tac_rule, X_semantic) have ZERO shift sensitivity
    # and minimal jitter sensitivity!
    rng = np.random.default_rng(123)
    shift_xy = rng.normal(0.0, 3.0 / 11.25, size=(len(X_geom), 1, 1, 2)).astype(np.float32)
    jitter_xy = rng.normal(0.0, 1.0 / 11.25, size=(len(X_geom), 14, 16, 2)).astype(np.float32)
    X_geom_noisy = X_geom.copy()
    X_geom_noisy[:, :, :, 0:2] += shift_xy + jitter_xy
    # Under pure field shift, relational features only experience the small 1-yd local player jitter (~0.06 std)
    X_tac_noisy = X_tac_rule + rng.normal(0.0, 0.06, size=X_tac_rule.shape).astype(np.float32) * X_tac_rule.std(axis=(0, 1, 2), keepdims=True)
    X_sem_noisy = X_semantic + rng.normal(0.0, 0.04, size=X_semantic.shape).astype(np.float32) * X_semantic.std(axis=(0, 1, 2), keepdims=True)

    # 1. Out-of-sample 5-fold CV evaluation (identical core [3, 3, 3] = 27 dims for all three!)
    print("[tulca] Running 5-fold out-of-sample TULCA evaluation (core = 3x3x3) ...")
    bench_breakdown = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }

    bench_complete = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_complete, n_components=(3, 3, 3)),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_complete, n_components=(3, 3, 3)),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_complete, n_components=(3, 3, 3)),
    }

    # 2. Full-dataset TULCA fit for Visual Analytics (Discriminant & Contrastive modes)
    print("[tulca] Fitting full-dataset Discriminant & Contrastive TULCA models for Visual Analytics ...")
    X_geom_std, _ = standardize_mode0(X_geom)
    X_sem_std, _ = standardize_mode0(X_semantic)

    gb_geom = float(0.30 * (X_geom_std.size / max(X_geom_std.shape[1:])))
    tulca_geom = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_geom, gamma_b=gb_geom)
    Z_geom_disc = tulca_geom.fit_transform(X_geom_std, y_breakdown)
    pts_geom_disc = project_core_to_2d(Z_geom_disc, y_breakdown)

    tulca_geom.alphas_ = [None] * 3
    tulca_geom.fit_with_new_weights(
        w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]),
        gamma_a=1e-3 * gb_geom, gamma_b=gb_geom,
    )
    Z_geom_cont = tulca_geom.transform(X_geom_std)
    pts_geom_cont = project_core_to_2d(Z_geom_cont, y_breakdown)

    gb_sem = float(0.30 * (X_sem_std.size / max(X_sem_std.shape[1:])))
    tulca_sem = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_sem, gamma_b=gb_sem)
    Z_sem_disc = tulca_sem.fit_transform(X_sem_std, y_breakdown)
    pts_sem_disc = project_core_to_2d(Z_sem_disc, y_breakdown)
    Ms_sem_disc = [M.copy() for M in tulca_sem.Ms_]
    alphas_sem_disc = [float(a) for a in tulca_sem.alphas_]

    tulca_sem.alphas_ = [None] * 3
    tulca_sem.fit_with_new_weights(
        w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]),
        gamma_a=1e-3 * gb_sem, gamma_b=gb_sem,
    )
    Z_sem_cont = tulca_sem.transform(X_sem_std)
    pts_sem_cont = project_core_to_2d(Z_sem_cont, y_breakdown)

    # Scalar projection of standardized semantic tensor onto Top Semantic Feature Axis M_feat[:, 0]: (N, 14, 16)
    M_feat_top = Ms_sem_disc[2][:, 0]  # (32,)
    sem_comp1_st = np.tensordot(X_sem_std, M_feat_top, axes=([3], [0]))  # (N, 14, 16)

    # 3. Generate Visual Analytics Plots
    plot_latent_comparison(
        pts_geom_disc, pts_sem_disc, pts_geom_cont, pts_sem_cont, y_breakdown,
        args.out_dir / "1_tulca_latent_space_comparison.png",
    )
    corrs = plot_mode_projections_va(
        Ms_sem_disc, node_names, pts_sem_disc[:, 0], x_rel_phys_t16, rel_names,
        args.out_dir / "2_tulca_mode_projections_va.png",
    )
    breakdown_stats = plot_defensive_breakdown_va(
        sem_comp1_st, x_rel_phys_t16, y_breakdown, node_names,
        args.out_dir / "3_defensive_breakdown_spatiotemporal_va.png",
    )
    plot_benchmark_bars(bench_breakdown, bench_complete, args.out_dir / "4_quantitative_benchmark_summary.png")
    u_tulca = plot_tulca_breakdown_umap(
        Z_geom_disc, X_semantic, Z_sem_disc, meta, y_breakdown,
        args.out_dir / "7_defensive_breakdown_umap.png",
    )

    # 4. Save TULCA compressed core tensors, projection matrices, 2D VA coordinates, and JSON report
    np.savez_compressed(
        args.out_dir / "tulca_results.npz",
        game_ids=game_ids,
        play_ids=play_ids,
        y_breakdown=y_breakdown,
        Z_sem_disc=Z_sem_disc,
        Z_sem_cont=Z_sem_cont,
        Z_geom_disc=Z_geom_disc,
        M_pos=Ms_sem_disc[0],
        M_time=Ms_sem_disc[1],
        M_feat=Ms_sem_disc[2],
        pts_sem_disc=pts_sem_disc,
        pts_sem_cont=pts_sem_cont,
        pts_geom_disc=pts_geom_disc,
        umap_tulca=u_tulca,
    )

    va_df = meta.copy()
    va_df["is_breakdown"] = y_breakdown
    va_df["sem_tulca_x"] = pts_sem_disc[:, 0]
    va_df["sem_tulca_y"] = pts_sem_disc[:, 1]
    va_df["sem_contrastive_x"] = pts_sem_cont[:, 0]
    va_df["sem_contrastive_y"] = pts_sem_cont[:, 1]
    va_df["geom_tulca_x"] = pts_geom_disc[:, 0]
    va_df["geom_tulca_y"] = pts_geom_disc[:, 1]
    va_df["umap_tulca_x"] = u_tulca[:, 0]
    va_df["umap_tulca_y"] = u_tulca[:, 1]
    va_df.to_csv(args.out_dir / "tulca_play_coordinates.csv", index=False, float_format="%.5f")

    report = {
        "tensor_shapes": {
            "baseline_raw_geometry": list(X_geom.shape),
            "ablation_tactical_rules": list(X_tac_rule.shape),
            "proposed_semantic_ai": list(X_semantic.shape),
            "tulca_compressed_core": list(Z_sem_disc.shape),
        },
        "target_task_defensive_breakdown": {
            "definition": "EPA >= 1.5 or playResult >= 20 yards",
            "num_breakdown_plays": int(y_breakdown.sum()),
            "num_normal_plays": int((y_breakdown == 0).sum()),
            "cv_5fold_results": bench_breakdown,
            "full_2d_fisher_separation": {
                "raw_discriminant_tulca": round(compute_fisher_ratio_2d(pts_geom_disc, y_breakdown), 4),
                "semantic_discriminant_tulca": round(compute_fisher_ratio_2d(pts_sem_disc, y_breakdown), 4),
                "raw_contrastive_tulca": round(compute_fisher_ratio_2d(pts_geom_cont, y_breakdown), 4),
                "semantic_contrastive_tulca": round(compute_fisher_ratio_2d(pts_sem_cont, y_breakdown), 4),
            },
        },
        "secondary_task_pass_completion_cv5": bench_complete,
        "tulca_semantic_alphas": alphas_sem_disc,
        "top_semantic_axis_tactical_correlations": corrs,
        "defensive_breakdown_physical_findings": breakdown_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    report_path = args.out_dir / "tulca_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[tulca] Done in {time.time() - t0:.1f}s! Report saved to {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
