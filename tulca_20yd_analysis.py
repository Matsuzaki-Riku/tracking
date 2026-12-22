"""
4th-Order TULCA 2D Visual Analytics strictly for 20+ Yard Defensive Breakdowns (`playResult >= 20 yd`)
on the clean Developing Pass population (`N = 3,289`).

Target definition:
  - y = 1 : `playResult >= 20` yards (20+ yard big play allowed; 366 plays = 11.1%)
  - y = 0 : `playResult < 20` yards (held under 20 yards; 2,923 plays = 88.9%)

Outputs in `/home/riku/SA_TDGFormer/outputs/developing_pass_20yd/`:
  - `1_tulca_20yd_3way_2d_comparison.png`         : 2x3 2D scatter (Raw vs Tactical vs Semantic AI; Discriminant & Contrastive TULCA)
  - `2_tulca_20yd_projections_and_yardage_2d.png` : 2x2 2D views of Semantic TULCA Core (CP-Rank2, Core-PCA, Core-UMAP, Continuous Yardage)
  - `3_tulca_20yd_mode_factors_va.png`            : M_pos, M_time, and multilinear physical tactical correlations r
  - `4_tulca_20yd_spatiotemporal_and_cv5.png`     : Spatio-temporal breakdown heatmap & 5-Fold CV quantitative summary
  - `tulca_20yd_report.json`                      : Exact 5-Fold CV & 2D Fisher metrics
  - `tulca_20yd_coordinates.csv`                  : Per-play 2D coordinates
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import seaborn as sns
import tensorly as tl
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from tulca_analysis import (
    compute_fisher_ratio_2d,
    evaluate_tulca_cv,
    plot_mode_projections_va,
    project_core_to_2d,
    standardize_mode0,
)


def add_cov_ellipse(ax, pts: np.ndarray, color: str, n_std: float = 1.5, ls: str = "-") -> None:
    if len(pts) < 5:
        return
    cov = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-8))
    mean = pts.mean(axis=0)
    ell = Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=float(width),
        height=float(height),
        angle=float(theta),
        edgecolor=color,
        facecolor="none",
        linewidth=1.6,
        linestyle=ls,
        alpha=0.85,
        zorder=5,
    )
    ax.add_patch(ell)


def project_core_pca_2d(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    pts = PCA(n_components=2, random_state=42).fit_transform(tl.unfold(Z, 0))
    pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)
    if pts[y == 1, 0].mean() < pts[y == 0, 0].mean():
        pts[:, 0] *= -1.0
    if pts[y == 1, 1].mean() < pts[y == 0, 1].mean():
        pts[:, 1] *= -1.0
    return pts


def plot_3way_tulca_2d(
    pts_dict: dict[str, np.ndarray],
    y: np.ndarray,
    out_path: Path,
) -> dict[str, float]:
    fig, axes = plt.subplots(2, 3, figsize=(20, 12.5), dpi=200)
    fig.suptitle(
        f"4th-Order TULCA 2D Latent Space — Strict 20+ Yard Breakdown (playResult >= 20 yd, N={len(y):,})",
        fontsize=15.5,
        fontweight="bold",
        y=0.98,
    )

    layout = [
        (axes[0, 0], "raw_disc", "1A. Raw (x,y,s) + Discriminant TULCA"),
        (axes[0, 1], "tac_disc", "2A. Rule Tactical (8d) + Discriminant TULCA"),
        (axes[0, 2], "sem_disc", "3A. Proposed Semantic AI (32d) + Discriminant TULCA"),
        (axes[1, 0], "raw_cont", "1B. Raw (x,y,s) + Contrastive TULCA"),
        (axes[1, 1], "tac_cont", "2B. Rule Tactical (8d) + Contrastive TULCA"),
        (axes[1, 2], "sem_cont", "3B. Proposed Semantic AI (32d) + Contrastive TULCA"),
    ]

    m0 = y == 0
    m1 = y == 1
    fisher_scores: dict[str, float] = {}

    for ax, key, title in layout:
        pts = pts_dict[key]
        f_ratio = compute_fisher_ratio_2d(pts, y)
        fisher_scores[key] = round(f_ratio, 4)

        lo = np.percentile(pts, 0.4, axis=0)
        hi = np.percentile(pts, 99.6, axis=0)

        ax.scatter(
            pts[m0, 0], pts[m0, 1],
            s=6, alpha=0.26, color="#4C72B0", edgecolors="none", rasterized=True,
            label=f"Held < 20 yd ({int(m0.sum())})",
        )
        ax.scatter(
            pts[m1, 0], pts[m1, 1],
            s=15, alpha=0.74, color="#D62728", edgecolors="none", rasterized=True,
            label=f"20+ yd Breakdown ({int(m1.sum())})",
        )

        c0 = pts[m0].mean(axis=0)
        c1 = pts[m1].mean(axis=0)
        ax.scatter([c0[0]], [c0[1]], s=155, marker="X", color="#1B3B6F", edgecolors="white", linewidths=1.5, zorder=7)
        ax.scatter([c1[0]], [c1[1]], s=175, marker="*", color="#8B0000", edgecolors="white", linewidths=1.5, zorder=7)
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], color="black", linestyle="--", linewidth=1.3, zorder=6)

        ax.set_xlim(lo[0] - 0.35, hi[0] + 0.35)
        ax.set_ylim(lo[1] - 0.35, hi[1] + 0.35)
        ax.set_title(f"{title}\n(2D Fisher Separation = {f_ratio:.4f})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("TULCA CP-Factor 1")
        ax.set_ylabel("TULCA CP-Factor 2")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92, markerscale=1.8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")
    return fisher_scores


def plot_semantic_2d_views(
    pts_cp: np.ndarray,
    pts_pca: np.ndarray,
    pts_umap: np.ndarray,
    y_20yd: np.ndarray,
    yards: np.ndarray,
    epa: np.ndarray,
    out_path: Path,
) -> dict[str, float]:
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"Proposed Semantic AI + TULCA Core (3×3×3) — 2D Projection Views for 20+ Yard Breakdowns (N={len(y_20yd):,})",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )

    m0 = y_20yd == 0
    m_20_29 = (yards >= 20.0) & (yards < 30.0)
    m_30p = yards >= 30.0

    # [0, 0]: Rank-2 CP Decomposition (20-29 yd vs 30+ yd tiering)
    ax = axes[0, 0]
    f_cp = compute_fisher_ratio_2d(pts_cp, y_20yd)
    lo, hi = np.percentile(pts_cp, 0.4, axis=0), np.percentile(pts_cp, 99.6, axis=0)
    ax.scatter(pts_cp[m0, 0], pts_cp[m0, 1], s=6, alpha=0.25, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Held < 20 yd ({int(m0.sum())})")
    ax.scatter(pts_cp[m_20_29, 0], pts_cp[m_20_29, 1], s=14, alpha=0.72, color="#F39C12", edgecolors="none", rasterized=True, label=f"20–29 yd Breakdown ({int(m_20_29.sum())})")
    ax.scatter(pts_cp[m_30p, 0], pts_cp[m_30p, 1], s=18, alpha=0.84, color="#D62728", edgecolors="none", rasterized=True, label=f"30+ yd Explosive ({int(m_30p.sum())})")
    c0, c1 = pts_cp[m0].mean(axis=0), pts_cp[y_20yd == 1].mean(axis=0)
    ax.scatter([c0[0]], [c0[1]], s=150, marker="X", color="#1B3B6F", edgecolors="white", linewidths=1.5, zorder=7)
    ax.scatter([c1[0]], [c1[1]], s=170, marker="*", color="#8B0000", edgecolors="white", linewidths=1.5, zorder=7)
    ax.plot([c0[0], c1[0]], [c0[1], c1[1]], "k--", lw=1.3, zorder=6)
    ax.set_xlim(lo[0] - 0.35, hi[0] + 0.35)
    ax.set_ylim(lo[1] - 0.35, hi[1] + 0.35)
    ax.set_title(f"A. Rank-2 CP Decomposition on TULCA Core\n(2D Fisher Separation = {f_cp:.4f})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("TULCA CP-Factor 1")
    ax.set_ylabel("TULCA CP-Factor 2")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92, markerscale=1.8)

    # [0, 1]: Core PCA Top-2 (also showing where <20yd High-EPA plays sit)
    ax = axes[0, 1]
    f_pca = compute_fisher_ratio_2d(pts_pca, y_20yd)
    lo, hi = np.percentile(pts_pca, 0.4, axis=0), np.percentile(pts_pca, 99.6, axis=0)
    m_low_norm = (yards < 20.0) & (epa < 1.5)
    m_epa_only = (yards < 20.0) & (epa >= 1.5)
    ax.scatter(pts_pca[m_low_norm, 0], pts_pca[m_low_norm, 1], s=6, alpha=0.25, color="#4C72B0", edgecolors="none", rasterized=True, label=f"<20 yd & EPA<1.5 ({int(m_low_norm.sum())})")
    ax.scatter(pts_pca[m_epa_only, 0], pts_pca[m_epa_only, 1], s=10, alpha=0.48, color="#2CA02C", edgecolors="none", rasterized=True, label=f"<20 yd but EPA>=1.5 [Now y=0] ({int(m_epa_only.sum())})")
    ax.scatter(pts_pca[y_20yd == 1, 0], pts_pca[y_20yd == 1, 1], s=15, alpha=0.76, color="#D62728", edgecolors="none", rasterized=True, label=f"20+ yd Breakdown [y=1] ({int((y_20yd == 1).sum())})")
    c0, c1 = pts_pca[m0].mean(axis=0), pts_pca[y_20yd == 1].mean(axis=0)
    ax.scatter([c0[0]], [c0[1]], s=150, marker="X", color="#1B3B6F", edgecolors="white", linewidths=1.5, zorder=7)
    ax.scatter([c1[0]], [c1[1]], s=170, marker="*", color="#8B0000", edgecolors="white", linewidths=1.5, zorder=7)
    ax.plot([c0[0], c1[0]], [c0[1], c1[1]], "k--", lw=1.3, zorder=6)
    ax.set_xlim(lo[0] - 0.35, hi[0] + 0.35)
    ax.set_ylim(lo[1] - 0.35, hi[1] + 0.35)
    ax.set_title(f"B. Core PCA Top-2 on TULCA Core\n(2D Fisher Separation = {f_pca:.4f})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("TULCA Core PC-1")
    ax.set_ylabel("TULCA Core PC-2")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92, markerscale=1.8)

    # [1, 0]: UMAP on TULCA Core (27d)
    ax = axes[1, 0]
    f_umap = compute_fisher_ratio_2d(pts_umap, y_20yd)
    ax.scatter(pts_umap[m0, 0], pts_umap[m0, 1], s=6, alpha=0.26, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Held < 20 yd ({int(m0.sum())})")
    ax.scatter(pts_umap[m_20_29, 0], pts_umap[m_20_29, 1], s=14, alpha=0.74, color="#F39C12", edgecolors="none", rasterized=True, label=f"20–29 yd Breakdown ({int(m_20_29.sum())})")
    ax.scatter(pts_umap[m_30p, 0], pts_umap[m_30p, 1], s=18, alpha=0.85, color="#D62728", edgecolors="none", rasterized=True, label=f"30+ yd Explosive ({int(m_30p.sum())})")
    ax.set_title(f"C. UMAP on Semantic AI + TULCA Core (27d)\n(UMAP 2D Fisher Separation = {f_umap:.4f})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92, markerscale=1.8)

    # [1, 1]: Continuous Gained Yards gradient on Rank-2 CP 2D space
    ax = axes[1, 1]
    lo, hi = np.percentile(pts_cp, 0.4, axis=0), np.percentile(pts_cp, 99.6, axis=0)
    yds_clip = np.clip(yards, 0.0, 35.0)
    order = np.argsort(yds_clip)
    sc = ax.scatter(
        pts_cp[order, 0], pts_cp[order, 1],
        c=yds_clip[order], cmap="coolwarm", vmin=0.0, vmax=35.0,
        s=9, alpha=0.65, edgecolors="none", rasterized=True,
    )
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Gained Yards (playResult, clipped [0, 35+] yd)", fontsize=9.5)
    ax.set_xlim(lo[0] - 0.35, hi[0] + 0.35)
    ax.set_ylim(lo[1] - 0.35, hi[1] + 0.35)
    ax.set_title("D. Continuous Gained Yardage Gradient in TULCA 2D Space", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("TULCA CP-Factor 1")
    ax.set_ylabel("TULCA CP-Factor 2")
    ax.grid(True, linestyle="--", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")
    return {
        "cp_rank2_fisher": round(f_cp, 4),
        "core_pca_fisher": round(f_pca, 4),
        "core_umap_fisher": round(f_umap, 4),
    }


def plot_spatiotemporal_and_cv5(
    sem_comp1_st: np.ndarray,
    x_rel_phys_t16: np.ndarray,
    y_20yd: np.ndarray,
    node_names: list[str],
    bench_20yd: dict[str, dict[str, float]],
    fisher_full: dict[str, float],
    out_path: Path,
) -> dict[str, float]:
    if sem_comp1_st[y_20yd == 1].mean() < sem_comp1_st[y_20yd == 0].mean():
        sem_st = -sem_comp1_st
    else:
        sem_st = sem_comp1_st

    diff_map = sem_st[y_20yd == 1].mean(axis=0) - sem_st[y_20yd == 0].mean(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5), dpi=200)
    fig.suptitle(
        "20+ Yard Defensive Breakdown — Spatio-Temporal Difference & 5-Fold Out-of-Sample Benchmark",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )

    # [0, 0]: Spatio-temporal semantic difference heatmap
    sns.heatmap(
        diff_map, ax=axes[0, 0], cmap="RdBu_r", center=0.0,
        yticklabels=node_names, xticklabels=[f"T{i}" for i in range(1, 17)],
        cbar_kws={"label": "Δ TULCA Semantic Score (20+yd − <20yd)"},
    )
    axes[0, 0].set_title("A. Spatio-Temporal Semantic Difference (Position × Time)", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_xlabel("Post-Snap Time Phase (T1 = Snap → T16 = Pass Arrival)")
    axes[0, 0].set_ylabel("Player / Ball Node")

    # [0, 1]: Receiver cushion (yards) & pass-lane occlusion evolution
    t_x = np.arange(1, 17)
    rec_cush = x_rel_phys_t16[:, 1, :, 2:7].mean(axis=-1) * 15.0  # yards
    axes[0, 1].plot(t_x, rec_cush[y_20yd == 0].mean(axis=0), "o-", color="#2B5C8F", lw=2.2, label="Held < 20 yd (Mean Receiver Cushion)")
    axes[0, 1].plot(t_x, rec_cush[y_20yd == 1].mean(axis=0), "s-", color="#D9534F", lw=2.2, label="20+ yd Breakdown (Mean Receiver Cushion)")
    axes[0, 1].axvspan(10, 16, color="#FDEDEC", alpha=0.45, label="Late Flight / Arrival Window (T10–T16)")
    axes[0, 1].set_title("B. Receiver Nearest-Defender Cushion Evolution (Yards)", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Post-Snap Time Phase")
    axes[0, 1].set_ylabel("Nearest Defender Cushion (yards)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.3)
    axes[0, 1].legend(loc="best", fontsize=8.5)

    # [1, 0]: 5-Fold ROC-AUC (Clean vs Noisy Shift)
    methods = list(bench_20yd.keys())
    colors = ["#7F8C8D", "#2E86AB", "#D9534F"]
    metrics_a = [("roc_auc_mean", "5-Fold Clean\nROC-AUC"), ("noisy_shift_roc_auc_mean", "5-Fold Noisy (±3yd)\nROC-AUC"), ("pr_auc_mean", "5-Fold Clean\nPR-AUC")]
    x = np.arange(len(metrics_a))
    w = 0.25
    for i, (m_name, col) in enumerate(zip(methods, colors)):
        vals = [bench_20yd[m_name][mk] for mk, _ in metrics_a]
        bars = axes[1, 0].bar(x + (i - 1) * w, vals, width=w, label=m_name, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([lbl for _, lbl in metrics_a], fontsize=10, fontweight="bold")
    axes[1, 0].set_ylim(0.15, 0.88)
    axes[1, 0].set_title("C. 5-Fold Out-of-Sample Discrimination & Noise Robustness", fontsize=11.5, fontweight="bold")
    axes[1, 0].grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[1, 0].legend(loc="upper right", fontsize=8.5, frameon=True)

    # [1, 1]: 2D Fisher Separation (5-Fold Out-of-Sample, Full Discriminant, Full Contrastive)
    cats = ["5-Fold Out-of-Sample\n2D Fisher", "Full Discriminant\nTULCA 2D Fisher", "Full Contrastive\nTULCA 2D Fisher"]
    raw_f = [bench_20yd["Raw (x,y,s) + TULCA"]["fisher_2d_mean"], fisher_full["raw_disc"], fisher_full["raw_cont"]]
    tac_f = [bench_20yd["Rule Tactical(8d) + TULCA"]["fisher_2d_mean"], fisher_full["tac_disc"], fisher_full["tac_cont"]]
    sem_f = [bench_20yd["Semantic AI(32d) + TULCA"]["fisher_2d_mean"], fisher_full["sem_disc"], fisher_full["sem_cont"]]
    x2 = np.arange(len(cats))
    for i, (m_name, vals, col) in enumerate(zip(methods, [raw_f, tac_f, sem_f], colors)):
        bars = axes[1, 1].bar(x2 + (i - 1) * w, vals, width=w, label=m_name, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[1, 1].set_xticks(x2)
    axes[1, 1].set_xticklabels(cats, fontsize=10, fontweight="bold")
    axes[1, 1].set_ylim(0.0, max(sem_f) * 1.25)
    axes[1, 1].set_title("D. TULCA 2D Cluster Separation (Fisher Ratio)", fontsize=11.5, fontweight="bold")
    axes[1, 1].grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[1, 1].legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")

    return {
        "late_cushion_held_under_20yd": round(float(rec_cush[y_20yd == 0][:, 10:].mean()), 2),
        "late_cushion_breakdown_20yd": round(float(rec_cush[y_20yd == 1][:, 10:].mean()), 2),
    }


def main() -> None:
    t0 = time.time()
    base_dir = Path("/home/riku/SA_TDGFormer")
    graph_npz = base_dir / "data/nfl_tactical_graph_developing_pass.npz"
    sem_npz = base_dir / "outputs/developing_pass/semantic_4d_tensor.npz"
    plays_csv = Path("/home/riku/data/nfl/plays.csv")
    out_dir = base_dir / "outputs/developing_pass_20yd"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    g_npz = np.load(graph_npz)
    s_npz = np.load(sem_npz)

    game_ids = g_npz["game_ids"]
    play_ids = g_npz["play_ids"]
    node_names = [str(s) for s in g_npz["node_names"]]
    rel_names = [str(s) for s in g_npz["feature_names"]]

    X_geom = np.transpose(g_npz["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    x_rel_phys_t16 = g_npz["x_rel_phys_t16"].astype(np.float32)
    X_tac_rule = np.transpose(x_rel_phys_t16, (0, 3, 2, 1)).astype(np.float32)
    X_semantic = s_npz["X_semantic"].astype(np.float32)

    plays_df = pd.read_csv(
        plays_csv,
        usecols=["gameId", "playId", "epa", "playResult", "passResult", "offenseFormation", "playDescription"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yards = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()

    # STRICT 20+ YARD BREAKDOWN DEFINITION
    y_20yd = (yards >= 20.0).astype(np.int64)
    print(f"[tulca_20yd] Strict 20+ Yard Breakdown plays: {int(y_20yd.sum())} / {len(y_20yd)} ({100.0 * y_20yd.mean():.1f}%)")

    rng = np.random.default_rng(123)
    shift_xy = rng.normal(0.0, 3.0 / 10.50, size=(len(X_geom), 1, 1, 2)).astype(np.float32)
    jitter_xy = rng.normal(0.0, 1.0 / 10.50, size=(len(X_geom), 14, 16, 2)).astype(np.float32)
    X_geom_noisy = X_geom.copy()
    X_geom_noisy[:, :, :, 0:2] += shift_xy + jitter_xy
    X_tac_noisy = X_tac_rule + rng.normal(0.0, 0.06, size=X_tac_rule.shape).astype(np.float32) * X_tac_rule.std(axis=(0, 1, 2), keepdims=True)
    X_sem_noisy = X_semantic + rng.normal(0.0, 0.04, size=X_semantic.shape).astype(np.float32) * X_semantic.std(axis=(0, 1, 2), keepdims=True)

    print("[tulca_20yd] Running 5-Fold Stratified CV (core = 3x3x3) ...")
    bench_20yd = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_20yd, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_20yd, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_20yd, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }

    print("[tulca_20yd] Fitting full-dataset Discriminant & Contrastive TULCA across all 3 tensors ...")
    pts_dict: dict[str, np.ndarray] = {}
    Z_sem_disc = None
    Ms_sem_disc = None
    alphas_sem_disc = None
    X_sem_std_saved = None

    for prefix, X_in in [("raw", X_geom), ("tac", X_tac_rule), ("sem", X_semantic)]:
        X_std, _ = standardize_mode0(X_in)
        gb = float(0.30 * (X_std.size / max(X_std.shape[1:])))
        mdl = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb, gamma_b=gb)
        Z_disc = mdl.fit_transform(X_std, y_20yd)
        pts_dict[f"{prefix}_disc"] = project_core_to_2d(Z_disc, y_20yd)

        if prefix == "sem":
            Z_sem_disc = Z_disc.copy()
            Ms_sem_disc = [M.copy() for M in mdl.Ms_]
            alphas_sem_disc = [round(float(a), 5) for a in mdl.alphas_]
            X_sem_std_saved = X_std

        mdl.alphas_ = [None] * 3
        mdl.fit_with_new_weights(
            w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]),
            gamma_a=1e-3 * gb, gamma_b=gb,
        )
        Z_cont = mdl.transform(X_std)
        pts_dict[f"{prefix}_cont"] = project_core_to_2d(Z_cont, y_20yd)

    fisher_full = plot_3way_tulca_2d(pts_dict, y_20yd, out_dir / "1_tulca_20yd_3way_2d_comparison.png")

    pts_pca = project_core_pca_2d(Z_sem_disc, y_20yd)
    F_sem_core = StandardScaler().fit_transform(tl.unfold(Z_sem_disc, 0))
    pts_umap = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(F_sem_core)
    if pts_umap[y_20yd == 1, 0].mean() < pts_umap[y_20yd == 0, 0].mean():
        pts_umap[:, 0] *= -1.0

    proj_fishers = plot_semantic_2d_views(
        pts_dict["sem_disc"], pts_pca, pts_umap, y_20yd, yards, epa,
        out_dir / "2_tulca_20yd_projections_and_yardage_2d.png",
    )

    corrs_cp = plot_mode_projections_va(
        Ms_sem_disc, node_names, pts_dict["sem_disc"][:, 0], x_rel_phys_t16, rel_names,
        out_dir / "3_tulca_20yd_mode_factors_va.png",
    )

    sem_comp1_st = np.tensordot(X_sem_std_saved, Ms_sem_disc[2][:, 0], axes=([3], [0]))
    st_stats = plot_spatiotemporal_and_cv5(
        sem_comp1_st, x_rel_phys_t16, y_20yd, node_names, bench_20yd, fisher_full,
        out_dir / "4_tulca_20yd_spatiotemporal_and_cv5.png",
    )

    # Also compute Raw & Tactical Axis-1 physical correlations for complete table comparison
    raw_tac_corrs = {}
    for prefix, X_in in [("raw", X_geom), ("tac", X_tac_rule)]:
        X_std, _ = standardize_mode0(X_in)
        gb = float(0.30 * (X_std.size / max(X_std.shape[1:])))
        mdl = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb, gamma_b=gb)
        mdl.fit(X_std, y_20yd)
        Mp, Mt = mdl.Ms_[0], mdl.Ms_[1]
        w_vt = np.abs(Mp[1:, 0:1]) * np.abs(Mt[None, :, 0])
        w_vt /= (w_vt.sum() + 1e-12)
        phys_nvt = np.transpose(x_rel_phys_t16[:, :, :, 1:], (0, 3, 2, 1))
        tw = np.tensordot(phys_nvt, w_vt, axes=([1, 2], [0, 1]))
        raw_tac_corrs[prefix] = {
            fn: round(float(np.corrcoef(pts_dict[f"{prefix}_disc"][:, 0], tw[:, ci])[0, 1]), 4)
            for ci, fn in enumerate(rel_names)
        }

    va_df = meta.copy()
    va_df["is_20yd_breakdown"] = y_20yd
    va_df["sem_cp_x"] = pts_dict["sem_disc"][:, 0]
    va_df["sem_cp_y"] = pts_dict["sem_disc"][:, 1]
    va_df["sem_pca_x"] = pts_pca[:, 0]
    va_df["sem_pca_y"] = pts_pca[:, 1]
    va_df["raw_cp_x"] = pts_dict["raw_disc"][:, 0]
    va_df["raw_cp_y"] = pts_dict["raw_disc"][:, 1]
    va_df["umap_x"] = pts_umap[:, 0]
    va_df["umap_y"] = pts_umap[:, 1]
    va_df.to_csv(out_dir / "tulca_20yd_coordinates.csv", index=False, float_format="%.5f")

    report = {
        "dataset": "developing_pass (N=3,289)",
        "target_definition": "playResult >= 20 yards (strict 20+ yard gain)",
        "num_20yd_breakdowns": int(y_20yd.sum()),
        "num_under_20yd": int((y_20yd == 0).sum()),
        "positive_rate": round(float(y_20yd.mean()), 4),
        "cv_5fold_results": bench_20yd,
        "full_2d_fisher_3way": fisher_full,
        "semantic_2d_projection_fishers": proj_fishers,
        "tulca_semantic_alphas": alphas_sem_disc,
        "axis1_tactical_correlations": {
            "raw_xys": raw_tac_corrs["raw"],
            "rule_tactical_8d": raw_tac_corrs["tac"],
            "proposed_semantic_32d": corrs_cp,
        },
        "physical_findings": st_stats,
        "M_pos_comp1": {nm: round(float(v), 4) for nm, v in zip(node_names, Ms_sem_disc[0][:, 0])},
        "M_pos_comp2": {nm: round(float(v), 4) for nm, v in zip(node_names, Ms_sem_disc[0][:, 1])},
        "M_time_comp1": [round(float(v), 4) for v in Ms_sem_disc[1][:, 0]],
        "M_time_comp2": [round(float(v), 4) for v in Ms_sem_disc[1][:, 1]],
        "M_time_comp3": [round(float(v), 4) for v in Ms_sem_disc[1][:, 2]],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    rep_path = out_dir / "tulca_20yd_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[tulca_20yd] Done in {report['elapsed_sec']}s! Saved {rep_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
