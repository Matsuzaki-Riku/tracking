#!/usr/bin/env python3
"""
Step 3: Generate 4 publication-grade figures strictly for the isolated
`3x1_Trips` (N = 1,143) study inside `3by1/figures/`:
  - fig1_trips_mirror_ablation_and_cv.png
  - fig2_trips3x1_umap_clusters_and_strong_weak.png
  - fig3_trips3x1_route_disguise_and_role_time_attr.png
  - fig4_trips3x1_field_archetypes_trips_left.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/riku/SA_TDGFormer")
OUT_ROOT = BASE_DIR / "3by1"
DATA_DIR = OUT_ROOT / "data"
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"

TRIPS_CANON_NPZ = DATA_DIR / "trips3x1_T64_trips_left_canonical.npz"
META_CSV = DATA_DIR / "trips3x1_plays_metadata.csv"
CV_CSV = RES_DIR / "trips3x1_cv_benchmarks.csv"
CLUST_CSV = RES_DIR / "trips3x1_clusters_c1_c4_summary.csv"
RXD_CSV = RES_DIR / "trips3x1_route_x_shell_and_disguise.csv"
ATTR_CSV = RES_DIR / "trips3x1_trips_role_time_attribution.csv"
EMB_CSV = RES_DIR / "trips3x1_play_embeddings_and_clusters.csv"
ATTR_NPZ = RES_DIR / "trips3x1_play_st_attribution.npz"
REPORT_JSON = RES_DIR / "trips3x1_master_report.json"

ROUTE_SHORT = {
    "RC1_CurlFlat_Hitch": "RC1 Curl/Flat",
    "RC2_FourVerts_PostGo": "RC2 4-Verts/Go",
    "RC3_Mesh_Cross": "RC3 Mesh/Cross",
    "RC4_Flood_Sail_Out": "RC4 Flood/Sail",
    "RC5_Dagger_Dig_In": "RC5 Dagger/Dig",
    "RC6_Slant_Flat_Quick": "RC6 Slant/Flat",
}

DISGUISE_ORDER = ["Static_1H", "Static_2H", "Disguise_2H_to_1H", "Disguise_1H_to_2H"]
DISGUISE_SHORT = ["Static\n1-High", "Static\n2-High", "Disg.\n2H→1H", "Disg.\n1H→2H"]
SHELL_ORDER = ["1High_Press (Cov1/P3)", "1High_Off (Cov3)", "2High_Press (Cov2)", "2High_Off (Cov4/T2)"]
SHELL_SHORT = ["1H Press\n(Cov1)", "1H Off\n(Cov3)", "2H Press\n(Cov2)", "2H Off\n(Cov4)"]

NODE_ROLES_13 = [
    "QB",
    "Solo X",
    "RB / Back",
    "Trips #3 (In)",
    "Trips #2 (Mid)",
    "Trips #1 (Out)",
    "Def1 Solo CB",
    "Def2 Weak LB/S",
    "Def3 Mid-1",
    "Def4 Mid-2",
    "Def5 Trips Apex",
    "Def6 Trips S/Slot",
    "Def7 Trips CB",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
})


def plot_fig1_mirror_and_cv(df_emb: pd.DataFrame, df_cv: pd.DataFrame, report: Dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.09, wspace=0.22, hspace=0.33)
    fig.suptitle(
        "3x1 Trips ONLY (N = 1,143): Mirror Canonicalization Ablation & 5-Task Leak-Free CV",
        fontsize=14, fontweight="bold", y=0.96, color="#0f172a",
    )

    # Panel A: Raw Direct UMAP (Original Orient)
    ax = axes[0, 0]
    m_l = df_emb["trips_side"].values == "Left"
    m_r = ~m_l
    ax.scatter(df_emb.loc[m_l, "raw_orig_umap_x"], df_emb.loc[m_l, "raw_orig_umap_y"],
               s=14, alpha=0.68, color="#2563eb", edgecolors="none", label=f"Trips Left (+y, n={m_l.sum()})")
    ax.scatter(df_emb.loc[m_r, "raw_orig_umap_x"], df_emb.loc[m_r, "raw_orig_umap_y"],
               s=14, alpha=0.68, color="#dc2626", edgecolors="none", label=f"Trips Right (-y, n={m_r.sum()})")
    auc_raw_o = report["mirror_ablation"]["Raw_OrigOrient_UMAP2D_SideAUC"]
    fis_raw_o = report["mirror_ablation"]["Raw_OrigOrient_UMAP2D_SideFisher"]
    ax.set_title(f"(A) Raw Direct UMAP: Original Orientation\nSide Bias AUC = {auc_raw_o:.3f} | Fisher = {fis_raw_o:.2f}")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax.grid(True, alpha=0.25, color="#94a3b8")

    # Panel B: Raw Direct UMAP (Trips-Left Canonical)
    ax = axes[0, 1]
    ax.scatter(df_emb.loc[m_l, "raw_canon_umap_x"], df_emb.loc[m_l, "raw_canon_umap_y"],
               s=14, alpha=0.60, color="#2563eb", edgecolors="none", label="Orig Left (+y)")
    ax.scatter(df_emb.loc[m_r, "raw_canon_umap_x"], df_emb.loc[m_r, "raw_canon_umap_y"],
               s=14, alpha=0.60, color="#dc2626", edgecolors="none", label="Mirrored Right -> +y")
    auc_raw_c = report["mirror_ablation"]["Raw_TripsCanon_UMAP2D_SideAUC"]
    fis_raw_c = report["mirror_ablation"]["Raw_TripsCanon_UMAP2D_SideFisher"]
    ax.set_title(f"(B) Raw Direct UMAP: Trips-Left Canonicalized\nSide Bias AUC = {auc_raw_c:.3f} | Fisher = {fis_raw_c:.2f}")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax.grid(True, alpha=0.25, color="#94a3b8")

    # Panel C: 5-Task Leak-Free 5-Fold CV ROC-AUC (Trips-Canon Clean)
    ax = axes[1, 0]
    tasks = [
        ("T1_Breakdown_vs_Normal", "T1\nBreakdown"),
        ("T2_Productive_vs_Trap_Comp", "T2\nProd vs Trap"),
        ("T3_Coverage_Disguise", "T3\nDisguise"),
        ("T4_TripsStrong_vs_SoloX_Target", "T4\nTrips vs X"),
        ("T5_2High_vs_1High_Shell", "T5\n2H vs 1H"),
    ]
    reps = [
        ("Raw_TripsCanon", "Raw (3ch)", "#94a3b8"),
        ("Rule8ch_TripsCanon", "Rule (8ch)", "#64748b"),
        ("Sem32d_TripsCanon", "Sem 32d (3x1)", "#0284c7"),
        ("OrigD512_TripsCanon", "Orig D=512 (3x1)", "#d97706"),
    ]
    x = np.arange(len(tasks))
    w = 0.19
    df_clean = df_cv[df_cv["condition"] == "Clean"]
    for i, (rkey, rlbl, col) in enumerate(reps):
        vals = []
        for tkey, _ in tasks:
            sub = df_clean[(df_clean["representation"] == rkey) & (df_clean["task"] == tkey)]
            vals.append(float(sub["roc_auc"].values[0]) if len(sub) else np.nan)
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=rlbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6.5, rotation=90, color="#1e293b")
    ax.axhline(0.5, linestyle="--", color="#ef4444", linewidth=1.0, alpha=0.6)
    ax.set_ylim(0.45, 1.16)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tasks])
    ax.set_ylabel("5-Fold CV ROC-AUC")
    ax.set_title("(C) 5-Task Leak-Free CV (Trips-Left Canonical, Clean)")
    ax.legend(loc="upper center", ncol=4, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25, color="#94a3b8")

    # Panel D: Robustness on Breakdown (Clean vs +3yd Shift vs Shift+Jitter)
    ax = axes[1, 1]
    conds = [("Clean", "Clean"), ("Shift3yd", "+3 yd Shift"), ("ShiftJitter", "Shift + 0.5yd\nJitter")]
    xc = np.arange(len(conds))
    w2 = 0.19
    df_bd = df_cv[df_cv["task"] == "T1_Breakdown_vs_Normal"]
    for i, (rkey, rlbl, col) in enumerate(reps):
        vals = []
        for ckey, _ in conds:
            sub = df_bd[(df_bd["condition"] == ckey) & (df_bd["representation"] == rkey)]
            vals.append(float(sub["roc_auc"].values[0]) if len(sub) else np.nan)
        bars = ax.bar(xc + (i - 1.5) * w2, vals, width=w2, color=col, edgecolor="white", linewidth=0.5, label=rlbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.0, color="#1e293b", fontweight="bold")
    ax.axhline(0.5, linestyle="--", color="#ef4444", linewidth=1.0, alpha=0.6)
    ax.set_ylim(0.45, 1.03)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[1] for c in conds])
    ax.set_ylabel("5-Fold CV ROC-AUC (Breakdown)")
    ax.set_title("(D) Coordinate Perturbation Robustness (Breakdown Task)")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25, color="#94a3b8")

    out = FIG_DIR / "fig1_trips_mirror_ablation_and_cv.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig2_clusters_and_strong_weak(
    df_emb: pd.DataFrame, df_clust: pd.DataFrame, df_meta: pd.DataFrame, report: Dict
) -> None:
    fig = plt.figure(figsize=(16.0, 5.7), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.05, 1.15], left=0.045, right=0.97, top=0.80, bottom=0.14, wspace=0.38)
    fig.suptitle(
        "3x1 Trips Post-TULCA Latent Clusters (C1–C4) & Strongside (Trips) vs Backside (Solo-X) Asymmetry",
        fontsize=13.5, fontweight="bold", y=0.95, color="#0f172a",
    )

    # Panel A: Post-TULCA Euclidean UMAP (Sem 32d Trips-Canon — best 3x1-only model) colored by C1..C4
    ax = fig.add_subplot(gs[0, 0])
    c_cols = {"C1": "#0ea5e9", "C2": "#10b981", "C3": "#f59e0b", "C4": "#ef4444"}
    dc = df_clust[df_clust["model"] == "Sem32d_TripsCanon"].sort_values("cluster")
    for ck in ["C1", "C2", "C3", "C4"]:
        m = df_emb["sem_tulca_cluster"].values == ck
        row = dc[dc["cluster"] == ck].iloc[0]
        ax.scatter(
            df_emb.loc[m, "sem_tulca_umap_x"], df_emb.loc[m, "sem_tulca_umap_y"],
            s=18, alpha=0.72, color=c_cols[ck], edgecolors="white", linewidths=0.25,
            label=f"{ck} (n={int(row['n_plays'])}, BD={row['bd_rate_pct']:.1f}%)",
        )
        cx = float(df_emb.loc[m, "sem_tulca_umap_x"].median())
        cy = float(df_emb.loc[m, "sem_tulca_umap_y"].median())
        ax.text(cx, cy, f"{ck}\nBD {row['bd_rate_pct']:.0f}%", fontsize=7.6, fontweight="bold",
                ha="center", va="center", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c_cols[ck], lw=1.2, alpha=0.9))
    um = report["post_tulca_umap_metrics"]["Sem32d_TripsCanon"]
    ax.set_title(f"(A) Post-TULCA Euclidean UMAP (Sem 32d, 3x1-Only)\nBD Fisher={um['bd_fisher']:.3f} | Side AUC={um['side_auc']:.3f}")
    ax.set_xlabel("Post-TULCA UMAP-1")
    ax.set_ylabel("Post-TULCA UMAP-2")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2, fontsize=7.0,
              frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, alpha=0.25, color="#94a3b8")

    # Panel B: Outcome stack + Mean EPA across C1..C4
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(4)
    prod = dc["prod_comp_pct"].values
    trap = dc["trap_comp_pct"].values
    inc = dc["incomp_int_pct"].values
    bd = dc["bd_rate_pct"].values
    epas = dc["mean_epa"].values

    ax.bar(x, prod, color="#0ea5e9", width=0.58, label="Prod Comp (EPA>0)")
    ax.bar(x, trap, bottom=prod, color="#f59e0b", width=0.58, label="Trap Comp (EPA<=0)")
    ax.bar(x, inc, bottom=prod + trap, color="#cbd5e1", width=0.58, label="Incomp / INT")
    for xi, bdv, trv in zip(x, bd, trap):
        ax.text(xi, 102, f"BD\n{bdv:.1f}%", ha="center", va="bottom", fontsize=7.2,
                color="#b91c1c" if bdv > 30 else "#334155", fontweight="bold")
        if trv >= 10:
            ax.text(xi, prod[xi] + trv / 2, f"{trv:.0f}%", ha="center", va="center",
                    fontsize=7.3, color="#0f172a", fontweight="bold")
    ax.set_ylim(0, 130)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={int(n)})" for c, n in zip(dc["cluster"], dc["n_plays"])])
    ax.set_ylabel("Play Share (%)")
    ax.set_title("(B) C1–C4 Outcome Mix & Trap-Completion Rate")
    ax2 = ax.twinx()
    ax2.plot(x, epas, color="#dc2626", marker="o", linewidth=2.0, markersize=6, label="Mean EPA")
    ax2.axhline(0.0, color="#dc2626", linestyle=":", linewidth=0.9, alpha=0.5)
    ax2.set_ylabel("Mean EPA", color="#dc2626", labelpad=4)
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.set_ylim(-0.6, 1.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.995), fontsize=6.7,
              frameon=True, facecolor="white", framealpha=0.95, ncol=2)

    # Panel C: Trips-Strongside vs Backside Solo-X vs Backfield by Defense Shell
    ax = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(SHELL_ORDER))
    w = 0.25
    sides = [
        ("Trips_Strong", "Trips Strong (3-WR)", "#2563eb"),
        ("Backside_SoloX", "Backside Solo-X (1-WR)", "#e11d48"),
        ("Backfield", "Backfield / RB", "#10b981"),
    ]
    for i, (sk, slbl, col) in enumerate(sides):
        ep_vals = []
        n_vals = []
        for sh in SHELL_ORDER:
            sub = df_meta[(df_meta["def_shell"] == sh) & (df_meta["target_side"] == sk)]
            ep_vals.append(float(sub["epa"].mean()) if len(sub) else 0.0)
            n_vals.append(len(sub))
        bars = ax.bar(xs + (i - 1) * w, ep_vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=slbl)
        for b, ev, nv in zip(bars, ep_vals, n_vals):
            va = "bottom" if ev >= 0 else "top"
            dy = 0.02 if ev >= 0 else -0.02
            ax.text(b.get_x() + b.get_width() / 2, ev + dy, f"{ev:+.2f}\n({nv})",
                    ha="center", va=va, fontsize=6.0, color="#1e293b")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(SHELL_SHORT)
    ax.set_ylabel("Mean EPA by Target Side")
    ax.set_ylim(-0.55, 0.95)
    ax.set_title("(C) Target Side EPA × Defense Shell\n(Trips Strongside vs Solo-X vs RB)")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, color="#94a3b8")

    out = FIG_DIR / "fig2_trips3x1_umap_clusters_and_strong_weak.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig3_route_disguise_and_role_time_attr(
    df_rxd: pd.DataFrame, df_attr: pd.DataFrame, report: Dict
) -> None:
    fig = plt.figure(figsize=(16.5, 7.1), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.45], left=0.095, right=0.955, top=0.80, bottom=0.14, wspace=0.33)
    err_sem = report["attribution_13x16_summary"]["Sem32d_TripsCanon"]["max_conservation_err"]
    auc_sem = report["attribution_13x16_summary"]["Sem32d_TripsCanon"]["roc_auc"]
    med_phase = report["median_throw_phase"]

    fig.suptitle(
        "3x1 Trips ONLY: Route × Coverage Disguise & Exact Trips-Role × Time Attribution",
        fontsize=13.8, fontweight="bold", y=0.955, color="#0f172a",
    )

    # Left: 6 Route Concepts x 4 Disguise EPA Heatmap (with BD% & n annotated)
    ax = fig.add_subplot(gs[0, 0])
    rc_ids = list(ROUTE_SHORT.keys())
    mat_epa = np.full((len(rc_ids), len(DISGUISE_ORDER)), np.nan)
    mat_bd = np.full_like(mat_epa, np.nan)
    mat_n = np.zeros_like(mat_epa, dtype=int)
    sub_rd = df_rxd[df_rxd["group_type"] == "Route_x_Disguise"]
    for i, rc in enumerate(rc_ids):
        for j, dk in enumerate(DISGUISE_ORDER):
            r = sub_rd[(sub_rd["route_family_id"] == rc) & (sub_rd["defense_key"] == dk)]
            if len(r):
                mat_epa[i, j] = float(r["mean_epa"].values[0])
                mat_bd[i, j] = float(r["bd_rate_pct"].values[0])
                mat_n[i, j] = int(r["n_plays"].values[0])

    vmax_e = max(0.8, np.nanmax(np.abs(mat_epa)))
    im = ax.imshow(mat_epa, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax_e, vcenter=0.0, vmax=vmax_e), aspect="auto")
    for i in range(len(rc_ids)):
        for j in range(len(DISGUISE_ORDER)):
            if mat_n[i, j] > 0:
                val = mat_epa[i, j]
                txt_col = "white" if abs(val) > 0.55 * vmax_e else "#0f172a"
                ax.text(j, i, f"{val:+.2f}\nBD {mat_bd[i, j]:.0f}%\n(n={mat_n[i, j]})",
                        ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold")
            else:
                ax.text(j, i, "-", ha="center", va="center", fontsize=8, color="#64748b")
    ax.set_xticks(np.arange(len(DISGUISE_ORDER)))
    ax.set_xticklabels(DISGUISE_SHORT)
    ax.set_yticks(np.arange(len(rc_ids)))
    ax.set_yticklabels([ROUTE_SHORT[r] for r in rc_ids])
    ax.set_title("(A) 6 Routes × 4 Coverage Disguise\nColor = Mean EPA | Text = BD% & n", pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean EPA", fontsize=8.8)

    # Right: Exact Multilinear 13 Trips-Canonical Players x 16 Time Phases Heatmap
    ax = fig.add_subplot(gs[0, 1])
    sub_a = df_attr[(df_attr["model"] == "Sem32d_TripsCanon") & (df_attr["subset"] == "OVERALL_3x1")]
    mat_ds = np.zeros((13, 16), dtype=np.float64)
    for _, row in sub_a.iterrows():
        vi = int(row["causal_node_idx"]) - 1
        ti = int(row["phase_idx"])
        mat_ds[vi, ti] = float(row["delta_s_bd_minus_normal"])

    vmax_s = max(0.05, float(np.max(np.abs(mat_ds))))
    im2 = ax.imshow(mat_ds, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax_s, vcenter=0.0, vmax=vmax_s), aspect="auto")

    # Separate Offense (0..5) vs Defense (6..12)
    ax.axhline(5.5, color="#0f172a", linewidth=1.8, linestyle="-")
    # Highlight Trips cluster (rows 3..5) and Trips defenders (rows 10..12) lightly on axis labels
    ax.axvline(med_phase - 0.5, color="#eab308", linewidth=2.0, linestyle="--")
    # Place Throw label cleanly BELOW bottom edge / inside upper axis margin so zero overlap!
    ax.text(med_phase - 0.5, -0.78, f"Median Throw (~T{med_phase:.1f})",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#a16207",
            clip_on=False)

    # Highlight top 5 peak cells with star/border
    flat_order = np.argsort(np.abs(mat_ds).ravel())[::-1][:5]
    for fo in flat_order:
        rv, ct = divmod(int(fo), 16)
        rect = patches.Rectangle((ct - 0.48, rv - 0.48), 0.96, 0.96, fill=False, edgecolor="#0f172a", linewidth=1.6)
        ax.add_patch(rect)
        tcol = "white" if abs(mat_ds[rv, ct]) > 0.52 * vmax_s else "#0f172a"
        ax.text(ct, rv, f"{mat_ds[rv, ct]:+.2f}", ha="center", va="center", fontsize=6.4, color=tcol, fontweight="bold")

    ax.set_yticks(np.arange(13))
    ax.set_yticklabels(NODE_ROLES_13)
    ax.set_xticks(np.arange(16))
    ax.set_xticklabels([f"T{i+1}" for i in range(16)], fontsize=8.0)
    ax.set_xlabel("Time Phase (T1 = Snap .. T16 = Ball Arrival; each = 4 frames / 0.4 s)")
    ax.set_title(
        f"(B) Exact 13×16 Spatio-Temporal Attribution (Sem 32d, 3x1-Only)\n"
        f"ΔS = BD − Normal | CV AUC={auc_sem:.3f} | Max Err={err_sem:.1e}",
        pad=22,
    )
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.032, pad=0.025)
    cbar2.set_label("ΔS_i(v, τ)  (+ pushes → Breakdown)", fontsize=8.8)

    out = FIG_DIR / "fig3_trips3x1_route_disguise_and_role_time_attr.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_fig4_field_archetypes(df_meta: pd.DataFrame, df_emb: pd.DataFrame) -> None:
    z = np.load(TRIPS_CANON_NPZ)
    xy_rms = float(z["xy_rms"])
    xy_canon = z["data"][:, 0:2, :, :] * xy_rms  # (1143, 2, 64, 14)

    az = np.load(ATTR_NPZ, allow_pickle=True)
    S_sem = az["S_sem_13x16"]  # (1143, 13, 16)

    # Select 6 illustrative REAL 3x1_Trips plays (all aligned Trips-on-Left +y!):
    # Top row: 3 High-Conviction Breakdowns (Trips-Strong, Solo-X, Disguise-Beater)
    # Bottom row: 3 Stops / Trap-Completions (Trap Comp Trips, Disguise Stop, Low-BD Incomp)
    bd_score = df_emb["oof_bd_score_sem"].values
    picks = []

    def pick_best(cond_mask: np.ndarray, maximize: bool, label: str, used: set):
        cand = np.where(cond_mask)[0]
        cand = [int(i) for i in cand if int(i) not in used]
        if not cand:
            cand = [int(i) for i in range(len(df_meta)) if int(i) not in used]
        cand_sorted = sorted(cand, key=lambda i: bd_score[i], reverse=maximize)
        idx = cand_sorted[0]
        used.add(idx)
        picks.append((idx, label))

    used = set()
    pick_best((df_meta["is_breakdown"] == 1) & (df_meta["target_side"] == "Trips_Strong") & (df_meta["epa"] > 1.5), True, "BD #1: Trips-Strong Explosive", used)
    pick_best((df_meta["is_breakdown"] == 1) & (df_meta["target_side"] == "Backside_SoloX") & (df_meta["epa"] > 1.0), True, "BD #2: Backside Solo-X Win", used)
    pick_best((df_meta["is_breakdown"] == 1) & (df_meta["is_disguised"] == 1) & (df_meta["epa"] > 1.0), True, "BD #3: Beat Coverage Disguise", used)
    pick_best((df_meta["is_trap_comp"] == 1) & (df_meta["target_side"] == "Trips_Strong"), False, "Trap #1: Trips Checkdown Stop", used)
    pick_best((df_meta["is_breakdown"] == 0) & (df_meta["is_disguised"] == 1) & (df_meta["pass_result"] == "I"), False, "Stop #2: Disguise Forced Incomp", used)
    pick_best((df_meta["is_breakdown"] == 0) & (df_meta["target_side"] == "Backside_SoloX") & (df_meta["pass_result"] == "I"), False, "Stop #3: Solo-X Clamped Stop", used)

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.6), dpi=200)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.89, bottom=0.105, wspace=0.14, hspace=0.28)
    fig.suptitle(
        "3x1 Trips Canonical Field Archetypes (ALL Plays Aligned Trips-on-Left +y) with Decisive (Player, Phase) Highlights",
        fontsize=13.5, fontweight="bold", y=0.955, color="#0f172a",
    )

    for ax, (idx, tag_lbl) in zip(axes.ravel(), picks):
        row = df_meta.iloc[idx]
        xy_p = xy_canon[idx]  # (2, 64, 14)
        s_p = S_sem[idx]      # (13, 16)
        t_thr = int(np.clip(round(float(row["t_throw_idx"])), 0, 63))
        targ_node = int(row["canon_targ_node"])

        # Top 2 decisive (causal player, phase) for this play
        flat_top = np.argsort(np.abs(s_p.ravel()))[::-1][:2]
        top_pairs = [(int(f // 16) + 1, int(f % 16), float(s_p.ravel()[f])) for f in flat_top]

        # Draw turf & yard lines
        ax.set_facecolor("#e8f5e9")
        for xline in range(-10, 45, 5):
            ls = "-" if xline == 0 else ":"
            lw = 1.6 if xline == 0 else 0.7
            col = "#0f172a" if xline == 0 else "#64748b"
            ax.plot([xline, xline], [-27, 27], linestyle=ls, linewidth=lw, color=col, alpha=0.75 if xline == 0 else 0.45, zorder=1)
        ax.axhline(0, color="#94a3b8", linewidth=0.5, linestyle="-.", alpha=0.35, zorder=1)
        # Shade Trips Side (+y) subtly
        ax.axhspan(0, 27, color="#dbeafe", alpha=0.22, zorder=0)
        ax.text(-8.8, 23.0, "TRIPS (+y)", fontsize=6.4, color="#1d4ed8", fontweight="bold", alpha=0.8)
        ax.text(-8.8, -24.5, "SOLO X (-y)", fontsize=6.4, color="#be123c", fontweight="bold", alpha=0.8)

        # Ball trajectory (throw -> arrival)
        ax.plot(xy_p[0, :, 0], xy_p[1, :, 0], linestyle="--", linewidth=1.2, color="#d97706", alpha=0.85, zorder=2)

        # Offense (1..6) and Defense (7..13)
        for v in range(1, 14):
            is_off = v <= 6
            base_col = "#1d4ed8" if is_off else "#0f766e"
            if v == targ_node:
                base_col = "#dc2626"
            ax.plot(xy_p[0, :, v], xy_p[1, :, v], color=base_col, linewidth=1.5 if v == targ_node else 1.0,
                    alpha=0.82 if v == targ_node else 0.50, zorder=3)
            ax.scatter(xy_p[0, 0, v], xy_p[1, 0, v], s=28 if v == 1 else 24,
                       color=base_col, marker="o" if is_off else "s", edgecolors="white", linewidths=0.4, zorder=4)
            ax.scatter(xy_p[0, t_thr, v], xy_p[1, t_thr, v], s=14,
                       color=base_col, marker="^", alpha=0.85, zorder=4)

        # Highlight top 2 decisive (player, 4-frame phase) segments
        for rank_i, (node_v, ph_t, s_val) in enumerate(top_pairs):
            fs, fe = ph_t * 4, min(63, ph_t * 4 + 3)
            hcol = "#f59e0b" if s_val > 0 else "#7c3aed"
            ax.plot(xy_p[0, fs:fe + 1, node_v], xy_p[1, fs:fe + 1, node_v],
                    color=hcol, linewidth=4.2, solid_capstyle="round", alpha=0.95, zorder=6)
            mx, my = float(xy_p[0, (fs + fe) // 2, node_v]), float(xy_p[1, (fs + fe) // 2, node_v])
            short_r = NODE_ROLES_13[node_v - 1].replace("Trips ", "T").replace("Def", "D")
            ax.text(mx + (0.8 if rank_i == 0 else -0.5), my + (3.2 if rank_i == 0 else -3.8),
                    f"{short_r} T{ph_t+1} ({s_val:+.2f})",
                    fontsize=6.0, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#fef3c7" if s_val > 0 else "#ede9fe",
                              ec=hcol, lw=0.8, alpha=0.92),
                    zorder=7)

        # Dynamic x limits based on play depth
        xmax = max(24.0, float(np.max(xy_p[0, :, 1:])) + 4.0)
        xmax = min(xmax, 46.0)
        ax.set_xlim(-10, xmax)
        ax.set_ylim(-27, 27)
        ax.set_xlabel("Depth from LOS (yards)" if ax in axes[1] else "")
        ax.set_ylabel("Width (+y = Trips Left)" if ax in axes[:, 0] else "")

        rc_lbl = ROUTE_SHORT.get(str(row["route_family_id"]), str(row["route_family_id"]))
        res_str = f"{row['pass_result']} {int(row['yards']):+d}yd | EPA {row['epa']:+.2f}"
        ax.set_title(
            f"{tag_lbl}\n{rc_lbl} vs {row['disguise_key']} | {res_str}",
            fontsize=9.3, fontweight="bold", color="#b91c1c" if row["is_breakdown"] == 1 else "#0f766e",
        )

    # Shared compact legend at bottom
    handles = [
        plt.Line2D([0], [0], color="#1d4ed8", marker="o", lw=1.4, label="Offense (o=Snap, ^=Throw)"),
        plt.Line2D([0], [0], color="#dc2626", marker="o", lw=1.8, label="Target Receiver"),
        plt.Line2D([0], [0], color="#0f766e", marker="s", lw=1.4, label="Defense (s=Snap)"),
        plt.Line2D([0], [0], color="#d97706", linestyle="--", lw=1.4, label="Ball Flight"),
        plt.Line2D([0], [0], color="#f59e0b", lw=3.8, label="Top Segment → BD (+)"),
        plt.Line2D([0], [0], color="#7c3aed", lw=3.8, label="Top Segment → Stop (−)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.2,
               frameon=True, facecolor="white", bbox_to_anchor=(0.51, 0.015))

    out = FIG_DIR / "fig4_trips3x1_field_archetypes_trips_left.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out.name}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_meta = pd.read_csv(META_CSV)
    df_cv = pd.read_csv(CV_CSV)
    df_clust = pd.read_csv(CLUST_CSV)
    df_rxd = pd.read_csv(RXD_CSV)
    df_attr = pd.read_csv(ATTR_CSV)
    df_emb = pd.read_csv(EMB_CSV)
    with open(REPORT_JSON) as f:
        report = json.load(f)

    plot_fig1_mirror_and_cv(df_emb, df_cv, report)
    plot_fig2_clusters_and_strong_weak(df_emb, df_clust, df_meta, report)
    plot_fig3_route_disguise_and_role_time_attr(df_rxd, df_attr, report)
    plot_fig4_field_archetypes(df_meta, df_emb)
    print("All 4 figures saved successfully!")


if __name__ == "__main__":
    main()
