"""
UMAP Analysis on Reduced-Player-Count Datasets (`reduced_players_umap.py`):

Applies UMAP (n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine") across all
reduced-entity datasets in the SA-TDGFormer x 4th-Order TULCA research suite:
  1. No-Blitz Controlled Suite (N = 2,492):
       - full_14 (V=14: Baseline)
       - players_only_13 (V=13: No Ball)
       - inside_9 (V=9: QB + 3 Inside Off + 5 Inside Def, No Ball)
       - defense_ball_8 (V=8: 7 Defenders + Ball Only)
       - offense_ball_7 (V=7: 6 Offenders + Ball Only)
       - outside_5 (V=5: QB + 2 Out WR + 2 Out CB, No Ball)
  2. Strict 11-Personnel x 4-2-5 Nickel No-Blitz Suite (N = 1,602):
       - strict_full_14 (V=14, Pre-TULCA SSL & Post-TULCA Core)
       - strict_noball_13 (V=13, Pre-TULCA SSL & Post-TULCA Core)
       - strict_inside_9 (V=9, Post-TULCA Core)
       - strict_outside_5 (V=5, Post-TULCA Core)
  3. Developing Pass Single-Side Suite (N = 3,289):
       - defense_ball (V=8: Pre-TULCA SSL & Post-TULCA Core)
       - offense_ball (V=7: Pre-TULCA SSL & Post-TULCA Core)

For each subset, compares:
  - Raw (x,y,s) trajectories (same V entities) -> UMAP
  - Pre-TULCA SSL Semantic Embeddings (when saved) -> UMAP
  - Proposed Semantic SA-TDGFormer + 4D TULCA Core (Z_sem_disc, 27d) -> UMAP
with quantitative 2D metrics (2D Fisher Ratio, 5-Fold 2D ROC-AUC, 15-NN Breakdown Purity Lift).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from tulca_analysis import compute_fisher_ratio_2d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/reduced_players_umap"


def eval_2d_umap(xy: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, float]:
    fisher = float(compute_fisher_ratio_2d(xy, y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(xy, y):
        sc = StandardScaler().fit(xy[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=500).fit(sc.transform(xy[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(xy[te]))[:, 1]
    roc = float(roc_auc_score(y, oof))

    # 15-NN Breakdown Purity Lift (local neighborhood enrichment of Breakdown plays around Breakdown plays)
    nn = NearestNeighbors(n_neighbors=16).fit(xy)
    idxs = nn.kneighbors(xy, return_distance=False)[:, 1:]  # exclude self
    bd_mask = y == 1
    base_rate = float(bd_mask.mean())
    local_bd_rate = float(y[idxs[bd_mask]].mean())
    lift = local_bd_rate / max(base_rate, 1e-6)
    return {
        "fisher_2d": round(fisher, 4),
        "roc_auc_2d": round(roc, 4),
        "knn15_bd_purity": round(local_bd_rate, 4),
        "knn15_bd_lift": round(lift, 3),
    }


def run_umap(X: np.ndarray, seed: int = 42, metric: str = "cosine") -> np.ndarray:
    Xs = StandardScaler().fit_transform(X.astype(np.float32))
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=25,
        min_dist=0.15,
        metric=metric,
        random_state=seed,
    )
    return reducer.fit_transform(Xs).astype(np.float32)


def extract_raw_subset_features(plays_npz_path: Path, node_indices: List[int]) -> np.ndarray:
    """Build compact (N, 3*2*V) raw (x,y,s) mean/late summary over the exact reduced entity subset."""
    d = np.load(plays_npz_path)
    arr = d["data"].astype(np.float32)[:, :, :, node_indices]  # (N, 3, 64, V)
    early = arr[:, :, :24, :].mean(axis=2).reshape(len(arr), -1)
    mid = arr[:, :, 24:48, :].mean(axis=2).reshape(len(arr), -1)
    late = arr[:, :, 48:, :].mean(axis=2).reshape(len(arr), -1)
    return np.concatenate([early, mid, late], axis=1)


def extract_ssl_play_features(sem_npz_path: Path) -> np.ndarray:
    """Build play-level embedding from 4D X_semantic (N, V, 16, 32) matching developing_pass_pipeline.py style."""
    X = np.load(sem_npz_path)["X_semantic"].astype(np.float32)  # (N, V, 16, 32)
    early = X[:, :, :5, :].mean(axis=(1, 2))
    mid = X[:, :, 5:11, :].mean(axis=(1, 2))
    late = X[:, :, 11:, :].mean(axis=(1, 2))
    return np.concatenate([early, mid, late], axis=1)


def plot_umap_scatter(
    ax: plt.Axes,
    xy: np.ndarray,
    y: np.ndarray,
    title: str,
    stats_dict: Dict[str, float],
    highlight: bool = False,
) -> None:
    m0 = y == 0
    m1 = y == 1
    ax.scatter(xy[m0, 0], xy[m0, 1], s=7, alpha=0.28, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Normal ({m0.sum()})")
    ax.scatter(xy[m1, 0], xy[m1, 1], s=14, alpha=0.78, color="#D62728", edgecolors="none", rasterized=True, label=f"Breakdown ({m1.sum()})")
    ax.set_title(
        f"{title}\nFisher={stats_dict['fisher_2d']:.3f} | ROC={stats_dict['roc_auc_2d']:.3f} | 15NN Lift={stats_dict['knn15_bd_lift']:.2f}x",
        fontsize=9.2,
        fontweight="bold" if highlight else "normal",
        color="#b91c1c" if highlight else "#1f2937",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, linestyle="--", alpha=0.2)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    report: Dict = {"noblitz_N2492": {}, "strict_11p_nickel_N1602": {}, "single_side_developing_N3289": {}}
    saved_coords: Dict[str, np.ndarray] = {}

    # =========================================================================
    # 1. NO-BLITZ REDUCED-ENTITY SUITE (N = 2,492, V = 14, 13, 9, 8, 7, 5)
    # =========================================================================
    nb_npz = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
    nb_specs = [
        ("full_14", "Full 14 (Baseline)", list(range(14))),
        ("players_only_13", "No-Ball 13 (Players Only)", list(range(1, 14))),
        ("inside_9", "Inside 9 (Slot/TE/RB vs LB/S)", [1, 3, 4, 5, 8, 9, 10, 11, 12]),
        ("defense_ball_8", "Defense+Ball 8 (Zero Off)", [0, 7, 8, 9, 10, 11, 12, 13]),
        ("offense_ball_7", "Offense+Ball 7 (Zero Def)", [0, 1, 2, 3, 4, 5, 6]),
        ("outside_5", "Outside 5 (Out WR vs Out CB)", [1, 2, 6, 7, 13]),
    ]

    print("[1/3] Running UMAP on No-Blitz reduced-player suite (N=2,492, 6 subsets)...")
    fig1, axes1 = plt.subplots(2, 6, figsize=(23, 8.2), dpi=180)
    fig1.suptitle(
        "No-Blitz Controlled (N = 2,492): UMAP Across Reduced-Player-Count Datasets (Top: Raw (x,y,s) -> UMAP | Bottom: Proposed SA-TDGFormer + 4D TULCA -> UMAP)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    for col_idx, (exp_id, label, node_idx) in enumerate(nb_specs):
        tres = np.load(BASE_DIR / f"outputs/noblitz_suite/{exp_id}/tulca_results.npz")
        y = tres["y_breakdown"].astype(int)
        Z_disc = tres["Z_sem_disc"].reshape(len(y), -1)  # (N, 27)
        X_raw = extract_raw_subset_features(nb_npz, node_idx)

        xy_raw = run_umap(X_raw, seed=42)
        xy_sem = run_umap(Z_disc, seed=42)

        st_raw = eval_2d_umap(xy_raw, y)
        st_sem = eval_2d_umap(xy_sem, y)

        report["noblitz_N2492"][exp_id] = {
            "label": label,
            "num_nodes": len(node_idx),
            "raw_umap": st_raw,
            "proposed_tulca_umap": st_sem,
        }
        saved_coords[f"nb_{exp_id}_raw"] = xy_raw
        saved_coords[f"nb_{exp_id}_sem"] = xy_sem

        plot_umap_scatter(axes1[0, col_idx], xy_raw, y, f"Raw: {label}", st_raw, highlight=False)
        plot_umap_scatter(axes1[1, col_idx], xy_sem, y, f"Proposed: {label}", st_sem, highlight=True)
        if col_idx == 0:
            axes1[0, 0].set_ylabel("Raw (x,y,s)\n-> UMAP", fontsize=11, fontweight="bold")
            axes1[1, 0].set_ylabel("Proposed AI+TULCA\n-> UMAP", fontsize=11, fontweight="bold", color="#b91c1c")
            axes1[1, 0].legend(loc="lower right", fontsize=8, frameon=True, markerscale=1.8)
        print(f"  [NB {exp_id:15s} V={len(node_idx):2d}] Raw Fisher={st_raw['fisher_2d']:.4f} ROC={st_raw['roc_auc_2d']:.4f} | Proposed Fisher={st_sem['fisher_2d']:.4f} ROC={st_sem['roc_auc_2d']:.4f} (Lift {st_sem['knn15_bd_lift']:.2f}x)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig1.savefig(OUT_DIR / "1_noblitz_reduced_players_umap_grid.png", dpi=180)
    plt.close(fig1)

    # =========================================================================
    # 2. STRICT 11P x 4-2-5 NICKEL REDUCED-ENTITY SUITE (N = 1,602, V = 14, 13, 9, 5)
    # =========================================================================
    s_npz = BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz"
    s_specs = [
        ("strict_full_14", "11p-Nickel Full 14", list(range(14)), True),
        ("strict_noball_13", "11p-Nickel No-Ball 13", list(range(1, 14)), True),
        ("strict_inside_9", "11p-Nickel Inside 9", [1, 3, 4, 5, 8, 9, 10, 11, 12], False),
        ("strict_outside_5", "11p-Nickel Outside 5", [1, 2, 6, 7, 13], False),
    ]

    print("[2/3] Running UMAP on Strict 11p-vs-Nickel reduced-player suite (N=1,602, 4 subsets)...")
    fig2, axes2 = plt.subplots(2, 4, figsize=(18.5, 8.8), dpi=180)
    fig2.suptitle(
        "Strict 11-Personnel x 4-2-5 Nickel No-Blitz (N = 1,602, 0% Personnel Variance): Reduced-Player UMAP Comparison",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for col_idx, (exp_id, label, node_idx, has_sem_4d) in enumerate(s_specs):
        exp_dir = BASE_DIR / f"outputs/strict_11p_nickel/{exp_id}"
        tres = np.load(exp_dir / "tulca_results.npz")
        y = tres["y_breakdown"].astype(int)
        Z_disc = tres["Z_sem_disc"].reshape(len(y), -1)
        X_raw = extract_raw_subset_features(s_npz, node_idx)

        xy_raw = run_umap(X_raw, seed=42)
        xy_sem = run_umap(Z_disc, seed=42)
        st_raw = eval_2d_umap(xy_raw, y)
        st_sem = eval_2d_umap(xy_sem, y)

        entry = {
            "label": label,
            "num_nodes": len(node_idx),
            "raw_umap": st_raw,
            "proposed_tulca_umap": st_sem,
        }
        if has_sem_4d and (exp_dir / "semantic_4d_tensor.npz").exists():
            xy_ssl = run_umap(extract_ssl_play_features(exp_dir / "semantic_4d_tensor.npz"), seed=42)
            st_ssl = eval_2d_umap(xy_ssl, y)
            entry["pre_tulca_ssl_umap"] = st_ssl
            saved_coords[f"s_{exp_id}_ssl"] = xy_ssl

        report["strict_11p_nickel_N1602"][exp_id] = entry
        saved_coords[f"s_{exp_id}_raw"] = xy_raw
        saved_coords[f"s_{exp_id}_sem"] = xy_sem

        plot_umap_scatter(axes2[0, col_idx], xy_raw, y, f"Raw: {label}", st_raw, highlight=False)
        plot_umap_scatter(axes2[1, col_idx], xy_sem, y, f"Proposed: {label}", st_sem, highlight=True)
        if col_idx == 0:
            axes2[0, 0].set_ylabel("Raw (x,y,s)\n-> UMAP", fontsize=11, fontweight="bold")
            axes2[1, 0].set_ylabel("Proposed AI+TULCA\n-> UMAP", fontsize=11, fontweight="bold", color="#b91c1c")
            axes2[1, 0].legend(loc="lower right", fontsize=8, frameon=True, markerscale=1.8)
        print(f"  [11p {exp_id:16s} V={len(node_idx):2d}] Raw Fisher={st_raw['fisher_2d']:.4f} ROC={st_raw['roc_auc_2d']:.4f} | Proposed Fisher={st_sem['fisher_2d']:.4f} ROC={st_sem['roc_auc_2d']:.4f}")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(OUT_DIR / "2_strict_11p_nickel_reduced_umap.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # 3. SINGLE-SIDE DEVELOPING PASS (N=3,289: Pre-TULCA SSL vs Post-TULCA UMAP) + QUANTITATIVE SUMMARY
    # =========================================================================
    dev_npz = BASE_DIR / "data/nfl_plays_T64_developing_pass.npz"
    ss_specs = [
        ("defense_ball", "Defense+Ball Only (V=8, N=3,289)", [0, 7, 8, 9, 10, 11, 12, 13]),
        ("offense_ball", "Offense+Ball Only (V=7, N=3,289)", [0, 1, 2, 3, 4, 5, 6]),
    ]

    print("[3/3] Running UMAP on Single-Side Developing Pass (Pre-TULCA SSL vs Post-TULCA)...")
    fig3, axes3 = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=180)
    fig3.suptitle(
        "Single-Side Reduced Entities (N = 3,289): Unsupervised SSL UMAP vs 4D TULCA UMAP & Reduced-Player Separation Summary",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for row_idx, (sub_name, label, node_idx) in enumerate(ss_specs):
        sdir = BASE_DIR / f"outputs/developing_pass_single_side/{sub_name}"
        tres = np.load(sdir / "tulca_results.npz")
        y = tres["y_breakdown"].astype(int)
        Z_disc = tres["Z_sem_disc"].reshape(len(y), -1)

        xy_raw = run_umap(extract_raw_subset_features(dev_npz, node_idx), seed=42)
        xy_ssl = run_umap(extract_ssl_play_features(sdir / "semantic_4d_tensor.npz"), seed=42)
        xy_tulca = run_umap(Z_disc, seed=42)

        st_raw = eval_2d_umap(xy_raw, y)
        st_ssl = eval_2d_umap(xy_ssl, y)
        st_tulca = eval_2d_umap(xy_tulca, y)

        report["single_side_developing_N3289"][sub_name] = {
            "label": label,
            "num_nodes": len(node_idx),
            "raw_umap": st_raw,
            "pre_tulca_ssl_umap": st_ssl,
            "proposed_tulca_umap": st_tulca,
        }
        saved_coords[f"ss_{sub_name}_raw"] = xy_raw
        saved_coords[f"ss_{sub_name}_ssl"] = xy_ssl
        saved_coords[f"ss_{sub_name}_tulca"] = xy_tulca

        plot_umap_scatter(axes3[row_idx, 0], xy_raw, y, f"Raw: {label}", st_raw, highlight=False)
        plot_umap_scatter(axes3[row_idx, 1], xy_ssl, y, f"Pre-TULCA SSL: {label}", st_ssl, highlight=False)
        plot_umap_scatter(axes3[row_idx, 2], xy_tulca, y, f"Post-TULCA (Proposed): {label}", st_tulca, highlight=True)
        print(f"  [SS {sub_name:12s} V={len(node_idx)}] Raw={st_raw['fisher_2d']:.4f} | SSL-Only={st_ssl['fisher_2d']:.4f} | SSL+TULCA={st_tulca['fisher_2d']:.4f}")

    axes3[0, 2].legend(loc="lower right", fontsize=8.5, frameon=True, markerscale=1.8)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig3.savefig(OUT_DIR / "3_single_side_ssl_vs_tulca_umap.png", dpi=180)
    plt.close(fig3)

    # Save JSON report and NPZ coordinates
    with open(OUT_DIR / "reduced_players_umap_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "umap_coordinates_all.npz", **saved_coords)
    print(f"[DONE] All reduced-player UMAP analyses saved to {OUT_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
