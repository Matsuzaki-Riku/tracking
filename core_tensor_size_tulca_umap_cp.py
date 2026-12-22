"""
TULCA Core Tensor Size Sweep -> Post-TULCA CP Decomposition & UMAP Study
(`core_tensor_size_tulca_umap_cp.py`).

Systematically varies the 4th-order TULCA core tensor dimensions `(c_pos, c_time, c_feat)` across:
  - Isotropic core sizes: (2,2,2)=8d, (3,3,3)=27d [default], (4,4,4)=64d, (5,5,5)=125d, (6,6,6)=216d, (8,8,8)=512d
  - Asymmetric mode ablations: (2,6,6)=72d [Pos-compressed], (6,2,6)=72d [Time-compressed], (6,6,2)=72d [Feat-compressed]

Across FOUR datasets (Full + Reduced-Player-Count):
  1. No-Blitz Full-14 (N = 2,492, V = 14)
  2. Strict 11p-vs-Nickel No-Ball-13 (N = 1,602, V = 13, Ball Removed)
  3. Developing Pass Defense+Ball-8 (N = 3,289, V = 8, Offense Removed)
  4. Developing Pass Offense+Ball-7 (N = 3,289, V = 7, Defense Removed)

For every core tensor size, outputs & evaluates:
  A. Post-TULCA Rank-2 CP Decomposition (`tl.decomposition.parafac(Z, rank=2)`):
       - 2D Play Coordinates (`factors[0]`), 2D Fisher Ratio, 2D 5-Fold ROC-AUC, 15-NN Breakdown Lift,
         and CP Rank-2 Reconstruction Fit R^2 (`1 - ||Z - Z_hat||_F^2 / ||Z||_F^2`).
       - Out-of-Sample 5-Fold CV CP 2D Fisher Ratio (projecting test fold onto train CP mode factors!).
  B. Post-TULCA UMAP (`umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric='cosine')` on unfolded `Z`):
       - 2D UMAP Coordinates, 2D Fisher Ratio, 2D 5-Fold ROC-AUC, 15-NN Breakdown Lift.
       - Out-of-Sample 5-Fold CV UMAP 2D Fisher Ratio (`reducer.transform(Z_test)`!).
  C. 5-Fold Out-of-Sample Core Classification ROC-AUC & PR-AUC (`LogisticRegression` on `Z_test`).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorly as tl
import umap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from tulca_analysis import compute_fisher_ratio_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/core_tensor_size_study"


def load_labels_for_sem_npz(sem_npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(sem_npz_path)
    X_sem = d["X_semantic"].astype(np.float32)
    gids = d["game_ids"].astype(np.int64)
    pids = d["play_ids"].astype(np.int64)

    plays_df = pd.read_csv(DATA_DIR / "plays.csv", usecols=["gameId", "playId", "epa", "playResult"])
    meta = pd.DataFrame({"gameId": gids, "playId": pids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yds = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
    y = ((epa >= 1.5) | (yds >= 20.0)).astype(np.int64)
    return X_sem, y


def fit_tulca_core(X_tr: np.ndarray, y_tr: np.ndarray, core_shape: Tuple[int, int, int]) -> TULCA:
    gb = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
    ga = 1e-3 * gb
    model = TULCA(
        n_components=np.array(core_shape),
        w_tg=np.array([0.0, 0.0]),
        w_bg=np.array([1.0, 1.0]),
        w_bw=np.array([1.0, 1.0]),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    model.fit(X_tr, y_tr)
    return model


def cp_rank2_project(Z: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, list]:
    """Rank-2 CP decomposition of 4th-order core tensor Z (N, c1, c2, c3)."""
    weights, factors = tl.decomposition.parafac(Z, rank=2, init="svd", random_state=42, n_iter_max=120)
    Z_hat = tl.cp_to_tensor((weights, factors))
    rel_err_sq = float(np.sum((Z - Z_hat) ** 2) / (np.sum(Z ** 2) + 1e-12))
    cp_fit_r2 = max(0.0, 1.0 - rel_err_sq)

    pts = factors[0].copy()
    pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)
    if pts[y == 1, 0].mean() < pts[y == 0, 0].mean():
        pts[:, 0] *= -1.0
    if pts[y == 1, 1].mean() < pts[y == 0, 1].mean():
        pts[:, 1] *= -1.0
    return pts.astype(np.float32), round(cp_fit_r2, 4), [weights, factors]


def project_test_onto_cp_factors(Z_te: np.ndarray, cp_pack: list, y_tr_orient: Tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """Least-squares projection of unseen test core Z_te (N_te, c1, c2, c3) onto train Rank-2 CP factors[1..3]."""
    weights, factors = cp_pack
    # Khatri-Rao product of mode-1, mode-2, mode-3 factor matrices -> B of shape (c1*c2*c3, 2)
    B = tl.tenalg.khatri_rao([factors[1], factors[2], factors[3]]) * weights[None, :]
    Z_te_mat = tl.unfold(Z_te, 0)  # (N_te, c1*c2*c3)
    pts_te, _, _, _ = np.linalg.lstsq(B, Z_te_mat.T, rcond=None)  # (2, N_te)
    pts_te = pts_te.T
    pts_te = (pts_te - pts_te.mean(axis=0)) / (pts_te.std(axis=0) + 1e-8)
    return pts_te.astype(np.float32)


def umap_project(Z: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    F = StandardScaler().fit_transform(tl.unfold(Z, 0).astype(np.float32))
    xy = umap.UMAP(
        n_components=2,
        n_neighbors=25,
        min_dist=0.15,
        metric="cosine",
        random_state=seed,
    ).fit_transform(F).astype(np.float32)
    xy = (xy - xy.mean(axis=0)) / (xy.std(axis=0) + 1e-8)
    if xy[y == 1, 0].mean() < xy[y == 0, 0].mean():
        xy[:, 0] *= -1.0
    if xy[y == 1, 1].mean() < xy[y == 0, 1].mean():
        xy[:, 1] *= -1.0
    return xy


def eval_2d_coords(pts: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, float]:
    fisher = float(compute_fisher_ratio_2d(pts, y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(pts, y):
        sc = StandardScaler().fit(pts[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=500).fit(sc.transform(pts[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(pts[te]))[:, 1]
    roc2d = float(roc_auc_score(y, oof))

    nn = NearestNeighbors(n_neighbors=16).fit(pts)
    idxs = nn.kneighbors(pts, return_distance=False)[:, 1:]
    bd_mask = y == 1
    lift = float(y[idxs[bd_mask]].mean() / max(float(bd_mask.mean()), 1e-6))
    return {
        "fisher_2d": round(fisher, 4),
        "roc_2d": round(roc2d, 4),
        "knn15_lift": round(lift, 3),
    }


def evaluate_core_5fold_cv(X: np.ndarray, y: np.ndarray, core_shape: Tuple[int, int, int]) -> Dict[str, float]:
    """Strict 5-Fold out-of-sample evaluation of TULCA Core + unseen Rank-2 CP projection."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rocs, prs, cp_te_fishers, pca_te_fishers = [], [], [], []

    for tr, te in skf.split(np.zeros(len(y)), y):
        X_tr, X_te, _ = standardize_mode0(X[tr], X[te])
        tm = fit_tulca_core(X_tr, y[tr], core_shape)
        Z_tr = tm.transform(X_tr)
        Z_te = tm.transform(X_te)

        F_tr = tl.unfold(Z_tr, 0)
        F_te = tl.unfold(Z_te, 0)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y[tr])
        prob_te = clf.predict_proba(F_te)[:, 1]
        rocs.append(float(roc_auc_score(y[te], prob_te)))
        prs.append(float(average_precision_score(y[te], prob_te)))

        # Unseen test-fold Rank-2 CP Fisher
        _, _, cp_pack = cp_rank2_project(Z_tr, y[tr])
        pts_cp_te = project_test_onto_cp_factors(Z_te, cp_pack)
        cp_te_fishers.append(float(compute_fisher_ratio_2d(pts_cp_te, y[te])))

        # Unseen test-fold 2D PCA Fisher
        pts_pca_te = PCA(n_components=2, random_state=42).fit(F_tr).transform(F_te)
        pca_te_fishers.append(float(compute_fisher_ratio_2d(pts_pca_te, y[te])))

    return {
        "cv5_core_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_core_pr_auc": round(float(np.mean(prs)), 4),
        "cv5_unseen_cp2d_fisher": round(float(np.mean(cp_te_fishers)), 4),
        "cv5_unseen_pca2d_fisher": round(float(np.mean(pca_te_fishers)), 4),
    }


def scatter_panel(ax: plt.Axes, pts: np.ndarray, y: np.ndarray, title: str, subtitle: str, title_color: str = "#111827") -> None:
    m0, m1 = (y == 0), (y == 1)
    ax.scatter(pts[m0, 0], pts[m0, 1], s=7, alpha=0.27, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Normal ({m0.sum()})")
    ax.scatter(pts[m1, 0], pts[m1, 1], s=14, alpha=0.78, color="#D62728", edgecolors="none", rasterized=True, label=f"Breakdown ({m1.sum()})")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.9, fontweight="bold", color=title_color)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, linestyle="--", alpha=0.22)


def run_dataset_sweep(
    ds_key: str,
    ds_title: str,
    sem_npz_path: Path,
    core_shapes: List[Tuple[int, int, int]],
    saved_npz: Dict[str, np.ndarray],
) -> Tuple[List[Dict], List[Tuple[str, np.ndarray, np.ndarray, Dict]], np.ndarray]:
    X_sem, y = load_labels_for_sem_npz(sem_npz_path)
    X_full_std, _ = standardize_mode0(X_sem)
    V = X_sem.shape[1]

    rows = []
    vis_packs = []
    for cs in core_shapes:
        eff_cs = (min(cs[0], V), min(cs[1], X_sem.shape[2]), min(cs[2], X_sem.shape[3]))
        cs_str = f"{eff_cs[0]}x{eff_cs[1]}x{eff_cs[2]}"
        dim_prod = eff_cs[0] * eff_cs[1] * eff_cs[2]

        # 1. Full TULCA fit -> Rank-2 CP & UMAP
        tm_full = fit_tulca_core(X_full_std, y, eff_cs)
        Z_full = tm_full.transform(X_full_std)

        pts_cp, cp_r2, _ = cp_rank2_project(Z_full, y)
        pts_umap = umap_project(Z_full, y, seed=42)

        st_cp = eval_2d_coords(pts_cp, y)
        st_umap = eval_2d_coords(pts_umap, y)

        # 2. Strict 5-Fold Out-of-Sample CV
        cv_res = evaluate_core_5fold_cv(X_sem, y, eff_cs)

        rec = {
            "core_shape": list(eff_cs),
            "core_label": cs_str,
            "core_total_dim": dim_prod,
            "cp_rank2_fit_r2": cp_r2,
            "cp_2d": st_cp,
            "umap_2d": st_umap,
            "cv5_out_of_sample": cv_res,
        }
        rows.append(rec)
        vis_packs.append((cs_str, pts_cp, pts_umap, rec))
        saved_npz[f"{ds_key}_{cs_str}_cp"] = pts_cp
        saved_npz[f"{ds_key}_{cs_str}_umap"] = pts_umap
        print(
            f"  [{ds_key:16s} Core {cs_str:7s} ({dim_prod:3d}d)] "
            f"5Fold ROC={cv_res['cv5_core_roc_auc']:.4f} UnseenCP-Fisher={cv_res['cv5_unseen_cp2d_fisher']:.4f} | "
            f"CP-2D Fisher={st_cp['fisher_2d']:.4f} (FitR2={cp_r2:.3f}) | "
            f"UMAP-2D Fisher={st_umap['fisher_2d']:.4f} (Lift={st_umap['knn15_lift']:.2f}x)"
        )
    return rows, vis_packs, y


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    iso_cores_6 = [(2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5), (6, 6, 6), (8, 8, 8)]
    asym_cores_3 = [(2, 6, 6), (6, 2, 6), (6, 6, 2)]
    iso_cores_5 = [(2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 6, 6), (8, 8, 8)]

    saved_npz: Dict[str, np.ndarray] = {}
    master_report: Dict = {}

    # 1. No-Blitz Full-14 (N = 2,492, V = 14): 6 Isotropic + 3 Asymmetric Core Sizes
    print("[1/4] Sweeping core sizes on No-Blitz Full-14 (N=2,492, V=14)...")
    nb_iso_rows, nb_iso_vis, y_nb = run_dataset_sweep(
        "noblitz_full14",
        "No-Blitz Full 14 (N=2,492)",
        BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz",
        iso_cores_6,
        saved_npz,
    )
    nb_asym_rows, _, _ = run_dataset_sweep(
        "noblitz_asym14",
        "No-Blitz Asymmetric Cores (N=2,492)",
        BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz",
        asym_cores_3,
        saved_npz,
    )
    master_report["noblitz_full_14_N2492"] = {
        "isotropic_sweep": nb_iso_rows,
        "asymmetric_72d_ablation": nb_asym_rows,
    }

    # FIGURE 1: 2x6 Visual Grid of CP Decomposition vs UMAP across Core Sizes on No-Blitz Full-14
    fig1, axes1 = plt.subplots(2, 6, figsize=(23, 8.2), dpi=180)
    fig1.suptitle(
        "No-Blitz Full-14 (N = 2,492): Effect of TULCA Core Tensor Size (c_pos x c_time x c_feat) on Post-TULCA Rank-2 CP Decomposition (Top) vs UMAP (Bottom)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    for idx, (cs_str, pts_cp, pts_umap, rec) in enumerate(nb_iso_vis):
        dprod = rec["core_total_dim"]
        cv_f = rec["cv5_out_of_sample"]["cv5_unseen_cp2d_fisher"]
        cv_r = rec["cv5_out_of_sample"]["cv5_core_roc_auc"]
        scatter_panel(
            axes1[0, idx],
            pts_cp,
            y_nb,
            f"CP Rank-2 | Core {cs_str} ({dprod}d)",
            f"Fisher={rec['cp_2d']['fisher_2d']:.3f} (Unseen {cv_f:.3f}) | FitR²={rec['cp_rank2_fit_r2']:.2f}",
            title_color="#1d4ed8" if cs_str == "3x3x3" else "#111827",
        )
        scatter_panel(
            axes1[1, idx],
            pts_umap,
            y_nb,
            f"UMAP | Core {cs_str} ({dprod}d)",
            f"Fisher={rec['umap_2d']['fisher_2d']:.3f} | 2D-ROC={rec['umap_2d']['roc_2d']:.3f} | 5F-ROC={cv_r:.3f}",
            title_color="#b91c1c" if cs_str == "3x3x3" else "#111827",
        )
        if idx == 0:
            axes1[0, 0].set_ylabel("Post-TULCA\nCP Decomposition (Rank-2)", fontsize=10.8, fontweight="bold", color="#1e3a8a")
            axes1[1, 0].set_ylabel("Post-TULCA\nUMAP (2D)", fontsize=10.8, fontweight="bold", color="#991b1b")
            axes1[1, 0].legend(loc="lower right", fontsize=8, frameon=True, markerscale=1.8)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig1.savefig(OUT_DIR / "1_noblitz_full14_core_size_cp_vs_umap.png", dpi=180)
    plt.close(fig1)

    # 2. Strict 11p-vs-Nickel No-Ball-13 (N = 1,602, V = 13, Reduced Players)
    print("[2/4] Sweeping core sizes on Strict 11p-Nickel No-Ball-13 (N=1,602, V=13)...")
    s13_rows, s13_vis, y_s13 = run_dataset_sweep(
        "strict11p_noball13",
        "Strict 11p-Nickel No-Ball 13 (N=1,602)",
        BASE_DIR / "outputs/strict_11p_nickel/strict_noball_13/semantic_4d_tensor.npz",
        iso_cores_5,
        saved_npz,
    )
    master_report["strict_11p_noball_13_N1602"] = s13_rows

    # 3. Single-Side Defense+Ball-8 (N = 3,289, V = 8) & Offense+Ball-7 (N = 3,289, V = 7)
    print("[3/4] Sweeping core sizes on Single-Side Defense+Ball-8 (N=3,289, V=8)...")
    def8_rows, def8_vis, y_def8 = run_dataset_sweep(
        "def_ball_8",
        "Defense+Ball Only 8 (N=3,289)",
        BASE_DIR / "outputs/developing_pass_single_side/defense_ball/semantic_4d_tensor.npz",
        iso_cores_5,
        saved_npz,
    )
    master_report["single_side_defense_ball_8_N3289"] = def8_rows

    print("[4/4] Sweeping core sizes on Single-Side Offense+Ball-7 (N=3,289, V=7)...")
    off7_rows, off7_vis, y_off7 = run_dataset_sweep(
        "off_ball_7",
        "Offense+Ball Only 7 (N=3,289)",
        BASE_DIR / "outputs/developing_pass_single_side/offense_ball/semantic_4d_tensor.npz",
        iso_cores_5,
        saved_npz,
    )
    master_report["single_side_offense_ball_7_N3289"] = off7_rows

    # FIGURE 2: Reduced-Player Datasets (No-Ball 13 & Defense+Ball 8) CP vs UMAP across Core Sizes
    fig2, axes2 = plt.subplots(4, 5, figsize=(20.5, 14.2), dpi=180)
    fig2.suptitle(
        "Reduced-Player Datasets: Post-TULCA CP Decomposition vs UMAP Across Core Tensor Sizes\n"
        "[Rows 1-2: Strict 11p-Nickel No-Ball 13 (V=13, N=1,602) | Rows 3-4: Defense+Ball Only 8 (V=8, N=3,289)]",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    for idx, (cs_str, pts_cp, pts_umap, rec) in enumerate(s13_vis):
        cv_f = rec["cv5_out_of_sample"]["cv5_unseen_cp2d_fisher"]
        cv_r = rec["cv5_out_of_sample"]["cv5_core_roc_auc"]
        scatter_panel(
            axes2[0, idx], pts_cp, y_s13,
            f"No-Ball 13 CP | Core {cs_str}",
            f"Fisher={rec['cp_2d']['fisher_2d']:.3f} (Unseen {cv_f:.3f}) | R²={rec['cp_rank2_fit_r2']:.2f}",
        )
        scatter_panel(
            axes2[1, idx], pts_umap, y_s13,
            f"No-Ball 13 UMAP | Core {cs_str}",
            f"Fisher={rec['umap_2d']['fisher_2d']:.3f} | 2D-ROC={rec['umap_2d']['roc_2d']:.3f} | 5F={cv_r:.3f}",
            title_color="#991b1b",
        )
    for idx, (cs_str, pts_cp, pts_umap, rec) in enumerate(def8_vis):
        cv_f = rec["cv5_out_of_sample"]["cv5_unseen_cp2d_fisher"]
        cv_r = rec["cv5_out_of_sample"]["cv5_core_roc_auc"]
        scatter_panel(
            axes2[2, idx], pts_cp, y_def8,
            f"Def+Ball 8 CP | Core {cs_str}",
            f"Fisher={rec['cp_2d']['fisher_2d']:.3f} (Unseen {cv_f:.3f}) | R²={rec['cp_rank2_fit_r2']:.2f}",
        )
        scatter_panel(
            axes2[3, idx], pts_umap, y_def8,
            f"Def+Ball 8 UMAP | Core {cs_str}",
            f"Fisher={rec['umap_2d']['fisher_2d']:.3f} | 2D-ROC={rec['umap_2d']['roc_2d']:.3f} | 5F={cv_r:.3f}",
            title_color="#991b1b",
        )
    axes2[0, 0].set_ylabel("No-Ball 13\nCP (Rank-2)", fontsize=10, fontweight="bold", color="#1e3a8a")
    axes2[1, 0].set_ylabel("No-Ball 13\nUMAP (2D)", fontsize=10, fontweight="bold", color="#991b1b")
    axes2[2, 0].set_ylabel("Def+Ball 8\nCP (Rank-2)", fontsize=10, fontweight="bold", color="#1e3a8a")
    axes2[3, 0].set_ylabel("Def+Ball 8\nUMAP (2D)", fontsize=10, fontweight="bold", color="#991b1b")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(OUT_DIR / "2_reduced_players_core_size_cp_vs_umap.png", dpi=180)
    plt.close(fig2)

    # FIGURE 3: Quantitative Trade-off Curves (In-Sample vs Out-of-Sample 5-Fold Generalization & CP Fit R^2)
    fig3, axes3 = plt.subplots(2, 2, figsize=(16.2, 11.2), dpi=180)
    fig3.suptitle(
        "Quantitative Effect of TULCA Core Tensor Size: CP Decomposition vs UMAP & In-Sample Overfitting vs 5-Fold Generalization",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: No-Blitz Full-14 In-Sample vs Unseen 5-Fold Fisher & ROC across Core Sizes
    ax = axes3[0, 0]
    x_lbls = [r["core_label"] + f"\n({r['core_total_dim']}d)" for r in nb_iso_rows]
    xs = np.arange(len(nb_iso_rows))
    ax.plot(xs, [r["cp_2d"]["fisher_2d"] for r in nb_iso_rows], "o-", lw=2.2, color="#2563eb", label="Full-Fit CP Rank-2 Fisher (In-Sample)")
    ax.plot(xs, [r["umap_2d"]["fisher_2d"] for r in nb_iso_rows], "s-", lw=2.2, color="#dc2626", label="Full-Fit UMAP 2D Fisher (In-Sample)")
    ax.plot(xs, [r["cv5_out_of_sample"]["cv5_unseen_cp2d_fisher"] for r in nb_iso_rows], "o--", lw=2.2, color="#1d4ed8", label="5-Fold UNSEEN Test CP Rank-2 Fisher")
    ax.plot(xs, [r["cv5_out_of_sample"]["cv5_unseen_pca2d_fisher"] for r in nb_iso_rows], "^--", lw=2.0, color="#059669", label="5-Fold UNSEEN Test PCA-2D Fisher")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_lbls, fontsize=9, fontweight="bold")
    ax.set_ylabel("2D Fisher Separation Ratio")
    ax.set_title("A. No-Blitz Full-14: In-Sample Inflation vs Unseen 5-Fold 2D Separation", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: 5-Fold Out-of-Sample Core ROC-AUC across All 4 Datasets (Full-14, No-Ball-13, Def+Ball-8, Off+Ball-7)
    ax = axes3[0, 1]
    for rows_d, lbl_d, col_d, mk_d in [
        (nb_iso_rows, "No-Blitz Full-14 (V=14)", "#dc2626", "o"),
        (s13_rows, "11p-Nickel No-Ball-13 (V=13)", "#2563eb", "s"),
        (def8_rows, "Developing Defense+Ball-8 (V=8)", "#059669", "^"),
        (off7_rows, "Developing Offense+Ball-7 (V=7)", "#d97706", "D"),
    ]:
        dims = [r["core_total_dim"] for r in rows_d]
        rocs = [r["cv5_out_of_sample"]["cv5_core_roc_auc"] for r in rows_d]
        ax.plot(dims, rocs, marker=mk_d, lw=2.1, color=col_d, label=lbl_d)
        for dx, ry, rl in zip(dims, rocs, [r["core_label"] for r in rows_d]):
            ax.annotate(rl, (dx, ry), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("Core Tensor Total Dimension (c_pos × c_time × c_feat, log scale)")
    ax.set_ylabel("5-Fold Out-of-Sample ROC-AUC")
    ax.set_title("B. Out-of-Sample 5-Fold ROC-AUC Across Core Sizes (4 Datasets)", fontweight="bold", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel C: Rank-2 CP Reconstruction Fit R^2 vs Core Tensor Size
    ax = axes3[1, 0]
    for rows_d, lbl_d, col_d, mk_d in [
        (nb_iso_rows, "No-Blitz Full-14", "#dc2626", "o"),
        (s13_rows, "11p-Nickel No-Ball-13", "#2563eb", "s"),
        (def8_rows, "Defense+Ball-8", "#059669", "^"),
        (off7_rows, "Offense+Ball-7", "#d97706", "D"),
    ]:
        dims = [r["core_total_dim"] for r in rows_d]
        r2s = [r["cp_rank2_fit_r2"] * 100.0 for r in rows_d]
        ax.plot(dims, r2s, marker=mk_d, lw=2.1, color=col_d, label=lbl_d)
    ax.set_xscale("log")
    ax.set_xlabel("Core Tensor Total Dimension (log scale)")
    ax.set_ylabel("Rank-2 CP Explained Core Variance R² (%)")
    ax.set_title("C. Why Compact Cores Suit Rank-2 CP: Core Variance Captured by 2D CP", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel D: Asymmetric 72-Dim Core Ablation (2x6x6 vs 6x2x6 vs 6x6x2 vs 3x3x3 vs 4x4x4)
    ax = axes3[1, 1]
    ab_items = [nb_iso_rows[1], nb_iso_rows[2]] + nb_asym_rows  # 3x3x3, 4x4x4, 2x6x6, 6x2x6, 6x6x2
    ab_names = [
        "3x3x3 (27d)\n[Balanced]",
        "4x4x4 (64d)\n[Balanced]",
        "2x6x6 (72d)\n[Pos Compressed]",
        "6x2x6 (72d)\n[Time Compressed]",
        "6x6x2 (72d)\n[Feat Compressed]",
    ]
    xa = np.arange(len(ab_items))
    w = 0.26
    ax.bar(xa - w, [r["cp_2d"]["fisher_2d"] for r in ab_items], width=w, color="#3b82f6", label="CP Rank-2 Fisher (Full)")
    ax.bar(xa, [r["umap_2d"]["fisher_2d"] for r in ab_items], width=w, color="#ef4444", label="UMAP 2D Fisher (Full)")
    ax.bar(xa + w, [r["cv5_out_of_sample"]["cv5_unseen_cp2d_fisher"] for r in ab_items], width=w, color="#10b981", label="Unseen 5-Fold CP Fisher")
    for idx_a, r in enumerate(ab_items):
        ax.text(
            idx_a,
            max(r["cp_2d"]["fisher_2d"], r["umap_2d"]["fisher_2d"]) + 0.012,
            f"5F ROC\n{r['cv5_out_of_sample']['cv5_core_roc_auc']:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(xa)
    ax.set_xticklabels(ab_names, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, max(max(r["cp_2d"]["fisher_2d"], r["umap_2d"]["fisher_2d"]) for r in ab_items) * 1.28)
    ax.set_ylabel("2D Fisher Separation Ratio")
    ax.set_title("D. Asymmetric Mode Rank Ablation (Position vs Time vs Semantic Channel)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig3.savefig(OUT_DIR / "3_core_size_quantitative_tradeoffs.png", dpi=180)
    plt.close(fig3)

    with open(OUT_DIR / "core_tensor_size_report.json", "w", encoding="utf-8") as f:
        json.dump(master_report, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "core_size_cp_umap_coords.npz", **saved_npz)
    print(f"[DONE] Saved core tensor size sweep report, coordinates, and 3 figures to {OUT_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
