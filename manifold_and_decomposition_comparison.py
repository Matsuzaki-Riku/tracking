"""
t-SNE & Alternative Dimensionality Reduction / Tensor Decomposition Comparison
(`manifold_and_decomposition_comparison.py`).

Compares 9 methods (multilinear tensor decompositions, linear/nonlinear projections,
and manifold learning) across:
  - Experiment A: 3 stages on No-Blitz Full-14 (N=2,492):
      1. Raw (x,y,s) trajectories
      2. Pre-TULCA Unsupervised SSL embeddings
      3. Post-TULCA Core (both 3x3x3 = 27d and 4x4x4 = 64d)
  - Experiment B: Post-TULCA 8-method comparison across reduced-player & strict datasets:
      1. Strict 11p x 4-2-5 Nickel Full-14 (N=1,602, V=14, core 4x4x4)
      2. Strict 11p x 4-2-5 Nickel No-Ball-13 (N=1,602, V=13, core 4x4x4)
      3. Single-Side Defense+Ball-8 (N=3,289, V=8, core 4x4x4)
      4. No-Blitz Inside-9 (N=2,492, V=9, saved core 3x3x3)
  - Experiment C: Strict 5-Fold Out-of-Sample 2D generalization (all 9 methods except
    transductive SpectralEmbedding, with kNN-OOS projection for t-SNE) plus t-SNE
    perplexity x metric sensitivity sweep.

Outputs in `outputs/manifold_comparison/`:
  - `1_three_stage_8methods_noblitz.png`
  - `2_reduced_players_8methods_post_tulca.png`
  - `3_out_of_sample_and_tsne_analysis.png`
  - `manifold_comparison_report.json`
  - `manifold_2d_coords.npz`
"""

from __future__ import annotations

import json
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
import umap
from sklearn.decomposition import FastICA, KernelPCA, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import Isomap, SpectralEmbedding, TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tulca import TULCA

from tulca_analysis import compute_fisher_ratio_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/manifold_comparison"

VIS_METHODS_8 = [
    "CP Rank-2",
    "Tucker-(2,2,2,2)",
    "PCA",
    "KernelPCA-RBF",
    "Isomap",
    "Spectral",
    "UMAP",
    "t-SNE",
]

ALL_METHODS_9 = [
    "CP Rank-2",
    "Tucker-(2,2,2,2)",
    "PCA",
    "FastICA",
    "KernelPCA-RBF",
    "Isomap",
    "Spectral",
    "UMAP",
    "t-SNE",
]

OOS_METHODS_8 = [
    "CP Rank-2",
    "Tucker-(2,2,2,2)",
    "PCA",
    "FastICA",
    "KernelPCA-RBF",
    "Isomap",
    "UMAP",
    "t-SNE (kNN-OOS)",
]


def load_sem_and_labels(sem_npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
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


def load_raw_4d_and_vec(plays_npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(plays_npz_path)
    arr = d["data"].astype(np.float32)  # (N, 3, 64, 14)
    gids = d["game_ids"].astype(np.int64)
    pids = d["play_ids"].astype(np.int64)
    plays_df = pd.read_csv(DATA_DIR / "plays.csv", usecols=["gameId", "playId", "epa", "playResult"])
    meta = pd.DataFrame({"gameId": gids, "playId": pids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yds = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
    y = ((epa >= 1.5) | (yds >= 20.0)).astype(np.int64)

    # 4D pooled tensor (N, 14, 16, 3)
    raw_4d = arr.reshape(len(arr), 3, 16, 4, arr.shape[3]).mean(axis=3)  # (N, 3, 16, 14)
    raw_4d = np.transpose(raw_4d, (0, 3, 2, 1)).astype(np.float32)

    # Compact early/mid/late vector matching reduced_players_umap.py
    early = arr[:, :, :24, :].mean(axis=2).reshape(len(arr), -1)
    mid = arr[:, :, 24:48, :].mean(axis=2).reshape(len(arr), -1)
    late = arr[:, :, 48:, :].mean(axis=2).reshape(len(arr), -1)
    raw_vec = np.concatenate([early, mid, late], axis=1).astype(np.float32)
    return raw_4d, raw_vec, y


def pool_ssl_vec(X_sem: np.ndarray) -> np.ndarray:
    early = X_sem[:, :, :5, :].mean(axis=(1, 2))
    mid = X_sem[:, :, 5:11, :].mean(axis=(1, 2))
    late = X_sem[:, :, 11:, :].mean(axis=(1, 2))
    return np.concatenate([early, mid, late], axis=1).astype(np.float32)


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


def align_2d(pts: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).copy()
    p = (p - p.mean(axis=0)) / (p.std(axis=0) + 1e-8)
    if p[y == 1, 0].mean() < p[y == 0, 0].mean():
        p[:, 0] *= -1.0
    if p[y == 1, 1].mean() < p[y == 0, 1].mean():
        p[:, 1] *= -1.0
    return p.astype(np.float32)


def apply_all_9_methods(
    T_4d: np.ndarray,
    F_vec: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run all 9 2D mapping methods on identical standardized 4D tensor / vector representations."""
    T_std, _ = standardize_mode0(T_4d)
    F_std = StandardScaler().fit_transform(F_vec.astype(np.float32))
    out: Dict[str, np.ndarray] = {}

    # 1. CP Rank-2
    _, cp_factors = tl.decomposition.parafac(T_std, rank=2, init="svd", random_state=seed, n_iter_max=120)
    out["CP Rank-2"] = align_2d(cp_factors[0], y)

    # 2. Tucker-(2,2,2,2) orthogonal multilinear decomposition
    trank = [2, min(2, T_std.shape[1]), min(2, T_std.shape[2]), min(2, T_std.shape[3])]
    _, tk_factors = tl.decomposition.tucker(T_std, rank=trank, init="svd", random_state=seed)
    out["Tucker-(2,2,2,2)"] = align_2d(tk_factors[0], y)

    # 3. PCA
    out["PCA"] = align_2d(PCA(n_components=2, random_state=seed).fit_transform(F_std), y)

    # 4. FastICA
    out["FastICA"] = align_2d(FastICA(n_components=2, random_state=seed, max_iter=500).fit_transform(F_std), y)

    # 5. KernelPCA (RBF)
    out["KernelPCA-RBF"] = align_2d(KernelPCA(n_components=2, kernel="rbf", random_state=seed).fit_transform(F_std), y)

    # 6. Isomap
    out["Isomap"] = align_2d(Isomap(n_components=2, n_neighbors=25, n_jobs=-1).fit_transform(F_std), y)

    # 7. Spectral Embedding (Laplacian Eigenmaps)
    out["Spectral"] = align_2d(
        SpectralEmbedding(n_components=2, n_neighbors=25, random_state=seed, n_jobs=-1).fit_transform(F_std), y
    )

    # 8. UMAP (cosine)
    out["UMAP"] = align_2d(
        umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(F_std),
        y,
    )

    # 9. t-SNE (cosine, PCA init)
    out["t-SNE"] = align_2d(
        TSNE(
            n_components=2,
            perplexity=35.0,
            init="pca",
            learning_rate="auto",
            metric="cosine",
            random_state=seed,
            n_jobs=-1,
        ).fit_transform(F_std),
        y,
    )
    return out


def eval_2d_embedding(pts: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, float]:
    fisher = float(compute_fisher_ratio_2d(pts, y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lin = np.zeros(len(y), dtype=np.float64)
    oof_rbf = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(pts, y):
        sc = StandardScaler().fit(pts[tr])
        Xtr, Xte = sc.transform(pts[tr]), sc.transform(pts[te])
        clf_l = LogisticRegression(class_weight="balanced", max_iter=500).fit(Xtr, y[tr])
        oof_lin[te] = clf_l.predict_proba(Xte)[:, 1]
        clf_r = SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=seed).fit(Xtr, y[tr])
        oof_rbf[te] = clf_r.decision_function(Xte)

    lin_roc = float(roc_auc_score(y, oof_lin))
    rbf_roc = float(roc_auc_score(y, oof_rbf))

    nn = NearestNeighbors(n_neighbors=16).fit(pts)
    idxs = nn.kneighbors(pts, return_distance=False)[:, 1:]
    bd_mask = y == 1
    lift = float(y[idxs[bd_mask]].mean() / max(float(bd_mask.mean()), 1e-6))
    return {
        "fisher_2d": round(fisher, 4),
        "linear_roc_2d": round(lin_roc, 4),
        "rbf_roc_2d": round(rbf_roc, 4),
        "knn15_lift": round(lift, 3),
    }


def eval_5fold_oos_methods(
    X_sem: np.ndarray,
    y: np.ndarray,
    core_shape: Tuple[int, int, int],
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Strict 5-Fold Out-of-Sample 2D generalization:
    TULCA, scaling, 2D reducers, and downstream linear/RBF classifiers are ALL fit strictly on train fold.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc: Dict[str, Dict[str, List[float]]] = {
        m: {"fisher": [], "lin_roc": [], "rbf_roc": []} for m in OOS_METHODS_8
    }

    for fold_i, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        X_tr, X_te, _ = standardize_mode0(X_sem[tr], X_sem[te])
        y_tr, y_te = y[tr], y[te]
        tm = fit_tulca_core(X_tr, y_tr, core_shape)
        Z_tr = tm.transform(X_tr)
        Z_te = tm.transform(X_te)

        sc = StandardScaler().fit(tl.unfold(Z_tr, 0).astype(np.float32))
        F_tr = sc.transform(tl.unfold(Z_tr, 0).astype(np.float32))
        F_te = sc.transform(tl.unfold(Z_te, 0).astype(np.float32))

        Z_tr_mat = tl.unfold(Z_tr, 0)
        Z_te_mat = tl.unfold(Z_te, 0)

        def record(method_name: str, p_tr: np.ndarray, p_te: np.ndarray) -> None:
            sc2 = StandardScaler().fit(p_tr)
            P_tr, P_te = sc2.transform(p_tr), sc2.transform(p_te)
            acc[method_name]["fisher"].append(float(compute_fisher_ratio_2d(P_te, y_te)))
            clf_l = LogisticRegression(class_weight="balanced", max_iter=500).fit(P_tr, y_tr)
            acc[method_name]["lin_roc"].append(float(roc_auc_score(y_te, clf_l.predict_proba(P_te)[:, 1])))
            clf_r = SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=seed).fit(P_tr, y_tr)
            acc[method_name]["rbf_roc"].append(float(roc_auc_score(y_te, clf_r.decision_function(P_te))))

        # 1. CP Rank-2 (Khatri-Rao LS projection)
        cp_w, cp_f = tl.decomposition.parafac(Z_tr, rank=2, init="svd", random_state=seed, n_iter_max=120)
        B_cp = tl.tenalg.khatri_rao([cp_f[1], cp_f[2], cp_f[3]]) * cp_w[None, :]
        p_cp_te = np.linalg.lstsq(B_cp, Z_te_mat.T, rcond=None)[0].T
        record("CP Rank-2", cp_f[0], p_cp_te)

        # 2. Tucker-(2,2,2,2) (orthogonal LS projection)
        trank = [2, min(2, Z_tr.shape[1]), min(2, Z_tr.shape[2]), min(2, Z_tr.shape[3])]
        tk_core, tk_f = tl.decomposition.tucker(Z_tr, rank=trank, init="svd", random_state=seed)
        B_tk_tensor = tl.tenalg.multi_mode_dot(tk_core, tk_f[1:], modes=[1, 2, 3])
        B_tk = tl.unfold(B_tk_tensor, 0)  # (2, prod)
        p_tk_te = np.linalg.lstsq(B_tk.T, Z_te_mat.T, rcond=None)[0].T
        record("Tucker-(2,2,2,2)", tk_f[0], p_tk_te)

        # 3. PCA
        mdl = PCA(n_components=2, random_state=seed).fit(F_tr)
        record("PCA", mdl.transform(F_tr), mdl.transform(F_te))

        # 4. FastICA
        mdl = FastICA(n_components=2, random_state=seed, max_iter=500).fit(F_tr)
        record("FastICA", mdl.transform(F_tr), mdl.transform(F_te))

        # 5. KernelPCA (RBF)
        mdl = KernelPCA(n_components=2, kernel="rbf", random_state=seed).fit(F_tr)
        record("KernelPCA-RBF", mdl.transform(F_tr), mdl.transform(F_te))

        # 6. Isomap
        mdl = Isomap(n_components=2, n_neighbors=25, n_jobs=-1).fit(F_tr)
        record("Isomap", mdl.transform(F_tr), mdl.transform(F_te))

        # 7. UMAP
        mdl = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit(F_tr)
        record("UMAP", mdl.embedding_, mdl.transform(F_te))

        # 8. t-SNE (inverse-distance weighted k=15 NN out-of-sample projection)
        ts_tr = TSNE(
            n_components=2,
            perplexity=35.0,
            init="pca",
            learning_rate="auto",
            metric="cosine",
            random_state=seed,
            n_jobs=-1,
        ).fit_transform(F_tr)
        nn = NearestNeighbors(n_neighbors=15, metric="cosine").fit(F_tr)
        dists, idxs = nn.kneighbors(F_te)
        wts = 1.0 / (dists + 1e-6)
        wts /= wts.sum(axis=1, keepdims=True)
        ts_te = np.einsum("ij,ijk->ik", wts, ts_tr[idxs])
        record("t-SNE (kNN-OOS)", ts_tr, ts_te)

        print(f"    OOS Fold {fold_i + 1}/5 done for core {core_shape}")

    summary: Dict[str, Dict[str, float]] = {}
    for m in OOS_METHODS_8:
        summary[m] = {
            "unseen_fisher_2d": round(float(np.mean(acc[m]["fisher"])), 4),
            "unseen_linear_roc_2d": round(float(np.mean(acc[m]["lin_roc"])), 4),
            "unseen_rbf_roc_2d": round(float(np.mean(acc[m]["rbf_roc"])), 4),
        }
    return summary


def scatter_cell(
    ax: plt.Axes,
    pts: np.ndarray,
    y: np.ndarray,
    title: str,
    subtitle: str,
    title_color: str = "#111827",
) -> None:
    m0, m1 = (y == 0), (y == 1)
    ax.scatter(pts[m0, 0], pts[m0, 1], s=5.5, alpha=0.25, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Normal ({m0.sum()})")
    ax.scatter(pts[m1, 0], pts[m1, 1], s=11.0, alpha=0.76, color="#D62728", edgecolors="none", rasterized=True, label=f"Breakdown ({m1.sum()})")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.0, fontweight="bold", color=title_color, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, linestyle="--", alpha=0.20)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    report: Dict = {}
    saved_coords: Dict[str, np.ndarray] = {}

    # =========================================================================
    # EXPERIMENT A: 3-STAGE x 9-METHOD COMPARISON ON NO-BLITZ FULL-14 (N=2,492)
    # =========================================================================
    print("[1/4] Experiment A: 3-stage comparison on No-Blitz Full-14 (N=2,492)...")
    raw_4d, raw_vec, y_nb = load_raw_4d_and_vec(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz")
    X_nb_sem, y_nb_chk = load_sem_and_labels(BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz")
    assert np.array_equal(y_nb, y_nb_chk), "Label alignment mismatch!"

    X_nb_std, _ = standardize_mode0(X_nb_sem)
    Z_nb_3 = fit_tulca_core(X_nb_std, y_nb, (3, 3, 3)).transform(X_nb_std)
    Z_nb_4 = fit_tulca_core(X_nb_std, y_nb, (4, 4, 4)).transform(X_nb_std)

    stages_cfg = [
        ("raw_xys", "Stage 1: Raw (x,y,s)", raw_4d, raw_vec),
        ("pre_tulca_ssl", "Stage 2: Pre-TULCA SSL", X_nb_sem, pool_ssl_vec(X_nb_sem)),
        ("post_tulca_3x3x3", "Stage 3a: Post-TULCA (3x3x3)", Z_nb_3, tl.unfold(Z_nb_3, 0)),
        ("post_tulca_4x4x4", "Stage 3b: Post-TULCA (4x4x4)", Z_nb_4, tl.unfold(Z_nb_4, 0)),
    ]

    exp_a_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    exp_a_pts: Dict[str, Dict[str, np.ndarray]] = {}
    for skey, slabel, T_in, F_in in stages_cfg:
        pts_map = apply_all_9_methods(T_in, F_in, y_nb, seed=42)
        exp_a_pts[skey] = pts_map
        exp_a_metrics[skey] = {}
        print(f"  [{slabel}]")
        for m in ALL_METHODS_9:
            st = eval_2d_embedding(pts_map[m], y_nb)
            exp_a_metrics[skey][m] = st
            saved_coords[f"nb_{skey}_{m}"] = pts_map[m]
            print(
                f"    {m:17s}: Fisher={st['fisher_2d']:.4f} | LinROC={st['linear_roc_2d']:.4f} | "
                f"RBF-ROC={st['rbf_roc_2d']:.4f} | 15NN-Lift={st['knn15_lift']:.2f}x"
            )
    report["exp_a_noblitz_full14_stages"] = exp_a_metrics

    # FIGURE 1: 3 rows x 8 columns (Raw, Pre-TULCA SSL, Post-TULCA 4x4x4)
    fig1, axes1 = plt.subplots(3, 8, figsize=(26, 10.6), dpi=160)
    fig1.suptitle(
        "No-Blitz Full-14 (N = 2,492): 8 Dimensionality Reduction & Tensor Decomposition Methods Across 3 Stages\n"
        "(Row 1: Raw (x,y,s) | Row 2: Pre-TULCA Unsupervised SSL | Row 3: Post-TULCA Core 4x4x4 [64d])",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
    )
    row_specs = [
        ("raw_xys", "Raw (x,y,s)", "#374151"),
        ("pre_tulca_ssl", "Pre-TULCA SSL\n(Unsupervised)", "#1d4ed8"),
        ("post_tulca_4x4x4", "Post-TULCA\n(4x4x4 Core)", "#b91c1c"),
    ]
    for r_i, (skey, rlbl, rcol) in enumerate(row_specs):
        for c_i, m in enumerate(VIS_METHODS_8):
            st = exp_a_metrics[skey][m]
            scatter_cell(
                axes1[r_i, c_i],
                exp_a_pts[skey][m],
                y_nb,
                f"{m}" if r_i == 0 else m,
                f"F={st['fisher_2d']:.3f} | L={st['linear_roc_2d']:.3f}/R={st['rbf_roc_2d']:.3f}\nLift={st['knn15_lift']:.2f}x",
                title_color=rcol if r_i == 2 else "#111827",
            )
        axes1[r_i, 0].set_ylabel(rlbl, fontsize=10.5, fontweight="bold", color=rcol)
    axes1[2, 0].legend(loc="lower right", fontsize=7.5, frameon=True, markerscale=1.8)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1.savefig(OUT_DIR / "1_three_stage_8methods_noblitz.png", dpi=160)
    plt.close(fig1)

    # =========================================================================
    # EXPERIMENT B: REDUCED-PLAYER & STRICT DATASETS x 9 POST-TULCA METHODS
    # =========================================================================
    print("[2/4] Experiment B: Post-TULCA 9-method comparison across 4 reduced/strict datasets...")
    # 1. Strict 11p x Nickel Full-14 (4x4x4)
    X_s14, y_s14 = load_sem_and_labels(BASE_DIR / "outputs/strict_11p_nickel/strict_full_14/semantic_4d_tensor.npz")
    X_s14_std, _ = standardize_mode0(X_s14)
    Z_s14 = fit_tulca_core(X_s14_std, y_s14, (4, 4, 4)).transform(X_s14_std)

    # 2. Strict 11p x Nickel No-Ball-13 (4x4x4)
    X_s13, y_s13 = load_sem_and_labels(BASE_DIR / "outputs/strict_11p_nickel/strict_noball_13/semantic_4d_tensor.npz")
    X_s13_std, _ = standardize_mode0(X_s13)
    Z_s13 = fit_tulca_core(X_s13_std, y_s13, (4, 4, 4)).transform(X_s13_std)

    # 3. Single-Side Defense+Ball-8 (4x4x4)
    X_def8, y_def8 = load_sem_and_labels(BASE_DIR / "outputs/developing_pass_single_side/defense_ball/semantic_4d_tensor.npz")
    X_def8_std, _ = standardize_mode0(X_def8)
    Z_def8 = fit_tulca_core(X_def8_std, y_def8, (4, 4, 4)).transform(X_def8_std)

    # 4. No-Blitz Inside-9 (saved 3x3x3 core Z_sem_disc)
    in9_res = np.load(BASE_DIR / "outputs/noblitz_suite/inside_9/tulca_results.npz")
    Z_in9 = in9_res["Z_sem_disc"].astype(np.float64)
    y_in9 = in9_res["y_breakdown"].astype(np.int64)

    ds_specs = [
        ("strict_11p_full14", "11p-Nickel Full-14\n(N=1,602, 4x4x4)", Z_s14, y_s14),
        ("strict_11p_noball13", "11p-Nickel No-Ball-13\n(N=1,602, 4x4x4)", Z_s13, y_s13),
        ("defense_ball_8", "Defense+Ball-8\n(N=3,289, 4x4x4)", Z_def8, y_def8),
        ("noblitz_inside9", "No-Blitz Inside-9\n(N=2,492, 3x3x3)", Z_in9, y_in9),
    ]

    exp_b_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    exp_b_pts: Dict[str, Dict[str, np.ndarray]] = {}
    for dkey, dlabel, Z_in, y_in in ds_specs:
        pts_map = apply_all_9_methods(Z_in, tl.unfold(Z_in, 0), y_in, seed=42)
        exp_b_pts[dkey] = pts_map
        exp_b_metrics[dkey] = {}
        print(f"  [{dlabel.replace(chr(10), ' ')}]")
        for m in ALL_METHODS_9:
            st = eval_2d_embedding(pts_map[m], y_in)
            exp_b_metrics[dkey][m] = st
            saved_coords[f"{dkey}_{m}"] = pts_map[m]
            print(
                f"    {m:17s}: Fisher={st['fisher_2d']:.4f} | LinROC={st['linear_roc_2d']:.4f} | "
                f"RBF-ROC={st['rbf_roc_2d']:.4f} | 15NN-Lift={st['knn15_lift']:.2f}x"
            )
    report["exp_b_reduced_strict_post_tulca"] = exp_b_metrics

    # FIGURE 2: 4 rows x 8 columns
    fig2, axes2 = plt.subplots(4, 8, figsize=(26, 13.6), dpi=160)
    fig2.suptitle(
        "Reduced-Player & Strict Personnel-Controlled Datasets: Post-TULCA 8-Method 2D Separation Comparison",
        fontsize=14.0,
        fontweight="bold",
        y=0.988,
    )
    for r_i, (dkey, dlabel, _, y_in) in enumerate(ds_specs):
        for c_i, m in enumerate(VIS_METHODS_8):
            st = exp_b_metrics[dkey][m]
            scatter_cell(
                axes2[r_i, c_i],
                exp_b_pts[dkey][m],
                y_in,
                m,
                f"F={st['fisher_2d']:.3f} | L={st['linear_roc_2d']:.3f}/R={st['rbf_roc_2d']:.3f}\nLift={st['knn15_lift']:.2f}x",
                title_color="#b91c1c" if m in ("Tucker-(2,2,2,2)", "t-SNE", "UMAP") else "#111827",
            )
        axes2[r_i, 0].set_ylabel(dlabel, fontsize=9.8, fontweight="bold", color="#1e3a8a")
    axes2[0, 0].legend(loc="lower right", fontsize=7.2, frameon=True, markerscale=1.8)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig2.savefig(OUT_DIR / "2_reduced_players_8methods_post_tulca.png", dpi=160)
    plt.close(fig2)

    # =========================================================================
    # EXPERIMENT C: STRICT 5-FOLD OOS GENERALIZATION & t-SNE SENSITIVITY SWEEP
    # =========================================================================
    print("[3/4] Experiment C1: Strict 5-Fold Out-of-Sample 2D generalization...")
    oos_nb4 = eval_5fold_oos_methods(X_nb_sem, y_nb, (4, 4, 4), seed=42)
    oos_nb3 = eval_5fold_oos_methods(X_nb_sem, y_nb, (3, 3, 3), seed=42)
    oos_s13 = eval_5fold_oos_methods(X_s13, y_s13, (4, 4, 4), seed=42)
    report["exp_c_5fold_oos"] = {
        "noblitz_full14_4x4x4": oos_nb4,
        "noblitz_full14_3x3x3": oos_nb3,
        "strict_11p_noball13_4x4x4": oos_s13,
    }
    print("  [5-Fold OOS Summary — No-Blitz Full-14 (4x4x4)]")
    for m, d in oos_nb4.items():
        print(f"    {m:18s}: Unseen Fisher={d['unseen_fisher_2d']:.4f} | LinROC={d['unseen_linear_roc_2d']:.4f} | RBF-ROC={d['unseen_rbf_roc_2d']:.4f}")

    print("[4/4] Experiment C2: t-SNE perplexity x metric sensitivity sweep...")
    perps = [10, 20, 35, 50, 80]
    metrics_list = ["cosine", "euclidean"]
    tsne_sweep: Dict[str, Dict] = {}
    for ctag, Z_core in [("3x3x3", Z_nb_3), ("4x4x4", Z_nb_4)]:
        F_core = StandardScaler().fit_transform(tl.unfold(Z_core, 0).astype(np.float32))
        tsne_sweep[ctag] = {}
        for met in metrics_list:
            tsne_sweep[ctag][met] = {}
            for pp in perps:
                xy = align_2d(
                    TSNE(
                        n_components=2,
                        perplexity=float(pp),
                        init="pca",
                        learning_rate="auto",
                        metric=met,
                        random_state=42,
                        n_jobs=-1,
                    ).fit_transform(F_core),
                    y_nb,
                )
                tsne_sweep[ctag][met][str(pp)] = eval_2d_embedding(xy, y_nb)
    report["exp_c_tsne_sweep_noblitz_full14"] = tsne_sweep

    # FIGURE 3: 2x2 Summary Analysis
    fig3, axes3 = plt.subplots(2, 2, figsize=(17.0, 11.4), dpi=180)
    fig3.suptitle(
        "Quantitative Benchmark: t-SNE, UMAP, Manifold, Kernel & Orthogonal Tucker Decomposition (Post-TULCA)",
        fontsize=13.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Full-Fit vs Strict 5-Fold Unseen Test 2D Fisher (No-Blitz Full-14, 4x4x4)
    ax = axes3[0, 0]
    m_pairs = [
        ("CP Rank-2", "CP Rank-2"),
        ("Tucker-(2,2,2,2)", "Tucker-(2,2,2,2)"),
        ("PCA", "PCA"),
        ("FastICA", "FastICA"),
        ("KernelPCA-RBF", "KernelPCA-RBF"),
        ("Isomap", "Isomap"),
        ("UMAP", "UMAP"),
        ("t-SNE", "t-SNE (kNN-OOS)"),
    ]
    full_f = [exp_a_metrics["post_tulca_4x4x4"][mf]["fisher_2d"] for mf, _ in m_pairs]
    oos_f = [oos_nb4[mo]["unseen_fisher_2d"] for _, mo in m_pairs]
    x_a = np.arange(len(m_pairs))
    w = 0.36
    b1 = ax.bar(x_a - w / 2, full_f, width=w, color="#3b82f6", label="Full-Fit 2D Fisher")
    b2 = ax.bar(x_a + w / 2, oos_f, width=w, color="#ef4444", label="Strict 5-Fold Unseen Test 2D Fisher")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.6)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_a)
    ax.set_xticklabels([mf for mf, _ in m_pairs], rotation=22, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("2D Fisher Separation Ratio")
    ax.set_ylim(0, max(full_f + oos_f) * 1.24)
    ax.set_title("A. Full-Fit vs 5-Fold Unseen 2D Fisher (No-Blitz Full-14, 4x4x4)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Linear ROC vs Nonlinear RBF-SVM ROC across All 9 Methods (Post-TULCA 4x4x4)
    ax = axes3[0, 1]
    lin_r = [exp_a_metrics["post_tulca_4x4x4"][m]["linear_roc_2d"] for m in ALL_METHODS_9]
    rbf_r = [exp_a_metrics["post_tulca_4x4x4"][m]["rbf_roc_2d"] for m in ALL_METHODS_9]
    x_b = np.arange(len(ALL_METHODS_9))
    b3 = ax.bar(x_b - w / 2, lin_r, width=w, color="#0ea5e9", label="2D Linear ROC-AUC (LogReg)")
    b4 = ax.bar(x_b + w / 2, rbf_r, width=w, color="#10b981", label="2D Nonlinear ROC-AUC (RBF-SVM)")
    for i, bar in enumerate(b4):
        lift_v = exp_a_metrics["post_tulca_4x4x4"][ALL_METHODS_9[i]]["knn15_lift"]
        ax.text(bar.get_x() + bar.get_width() / 2, max(lin_r[i], rbf_r[i]) + 0.004, f"{lift_v:.2f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.set_xticks(x_b)
    ax.set_xticklabels(ALL_METHODS_9, rotation=22, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.55, max(max(lin_r), max(rbf_r)) + 0.045)
    ax.set_ylabel("2D 5-Fold ROC-AUC (Top label = 15-NN Lift)")
    ax.set_title("B. Linear vs Nonlinear 2D Separability Across All 9 Methods (4x4x4)", fontweight="bold", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel C: t-SNE Perplexity x Distance Metric Sensitivity Sweep
    ax = axes3[1, 0]
    for ctag, ls in [("4x4x4", "-"), ("3x3x3", "--")]:
        for met, col in [("cosine", "#dc2626"), ("euclidean", "#2563eb")]:
            ys_rbf = [tsne_sweep[ctag][met][str(pp)]["rbf_roc_2d"] for pp in perps]
            ys_lin = [tsne_sweep[ctag][met][str(pp)]["linear_roc_2d"] for pp in perps]
            ax.plot(perps, ys_rbf, marker="o", linestyle=ls, lw=2.0, color=col, label=f"RBF-ROC ({ctag}, {met})")
            ax.plot(perps, ys_lin, marker="s", linestyle=ls, lw=1.3, alpha=0.55, color=col, label=f"Lin-ROC ({ctag}, {met})")
    ax.set_xticks(perps)
    ax.set_xlabel("t-SNE Perplexity")
    ax.set_ylabel("2D ROC-AUC (No-Blitz Full-14)")
    ax.set_title("C. t-SNE Sensitivity: Perplexity (10..80) & Metric (Cosine vs Euclidean)", fontweight="bold", fontsize=11)
    ax.legend(loc="lower right", fontsize=7.6, ncol=2, frameon=True)

    # Panel D: Cross-Dataset Unseen 2D RBF-ROC Heatmap (Strict 5-Fold Out-of-Sample)
    ax = axes3[1, 1]
    hm_cols = [
        ("noblitz_full14_4x4x4", "No-Blitz Full-14\n(4x4x4, Unseen)"),
        ("noblitz_full14_3x3x3", "No-Blitz Full-14\n(3x3x3, Unseen)"),
        ("strict_11p_noball13_4x4x4", "11p-Nickel No-Ball-13\n(4x4x4, Unseen)"),
    ]
    mat = np.zeros((len(OOS_METHODS_8), len(hm_cols)))
    annot = np.empty_like(mat, dtype=object)
    for r_i, m in enumerate(OOS_METHODS_8):
        for c_j, (ckey, _) in enumerate(hm_cols):
            d = report["exp_c_5fold_oos"][ckey][m]
            mat[r_i, c_j] = d["unseen_rbf_roc_2d"]
            annot[r_i, c_j] = f"RBF {d['unseen_rbf_roc_2d']:.3f}\nF={d['unseen_fisher_2d']:.3f}"
    sns.heatmap(
        mat,
        annot=annot,
        fmt="",
        cmap="YlOrRd",
        xticklabels=[lbl for _, lbl in hm_cols],
        yticklabels=OOS_METHODS_8,
        cbar_kws={"label": "Unseen 5-Fold 2D RBF-SVM ROC-AUC"},
        ax=ax,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.8, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=8.6, fontweight="bold")
    ax.set_title("D. Strict 5-Fold Out-of-Sample Cross-Dataset Generalization Heatmap", fontweight="bold", fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig3.savefig(OUT_DIR / "3_out_of_sample_and_tsne_analysis.png", dpi=180)
    plt.close(fig3)

    with open(OUT_DIR / "manifold_comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "manifold_2d_coords.npz", **saved_coords)
    print(f"[DONE] Saved 9-method comparison report, 2D coordinates, and 3 figures to {OUT_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
