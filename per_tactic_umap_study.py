"""
Comprehensive 11-Tactic UMAP Manifold Study (`per_tactic_umap_study.py`).

Applies UMAP thoroughly to all 11 No-Blitz tactic cohorts (N=2,492):
  - 3 Offense : 3x1_Trips, 2x2_Balanced, Condensed_Bunch
  - 4 Defense : 1High_Press (Cov1/P3), 1High_Off (Cov3), 2High_Press (Cov2), 2High_Off (Cov4/T2)
  - 4 Matchups: 3x1×1-High, 3x1×2-High, 2x2×1-High, 2x2×2-High

Compares BOTH trained architectures:
  - Proposed Semantic SA-TDGFormer (8ch tactical + 4ch dynamic edges, 32d)
  - Original SA-TDGFormer (raw x,y,s, AGCN+TDCN 256d + ST-Transformer 256d, Direct D=512)
across:
  1. Stage Ablation: Raw Direct UMAP vs Raw+TULCA+UMAP vs Pre-TULCA SSL Direct UMAP
                     vs Post-TULCA UMAP (Global / Scratch / Warm-Start)
  2. Distance Metric on TULCA Core Z: cosine (min_dist=0.25) vs euclidean (min_dist=0.20)
  3. Strict Leak-Free 5-Fold Out-of-Sample UMAP: UMAP.fit(F_tr) -> transform(F_te)
  4. Bug Fix: True positive-centered Breakdown kNN-15 Purity & Lift:
       bd_purity = y[neigh[y == 1, 1:]].mean(), bd_lift = bd_purity / y.mean()

Zero neural retraining needed: reuses the 44 per-tactic + 2 global .pt checkpoints on GPU.
Patches `models/{tid}/{summary.json,tulca_bundle.npz}`, `models_semantic/{tid}/{summary.json,tulca_bundle.npz}`,
master reports, and `multi_metrics_11tactics.json`.
Saves full report and 3 publication-grade PNG figures in `outputs/per_tactic_studio/umap_study/`.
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
from scipy.stats import gaussian_kde
import tensorly as tl
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import umap

from noblitz_comprehensive_experiments import prepare_graph_tensors
from same_tactic_deep_retrain_study import (
    extract_4d,
    get_device,
    make_model as make_sem_model,
)
from same_tactic_orig_satdgformer_study import (
    extract_orig_4d_and_flat,
    make_orig_model,
)
from train_per_tactic_tulca_studio import (
    define_tactics,
    fit_tulca_weighted,
    orient_and_norm_2d,
    standardize_mode0_stats,
)
from tulca_analysis import compute_fisher_ratio_2d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"

PREV_SEM_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_deep_retrain/checkpoints/global_noblitz_ssl.pt"
PREV_ORIG_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_orig_satdgformer/checkpoints/orig_global_noblitz_ssl.pt"

STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
ORIG_CKPT_DIR = STUDIO_DIR / "checkpoints"
ORIG_MODELS_DIR = STUDIO_DIR / "models"
SEM_CKPT_DIR = STUDIO_DIR / "checkpoints_semantic"
SEM_MODELS_DIR = STUDIO_DIR / "models_semantic"
MULTI_METRICS_PATH = STUDIO_DIR / "multi_metrics_11tactics.json"

UMAP_DIR = STUDIO_DIR / "umap_study"

NEW_UMAP_METRICS = [
    {
        "key": "oof_umap_rbf_roc",
        "axis": "Axis IV: 潜在幾何・忠実度",
        "name": "未知UMAP 2D 非線形ROC (5-Fold)",
        "symbol": "AUC_UMAP",
        "formula": "RBF-SVM(UMAP.fit(tr).transform(te))",
        "range": "[0, 1]",
        "higher_is_better": True,
        "is_new": True,
        "desc": "学習側だけでfitしたTULCA+UMAP空間に未知テストプレーを射影した際の非線形識別力（リークゼロ）。",
    },
    {
        "key": "umap_bd_knn15_lift",
        "axis": "Axis IV: 潜在幾何・忠実度",
        "name": "UMAP 崩壊近傍濃縮度 (k=15)",
        "symbol": "Lift_kNN15",
        "formula": "E[y_j | j∈N_15(i), y_i=1] / π",
        "range": "[0, 1/π]",
        "higher_is_better": True,
        "is_new": True,
        "desc": "守備崩壊プレーのUMAP近傍15点のうち実際に崩壊が何倍密集しているか（正例中心定義）。1.0x=ランダム。",
    },
    {
        "key": "unseen_umap_fisher",
        "axis": "Axis IV: 潜在幾何・忠実度",
        "name": "未知UMAP 2D Fisher比 (5-Fold)",
        "symbol": "F_UMAP",
        "formula": "||μ_1^te - μ_0^te||² / (tr(Σ_1^te) + tr(Σ_0^te))",
        "range": "[0, ∞)",
        "higher_is_better": True,
        "is_new": True,
        "desc": "学習UMAP多様体へ射影された未知テストプレーの2Dクラス分離度。",
    },
]


def safe_umap_fit(
    F_tr: np.ndarray,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    seed: int = 42,
) -> umap.UMAP:
    n_nb = max(5, min(n_neighbors, len(F_tr) - 2))
    for init_mode in ("spectral", "pca", "random"):
        try:
            um = umap.UMAP(
                n_components=2,
                n_neighbors=n_nb,
                min_dist=min_dist,
                metric=metric,
                init=init_mode,
                random_state=seed,
                transform_seed=seed,
            )
            um.fit(F_tr.astype(np.float32, copy=False))
            return um
        except Exception:
            continue
    raise RuntimeError(f"UMAP fit failed for shape={F_tr.shape}, metric={metric}")


def safe_umap_transform(um: umap.UMAP, F_te: np.ndarray) -> np.ndarray:
    pts = um.transform(F_te.astype(np.float32, copy=False))
    if not np.all(np.isfinite(pts)):
        # Replace any rare NaN/Inf with training centroid
        med = np.nanmedian(um.embedding_, axis=0)
        bad = ~np.all(np.isfinite(pts), axis=1)
        pts[bad] = med
    return pts.astype(np.float32)


def prep_pre_tulca_features(X_tr: np.ndarray, X_te: Optional[np.ndarray] = None, max_pca: int = 64, seed: int = 42):
    X_tr_s, X_te_s, _, _ = standardize_mode0_stats(X_tr.astype(np.float32), None if X_te is None else X_te.astype(np.float32))
    F_tr = X_tr_s.reshape(len(X_tr_s), -1).astype(np.float32)
    F_te = None if X_te_s is None else X_te_s.reshape(len(X_te_s), -1).astype(np.float32)
    if F_tr.shape[1] > max_pca:
        n_c = min(max_pca, len(F_tr) - 2, F_tr.shape[1])
        pca = PCA(n_components=n_c, random_state=seed)
        F_tr = pca.fit_transform(F_tr).astype(np.float32)
        if F_te is not None:
            F_te = pca.transform(F_te).astype(np.float32)
    return F_tr, F_te


def eval_2d_metrics_fixed(
    pts: np.ndarray,
    y: np.ndarray,
    F_ref: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, float]:
    pts_f = np.asarray(pts, dtype=np.float64)
    fisher = float(compute_fisher_ratio_2d(pts_f, y))

    # Linear 2D separability
    clf_lin = LogisticRegression(max_iter=500, class_weight="balanced").fit(pts_f, y)
    roc_lin = float(roc_auc_score(y, clf_lin.predict_proba(pts_f)[:, 1]))

    # Nonlinear RBF 2D cluster separability
    try:
        clf_rbf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed)
        clf_rbf.fit(pts_f, y)
        roc_rbf = float(roc_auc_score(y, clf_rbf.predict_proba(pts_f)[:, 1]))
    except Exception:
        roc_rbf = roc_lin

    # Positive-centered Breakdown kNN-15 Purity & Lift (BUG FIX!)
    k = min(15, max(5, len(y) // 15))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pts_f)
    _, neigh = nn.kneighbors(pts_f)
    pos_mask = y == 1
    if pos_mask.any():
        bd_purity = float(y[neigh[pos_mask, 1:]].mean())
    else:
        bd_purity = 0.0
    base = float(y.mean()) + 1e-9
    bd_lift = bd_purity / base

    out = {
        "fisher_2d": round(fisher, 4),
        "roc_2d": round(roc_lin, 4),
        "rbf_roc_2d": round(roc_rbf, 4),
        "knn15_k": int(k),
        "knn15_purity": round(bd_purity, 4),
        "knn15_lift": round(bd_lift, 3),
    }
    if F_ref is not None:
        k_tr = min(15, max(5, len(y) // 10))
        try:
            tw = float(trustworthiness(F_ref.astype(np.float64), pts_f, n_neighbors=k_tr))
        except Exception:
            tw = 0.0
        out["trustworthiness_k15"] = round(tw, 4)
    return out


def eval_cv5_oof_umap(
    X_4d: np.ndarray,
    y: np.ndarray,
    mode: str,  # "pre_tulca" | "tulca_cosine" | "tulca_euclidean"
    core_max: int = 4,
    seed: int = 42,
    return_fold0: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict]]:
    """
    Strict leak-free 5-Fold Out-of-Sample UMAP:
      - pre_tulca: Standardize + PCA(<=64) + UMAP.fit(F_tr) -> transform(F_te) (ZERO labels used)
      - tulca_*:   Standardize + 4D TULCA.fit(X_tr, y_tr) + UMAP.fit(F_tr) -> transform(F_te)
    """
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lin = np.zeros(N, dtype=np.float64)
    oof_rbf = np.zeros(N, dtype=np.float64)
    fishers: List[float] = []
    bd_lifts: List[float] = []
    bd_purities: List[float] = []
    trusts: List[float] = []
    fold0_payload = None

    Xf = np.asarray(X_4d, dtype=np.float32)

    for fi, (tr, te) in enumerate(skf.split(np.zeros(N), y)):
        n_nb_tr = min(18, max(6, len(tr) // 10))
        if mode == "pre_tulca":
            F_tr, F_te = prep_pre_tulca_features(Xf[tr], Xf[te], max_pca=64, seed=seed + fi)
            metric, min_dist = "cosine", 0.25
        elif mode == "tulca_cosine":
            X_tr_s, X_te_s, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
            tm = fit_tulca_weighted(X_tr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
            F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0).astype(np.float32)
            F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0).astype(np.float32)
            metric, min_dist = "cosine", 0.25
        elif mode == "tulca_euclidean":
            X_tr_s, X_te_s, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
            tm = fit_tulca_weighted(X_tr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
            F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0).astype(np.float32)
            F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0).astype(np.float32)
            metric, min_dist = "euclidean", 0.20
        else:
            raise ValueError(f"Unknown mode: {mode}")

        um = safe_umap_fit(F_tr, n_neighbors=n_nb_tr, min_dist=min_dist, metric=metric, seed=seed + fi)
        pts_tr = um.embedding_.astype(np.float32)
        pts_te = safe_umap_transform(um, F_te)

        # Standardize 2D coordinates using TRAIN stats only
        mu2 = pts_tr.mean(axis=0, keepdims=True)
        sd2 = pts_tr.std(axis=0, keepdims=True) + 1e-8
        pts_tr_n = (pts_tr - mu2) / sd2
        pts_te_n = (pts_te - mu2) / sd2

        # Orient consistently using train centroids for display
        if (y[tr] == 1).any() and (y[tr] == 0).any():
            if pts_tr_n[y[tr] == 1, 0].mean() < pts_tr_n[y[tr] == 0, 0].mean():
                pts_tr_n[:, 0] *= -1.0
                pts_te_n[:, 0] *= -1.0
            if pts_tr_n[y[tr] == 1, 1].mean() < pts_tr_n[y[tr] == 0, 1].mean():
                pts_tr_n[:, 1] *= -1.0
                pts_te_n[:, 1] *= -1.0

        fishers.append(float(compute_fisher_ratio_2d(pts_te_n, y[te])))

        clf_lin = LogisticRegression(max_iter=500, class_weight="balanced").fit(pts_tr_n, y[tr])
        oof_lin[te] = clf_lin.predict_proba(pts_te_n)[:, 1]

        try:
            clf_rbf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed + fi)
            clf_rbf.fit(pts_tr_n, y[tr])
            oof_rbf[te] = clf_rbf.predict_proba(pts_te_n)[:, 1]
        except Exception:
            oof_rbf[te] = oof_lin[te]

        # Leak-free Breakdown kNN-15 Lift: neighbors drawn strictly from TRAIN points
        k_nn = min(15, max(5, len(tr) // 15))
        nn = NearestNeighbors(n_neighbors=k_nn).fit(pts_tr_n)
        pos_te = y[te] == 1
        if pos_te.any():
            _, neigh = nn.kneighbors(pts_te_n[pos_te])
            pur = float(y[tr][neigh].mean())
            base_tr = float(y[tr].mean()) + 1e-9
            bd_purities.append(pur)
            bd_lifts.append(pur / base_tr)

        try:
            k_trw = min(15, max(5, len(te) // 8))
            trusts.append(float(trustworthiness(F_te.astype(np.float64), pts_te_n.astype(np.float64), n_neighbors=k_trw)))
        except Exception:
            pass

        if return_fold0 and fi == 0:
            fold0_payload = {
                "pts_tr": pts_tr_n.tolist(),
                "y_tr": y[tr].astype(int).tolist(),
                "pts_te": pts_te_n.tolist(),
                "y_te": y[te].astype(int).tolist(),
                "fold_fisher": round(fishers[-1], 4),
                "fold_bd_lift": round(bd_lifts[-1], 3) if bd_lifts else 1.0,
            }

    stats = {
        "oof_umap_lin_roc": round(float(roc_auc_score(y, oof_lin)), 4),
        "oof_umap_rbf_roc": round(float(roc_auc_score(y, oof_rbf)), 4),
        "unseen_umap_fisher": round(float(np.mean(fishers)), 4),
        "unseen_umap_fisher_std": round(float(np.std(fishers)), 4),
        "unseen_bd_knn15_purity": round(float(np.mean(bd_purities)) if bd_purities else 0.0, 4),
        "unseen_bd_knn15_lift": round(float(np.mean(bd_lifts)) if bd_lifts else 1.0, 3),
        "unseen_trustworthiness_k15": round(float(np.mean(trusts)) if trusts else 0.0, 4),
    }
    return stats, fold0_payload


def compute_full_umap_suite(
    X_4d: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
    N = len(y)
    n_nb = min(20, max(8, N // 8))

    # 1. Pre-TULCA Direct UMAP (no TULCA labels)
    F_pre, _ = prep_pre_tulca_features(X_4d, None, max_pca=64, seed=seed)
    um_pre = safe_umap_fit(F_pre, n_neighbors=n_nb, min_dist=0.25, metric="cosine", seed=seed)
    pts_pre = orient_and_norm_2d(um_pre.embedding_, y)
    met_pre = eval_2d_metrics_fixed(pts_pre, y, F_ref=F_pre, seed=seed)

    # 2. Post-TULCA UMAP (cosine & euclidean)
    X_std, _, _, _ = standardize_mode0_stats(X_4d.astype(np.float32))
    tm_disc = fit_tulca_weighted(X_std, y, (0.0, 0.0), (1.0, 1.0), core_max=4)
    F_core = tl.unfold(tm_disc.transform(X_std.astype(np.float64)), 0).astype(np.float32)

    um_cos = safe_umap_fit(F_core, n_neighbors=n_nb, min_dist=0.25, metric="cosine", seed=seed)
    pts_cos = orient_and_norm_2d(um_cos.embedding_, y)
    met_cos = eval_2d_metrics_fixed(pts_cos, y, F_ref=F_core, seed=seed)

    um_euc = safe_umap_fit(F_core, n_neighbors=n_nb, min_dist=0.20, metric="euclidean", seed=seed)
    pts_euc = orient_and_norm_2d(um_euc.embedding_, y)
    met_euc = eval_2d_metrics_fixed(pts_euc, y, F_ref=F_core, seed=seed)

    coords = {
        "pre_umap": pts_pre,
        "disc_umap": pts_cos,
        "disc_umap_euc": pts_euc,
    }
    mets = {
        "pre_umap": met_pre,
        "umap": met_cos,
        "umap_euc": met_euc,
    }
    return coords, mets


def patch_existing_bundle_and_summary(
    npz_path: Path,
    sum_path: Path,
    new_coords_by_var: Dict[str, Dict[str, np.ndarray]],
    new_mets_by_var: Dict[str, Dict[str, Dict]],
    cv_oof_by_var: Dict[str, Dict[str, Dict]],
) -> Dict:
    bz = np.load(npz_path)
    save_dict = {k: bz[k] for k in bz.files}
    y = save_dict["y_bd"].astype(np.int64)
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    for mk in ("scratch", "warmstart", "global", "raw"):
        # Recompute corrected positive-centered kNN-15 for existing projections (pca, cp, tsne, cont_pca, cont_umap)
        ms = summary["models"][mk]
        for pk in ("pca", "cp", "tsne"):
            arr_k = f"{mk}_disc_{pk}"
            if arr_k in save_dict:
                fixed = eval_2d_metrics_fixed(save_dict[arr_k], y)
                ms["full_disc_2d"][pk] = {**ms["full_disc_2d"].get(pk, {}), **fixed}
        for pk in ("pca", "umap"):
            arr_k = f"{mk}_cont_{pk}"
            if arr_k in save_dict:
                fixed = eval_2d_metrics_fixed(save_dict[arr_k], y)
                ms["full_cont_2d"][pk] = {**ms["full_cont_2d"].get(pk, {}), **fixed}

        # Write new pre_umap, umap (cosine), umap_euc coordinates & metrics
        for ak, arr in new_coords_by_var[mk].items():
            save_dict[f"{mk}_{ak}"] = arr.astype(np.float32)

        ms["full_disc_2d"]["pre_umap"] = new_mets_by_var[mk]["pre_umap"]
        # Preserve prior trustworthiness if computed on exact same F_core, else use fresh
        ms["full_disc_2d"]["umap"] = new_mets_by_var[mk]["umap"]
        ms["full_disc_2d"]["umap_euc"] = new_mets_by_var[mk]["umap_euc"]
        ms["cv5_oof_umap"] = cv_oof_by_var[mk]

    np.savez_compressed(npz_path, **save_dict)
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def draw_umap_scatter_panel(
    ax: plt.Axes,
    pts: np.ndarray,
    y: np.ndarray,
    title: str,
    subtitle: str,
    show_kde: bool = True,
) -> None:
    p0 = pts[y == 0]
    p1 = pts[y == 1]

    # Subtle KDE contour for Breakdown density hotspot
    if show_kde and len(p1) >= 12:
        try:
            xmin, xmax = pts[:, 0].min() - 0.6, pts[:, 0].max() + 0.6
            ymin, ymax = pts[:, 1].min() - 0.6, pts[:, 1].max() + 0.6
            xx, yy = np.mgrid[xmin:xmax:70j, ymin:ymax:70j]
            grid = np.vstack([xx.ravel(), yy.ravel()])
            kde1 = gaussian_kde(p1.T, bw_method=0.65)
            zz = np.reshape(kde1(grid).T, xx.shape)
            levels = np.quantile(zz[zz > zz.max() * 0.15], [0.25, 0.55, 0.82]) if np.any(zz > 0) else 3
            ax.contourf(xx, yy, zz, levels=np.unique(levels), cmap="Reds", alpha=0.18, zorder=1)
            ax.contour(xx, yy, zz, levels=np.unique(levels), colors=["#dc2626"], linewidths=0.6, alpha=0.45, zorder=2)
        except Exception:
            pass

    ax.scatter(p0[:, 0], p0[:, 1], c="#38bdf8", s=16, alpha=0.46, marker="o", linewidths=0, zorder=3, label="Normal Stop")
    ax.scatter(p1[:, 0], p1[:, 1], c="#ef4444", s=34, alpha=0.88, marker="^", edgecolors="white", linewidths=0.35, zorder=4, label="Breakdown")

    # Class centroids & connecting line
    if len(p0) > 0 and len(p1) > 0:
        c0 = p0.mean(axis=0)
        c1 = p1.mean(axis=0)
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], ls="--", lw=1.2, color="#111827", alpha=0.75, zorder=5)
        ax.scatter([c0[0]], [c0[1]], c="#0284c7", s=85, marker="o", edgecolors="white", linewidths=1.3, zorder=6)
        ax.scatter([c1[0]], [c1[1]], c="#b91c1c", s=115, marker="*", edgecolors="white", linewidths=0.9, zorder=7)

    ax.set_title(f"{title}\n{subtitle}", fontsize=8.4, fontweight="bold", pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")
        sp.set_linewidth(0.8)


def best_variant_for_arch(summary: Dict, prefer_metric: str = "oof_umap_rbf_roc") -> Tuple[str, str]:
    """Return (variant_key, metric_key) with highest 5-Fold unseen UMAP RBF-ROC."""
    best = ("scratch", "umap", -1.0)
    for vk in ("global", "scratch", "warmstart"):
        cv = summary["models"][vk]["cv5_oof_umap"]
        for mk_cv, mk_full in (("tulca_cosine", "umap"), ("tulca_euclidean", "umap_euc")):
            val = cv[mk_cv][prefer_metric]
            if val > best[2]:
                best = (vk, mk_full, val)
    return best[0], best[1]


def generate_umap_figures(
    tactics: List[Dict],
    report: Dict,
    orig_summaries: Dict[str, Dict],
    sem_summaries: Dict[str, Dict],
    fold0_showcase: Dict,
) -> List[Dict]:
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    # ---------------- FIG 1: 6 Tactics x 5-Stage UMAP Ablation ----------------
    show_tids = [
        "off_3x1_Trips",
        "off_2x2_Balanced",
        "def_1High_Press",
        "def_2High_Off",
        "match_3x1_x_2High",
        "match_2x2_x_2High",
    ]
    tid_to_label = {t["id"]: t["short_label"] for t in tactics}
    tid_to_group = {t["id"]: t["group"].upper() for t in tactics}

    fig, axes = plt.subplots(len(show_tids), 5, figsize=(21.5, 22.0))
    fig.suptitle(
        "UMAP Stage-by-Stage Ablation Across 6 Representative No-Blitz Tactics\n"
        "Blue Circles = Normal Stop | Red Triangles = Breakdown | Contours = Breakdown KDE Density | ★/● = Class Centroids",
        fontsize=14.2, fontweight="bold", y=0.985,
    )
    col_headers = [
        "1. Raw (x,y,s) Direct UMAP\n(No SSL, No TULCA)",
        "2. Raw (x,y,s) + 4D TULCA\n+ UMAP (Cosine)",
        "3. Pre-TULCA SSL UMAP\n(Orig D=512, No TULCA)",
        "4. Proposed Semantic (32d)\n+ 4D TULCA + UMAP (Best)",
        "5. Original SA-TDGFormer (D=512)\n+ 4D TULCA + UMAP (Best)",
    ]

    for r, tid in enumerate(show_tids):
        bo = np.load(ORIG_MODELS_DIR / tid / "tulca_bundle.npz")
        bs = np.load(SEM_MODELS_DIR / tid / "tulca_bundle.npz")
        y = bo["y_bd"].astype(np.int64)
        so = orig_summaries[tid]
        ss = sem_summaries[tid]

        svk, smk = best_variant_for_arch(ss)
        ovk, omk = best_variant_for_arch(so)
        s_cvk = "tulca_cosine" if smk == "umap" else "tulca_euclidean"
        o_cvk = "tulca_cosine" if omk == "umap" else "tulca_euclidean"
        s_ak = "disc_umap" if smk == "umap" else "disc_umap_euc"
        o_ak = "disc_umap" if omk == "umap" else "disc_umap_euc"

        panels = [
            (
                bo["raw_pre_umap"],
                ss["models"]["raw"]["full_disc_2d"]["pre_umap"],
                ss["models"]["raw"]["cv5_oof_umap"]["pre_tulca"]["oof_umap_rbf_roc"],
                "Raw Direct",
            ),
            (
                bo["raw_disc_umap"],
                ss["models"]["raw"]["full_disc_2d"]["umap"],
                ss["models"]["raw"]["cv5_oof_umap"]["tulca_cosine"]["oof_umap_rbf_roc"],
                "Raw+TULCA",
            ),
            (
                bo[f"{ovk}_pre_umap"],
                so["models"][ovk]["full_disc_2d"]["pre_umap"],
                so["models"][ovk]["cv5_oof_umap"]["pre_tulca"]["oof_umap_rbf_roc"],
                f"Orig {ovk[:4]} Pre",
            ),
            (
                bs[f"{svk}_{s_ak}"],
                ss["models"][svk]["full_disc_2d"][smk],
                ss["models"][svk]["cv5_oof_umap"][s_cvk]["oof_umap_rbf_roc"],
                f"Sem {svk[:4]} ({'euc' if smk=='umap_euc' else 'cos'})",
            ),
            (
                bo[f"{ovk}_{o_ak}"],
                so["models"][ovk]["full_disc_2d"][omk],
                so["models"][ovk]["cv5_oof_umap"][o_cvk]["oof_umap_rbf_roc"],
                f"Orig {ovk[:4]} ({'euc' if omk=='umap_euc' else 'cos'})",
            ),
        ]

        for c, (pts, met, oof_roc, tag) in enumerate(panels):
            ax = axes[r, c]
            sub = f"F={met['fisher_2d']:.2f} | BD-Lift={met['knn15_lift']:.2f}x | OOF={oof_roc:.3f}"
            draw_umap_scatter_panel(ax, pts, y, tag, sub, show_kde=True)
            if c == 0:
                ax.set_ylabel(
                    f"[{tid_to_group[tid]}]\n{tid_to_label[tid]}\n(N={len(y)}, BD={int(y.sum())})",
                    fontsize=9.2, fontweight="bold", labelpad=8,
                )
            if r == 0:
                ax.text(
                    0.5, 1.24, col_headers[c], transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#0f172a",
                )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.905, bottom=0.025, wspace=0.14, hspace=0.29)
    p1 = UMAP_DIR / "umap_fig1_stage_ablation_6tactics.png"
    fig.savefig(p1, dpi=240)
    plt.close(fig)

    # ---------------- FIG 2: Complete 11-Tactic Dual-Architecture UMAP Atlas ----------------
    fig, axes = plt.subplots(len(tactics), 4, figsize=(18.5, 29.0))
    fig.suptitle(
        "Complete 11-Tactic Post-TULCA UMAP Atlas: Semantic SA-TDGFormer (32d) vs Original SA-TDGFormer (Direct D=512)\n"
        "Showing 2D Fisher (F), Positive-Centered Breakdown kNN-15 Lift, and Local Trustworthiness (T_15) — Best Distance Metric per Panel",
        fontsize=13.5, fontweight="bold", y=0.990,
    )
    col_lbls_2 = [
        "Semantic (32d) — Scratch",
        "Semantic (32d) — Warm-Start",
        "Original (D=512) — Scratch",
        "Original (D=512) — Warm-Start",
    ]
    for r, td in enumerate(tactics):
        tid = td["id"]
        bo = np.load(ORIG_MODELS_DIR / tid / "tulca_bundle.npz")
        bs = np.load(SEM_MODELS_DIR / tid / "tulca_bundle.npz")
        y = bo["y_bd"].astype(np.int64)
        so = orig_summaries[tid]
        ss = sem_summaries[tid]

        specs = [
            ("sem", bs, ss, "scratch"),
            ("sem", bs, ss, "warmstart"),
            ("orig", bo, so, "scratch"),
            ("orig", bo, so, "warmstart"),
        ]
        for c, (arch, bz, sm, vk) in enumerate(specs):
            ax = axes[r, c]
            mc = sm["models"][vk]["full_disc_2d"]["umap"]
            me = sm["models"][vk]["full_disc_2d"]["umap_euc"]
            use_euc = me["fisher_2d"] > mc["fisher_2d"]
            met = me if use_euc else mc
            pts = bz[f"{vk}_disc_umap_euc" if use_euc else f"{vk}_disc_umap"]
            m_tag = "euc" if use_euc else "cos"
            sub = f"F={met['fisher_2d']:.2f} | Lift={met['knn15_lift']:.2f}x | T15={met['trustworthiness_k15']:.2f}"
            draw_umap_scatter_panel(ax, pts, y, f"{m_tag.upper()} UMAP", sub, show_kde=True)
            if c == 0:
                ax.set_ylabel(
                    f"[{td['group'][:3].upper()}] {td['short_label']}\nN={len(y)} ({int(y.sum())} BD)",
                    fontsize=8.3, fontweight="bold", labelpad=6,
                )
            if r == 0:
                ax.text(
                    0.5, 1.24, col_lbls_2[c], transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#0f172a",
                )

    fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.015, wspace=0.14, hspace=0.33)
    p2 = UMAP_DIR / "umap_fig2_all11_tactics_dual_arch_atlas.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)

    # ---------------- FIG 3: Strict 5-Fold Out-of-Sample UMAP Benchmark (2x2) ----------------
    fig, axes = plt.subplots(2, 2, figsize=(20.5, 12.2))
    fig.suptitle(
        "Strict Leak-Free 5-Fold Out-of-Sample UMAP Evaluation (UMAP.fit(Train) -> transform(Unseen Test)) Across All 11 Tactics",
        fontsize=14.0, fontweight="bold", y=0.975,
    )

    tids = [t["id"] for t in tactics]
    short_lbls = [t["short_label"] for t in tactics]
    x = np.arange(len(tids))
    pt_rep = report["per_tactic"]

    # Panel (A): 5-Fold Unseen UMAP 2D RBF-ROC
    ax = axes[0, 0]
    bw = 0.16
    raw_pre = [pt_rep[t]["raw"]["pre_tulca"]["oof_umap_rbf_roc"] for t in tids]
    raw_tul = [pt_rep[t]["raw"]["tulca_cosine"]["oof_umap_rbf_roc"] for t in tids]
    orig_pre = [max(pt_rep[t][f"orig_{v}"]["pre_tulca"]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart")) for t in tids]
    sem_best = [max(pt_rep[t][f"sem_{v}"][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]
    orig_best = [max(pt_rep[t][f"orig_{v}"][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]

    ax.bar(x - 2 * bw, raw_pre, bw, label=f"Raw Direct UMAP (μ={np.mean(raw_pre):.3f})", color="#94a3b8")
    ax.bar(x - bw, raw_tul, bw, label=f"Raw + TULCA + UMAP (μ={np.mean(raw_tul):.3f})", color="#64748b")
    ax.bar(x, orig_pre, bw, label=f"Pre-TULCA SSL UMAP (μ={np.mean(orig_pre):.3f})", color="#f59e0b")
    ax.bar(x + bw, sem_best, bw, label=f"Semantic(32d)+TULCA+UMAP (μ={np.mean(sem_best):.3f})", color="#0284c7")
    ax.bar(x + 2 * bw, orig_best, bw, label=f"Orig(D512)+TULCA+UMAP (μ={np.mean(orig_best):.3f})", color="#10b981")
    ax.axhline(0.50, ls="--", color="#dc2626", lw=1.0, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0.42, 0.80)
    ax.set_ylabel("5-Fold Unseen UMAP 2D RBF-ROC", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) Out-of-Sample UMAP 2D Nonlinear ROC-AUC (Leak-Free)", fontsize=11.0, fontweight="bold")
    ax.legend(fontsize=7.9, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel (B): Unseen Test Breakdown kNN-15 Neighborhood Lift (Train Neighbors Only!)
    ax = axes[0, 1]
    bw2 = 0.20
    l_raw = [pt_rep[t]["raw"]["pre_tulca"]["unseen_bd_knn15_lift"] for t in tids]
    l_pre = [max(pt_rep[t][f"orig_{v}"]["pre_tulca"]["unseen_bd_knn15_lift"] for v in ("global", "scratch", "warmstart")) for t in tids]
    l_sem = [max(pt_rep[t][f"sem_{v}"][m]["unseen_bd_knn15_lift"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]
    l_ori = [max(pt_rep[t][f"orig_{v}"][m]["unseen_bd_knn15_lift"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]

    ax.bar(x - 1.5 * bw2, l_raw, bw2, label=f"Raw Direct UMAP (μ={np.mean(l_raw):.2f}x)", color="#94a3b8")
    ax.bar(x - 0.5 * bw2, l_pre, bw2, label=f"Pre-TULCA SSL UMAP (μ={np.mean(l_pre):.2f}x)", color="#f59e0b")
    ax.bar(x + 0.5 * bw2, l_sem, bw2, label=f"Semantic+TULCA+UMAP (μ={np.mean(l_sem):.2f}x)", color="#0284c7")
    ax.bar(x + 1.5 * bw2, l_ori, bw2, label=f"Orig D512+TULCA+UMAP (μ={np.mean(l_ori):.2f}x)", color="#10b981")
    ax.axhline(1.0, ls="--", color="#dc2626", lw=1.1, alpha=0.8, label="Random (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Unseen Test BD kNN-15 Lift (Train Neighbors)", fontsize=9.8, fontweight="bold")
    ax.set_title("(B) Positive-Centered Breakdown Neighborhood Lift (Unseen Test Plays)", fontsize=11.0, fontweight="bold")
    ax.legend(fontsize=7.9, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel (C): Cosine vs Euclidean Distance Metric on Post-TULCA UMAP (All 11 Tactics)
    ax = axes[1, 0]
    bw3 = 0.20
    s_cos_f = [np.mean([sem_summaries[t]["models"][v]["full_disc_2d"]["umap"]["fisher_2d"] for v in ("global", "scratch", "warmstart")]) for t in tids]
    s_euc_f = [np.mean([sem_summaries[t]["models"][v]["full_disc_2d"]["umap_euc"]["fisher_2d"] for v in ("global", "scratch", "warmstart")]) for t in tids]
    o_cos_f = [np.mean([orig_summaries[t]["models"][v]["full_disc_2d"]["umap"]["fisher_2d"] for v in ("global", "scratch", "warmstart")]) for t in tids]
    o_euc_f = [np.mean([orig_summaries[t]["models"][v]["full_disc_2d"]["umap_euc"]["fisher_2d"] for v in ("global", "scratch", "warmstart")]) for t in tids]

    ax.bar(x - 1.5 * bw3, s_cos_f, bw3, label=f"Sem Cosine (μ={np.mean(s_cos_f):.3f})", color="#38bdf8")
    ax.bar(x - 0.5 * bw3, s_euc_f, bw3, label=f"Sem Euclidean (μ={np.mean(s_euc_f):.3f})", color="#0369a1")
    ax.bar(x + 0.5 * bw3, o_cos_f, bw3, label=f"Orig Cosine (μ={np.mean(o_cos_f):.3f})", color="#34d399")
    ax.bar(x + 1.5 * bw3, o_euc_f, bw3, label=f"Orig Euclidean (μ={np.mean(o_euc_f):.3f})", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Full-Cohort 2D Fisher Ratio", fontsize=9.8, fontweight="bold")
    ax.set_title("(C) TULCA Core Distance Metric: Cosine vs Euclidean UMAP", fontsize=11.0, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel (D): Genuine Out-of-Sample Fold-0 Overlay Showcase (def_2High_Off)
    ax = axes[1, 1]
    sc = fold0_showcase["def_2High_Off"]
    ptr = np.asarray(sc["pts_tr"], dtype=np.float32)
    ytr = np.asarray(sc["y_tr"], dtype=np.int64)
    pte = np.asarray(sc["pts_te"], dtype=np.float32)
    yte = np.asarray(sc["y_te"], dtype=np.int64)

    # KDE background from TRAIN breakdowns only
    p1_tr = ptr[ytr == 1]
    if len(p1_tr) >= 10:
        xmin, xmax = min(ptr[:, 0].min(), pte[:, 0].min()) - 0.5, max(ptr[:, 0].max(), pte[:, 0].max()) + 0.5
        ymin, ymax = min(ptr[:, 1].min(), pte[:, 1].min()) - 0.5, max(ptr[:, 1].max(), pte[:, 1].max()) + 0.5
        xx, yy = np.mgrid[xmin:xmax:70j, ymin:ymax:70j]
        zz = np.reshape(gaussian_kde(p1_tr.T, bw_method=0.65)(np.vstack([xx.ravel(), yy.ravel()])).T, xx.shape)
        lv = np.quantile(zz[zz > zz.max() * 0.12], [0.25, 0.55, 0.85])
        ax.contourf(xx, yy, zz, levels=np.unique(lv), cmap="Reds", alpha=0.16, zorder=1)

    ax.scatter(ptr[ytr == 0, 0], ptr[ytr == 0, 1], c="#7dd3fc", s=18, alpha=0.28, label="Train Normal", zorder=2)
    ax.scatter(ptr[ytr == 1, 0], ptr[ytr == 1, 1], c="#fca5a5", s=26, alpha=0.38, marker="^", label="Train BD", zorder=3)
    ax.scatter(pte[yte == 0, 0], pte[yte == 0, 1], c="#0284c7", s=46, alpha=0.92, edgecolors="white", lw=0.7, label="Unseen Test Normal", zorder=5)
    ax.scatter(pte[yte == 1, 0], pte[yte == 1, 1], c="#dc2626", s=85, alpha=0.98, marker="^", edgecolors="black", lw=0.9, label="Unseen Test BD", zorder=6)
    ax.set_xlabel("Train-Fit UMAP Dimension 1", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Train-Fit UMAP Dimension 2", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"(D) Leak-Free Fold-0 Projection: 2H-Off ({sc['arch_tag']})\n"
        f"Unseen Fisher={sc['fold_fisher']:.3f} | Unseen BD kNN-15 Lift={sc['fold_bd_lift']:.2f}x",
        fontsize=10.5, fontweight="bold",
    )
    ax.legend(fontsize=8.0, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0.015, 1, 0.935])
    p3 = UMAP_DIR / "umap_fig3_5fold_out_of_sample_umap_benchmark.png"
    fig.savefig(p3, dpi=260)
    plt.close(fig)

    return [
        {"key": "umap_fig1", "title": "UMAP 段階別アブレーション (Raw vs Pre-TULCA vs Semantic vs Original, 6戦術)", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "umap_fig2", "title": "全11戦術 Post-TULCA UMAP アトラス (Semantic 32d vs Original D=512)", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "umap_fig3", "title": "厳密5-Fold 未知UMAP汎化ベンチマーク (RBF-ROC / kNN-15 Lift / Cosine vs Euclidean)", "file": str(p3.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Comprehensive 11-Tactic UMAP Study | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    x_clean = z["data"].astype(np.float32)
    y_bd = z["is_breakdown"].astype(np.int64)
    tactics = define_tactics(z)

    b_clean = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    X_raw_all = np.transpose(b_clean["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)

    print("[1/4] Extracting Global Semantic & Original checkpoints on GPU...")
    m_sg = make_sem_model(b_clean, device)
    m_sg.load_state_dict({k: v.to(device) for k, v in torch.load(PREV_SEM_GLOBAL_CKPT, map_location="cpu", weights_only=False).items()})
    Xs_g_all = extract_4d(m_sg, b_clean["x_rel"], b_clean["e_sem"], device, use_online_gnet=False)
    del m_sg
    torch.cuda.empty_cache()

    m_og = make_orig_model(device)
    m_og.load_state_dict({k: v.to(device) for k, v in torch.load(PREV_ORIG_GLOBAL_CKPT, map_location="cpu", weights_only=False).items()})
    Xo_g_all, _ = extract_orig_4d_and_flat(m_og, x_clean, device, use_online_gnet=False, as_fp16=True)
    del m_og
    torch.cuda.empty_cache()

    report: Dict = {
        "meta": {
            "num_tactics": len(tactics),
            "dataset": str(LABELED_NPZ),
            "knn_bug_fix": "Positive-centered Breakdown neighborhood purity: y[neigh[y==1, 1:]].mean() / y.mean()",
            "oof_protocol": "5-Fold StratifiedKFold; UMAP.fit(F_tr) -> transform(F_te); TULCA fit strictly on (X_tr, y_tr)",
        },
        "tactics_order": [t["id"] for t in tactics],
        "tactic_labels": {t["id"]: t["short_label"] for t in tactics},
        "per_tactic": {},
        "macro_summary": {},
        "figures": [],
    }
    orig_summaries: Dict[str, Dict] = {}
    sem_summaries: Dict[str, Dict] = {}
    fold0_showcase: Dict[str, Dict] = {}

    print("[2/4] Running Full-Cohort & 5-Fold Out-of-Sample UMAP across all 11 tactics...")
    for ti, td in enumerate(tactics):
        t0 = time.time()
        tid = td["id"]
        idxs = td["idxs"]
        y_c = y_bd[idxs]
        print(f"\n[{ti+1:2d}/11] {tid} | N={len(idxs)}, BD={int(y_c.sum())} ({100.0*y_c.mean():.1f}%)")

        # Extract Semantic scratch/warmstart
        m_ss = make_sem_model(b_clean, device)
        m_ss.load_state_dict({k: v.to(device) for k, v in torch.load(SEM_CKPT_DIR / f"{tid}_scratch.pt", map_location="cpu", weights_only=False).items()})
        Xs_s = extract_4d(m_ss, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        del m_ss
        m_sw = make_sem_model(b_clean, device)
        m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(SEM_CKPT_DIR / f"{tid}_warmstart.pt", map_location="cpu", weights_only=False).items()})
        Xs_w = extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        del m_sw
        torch.cuda.empty_cache()

        # Extract Original scratch/warmstart
        m_os = make_orig_model(device)
        m_os.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_scratch.pt", map_location="cpu", weights_only=False).items()})
        Xo_s, _ = extract_orig_4d_and_flat(m_os, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_os
        m_ow = make_orig_model(device)
        m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_warmstart.pt", map_location="cpu", weights_only=False).items()})
        Xo_w, _ = extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_ow
        torch.cuda.empty_cache()

        # Compute Raw once (shared by both bundles)
        raw_coords, raw_mets = compute_full_umap_suite(X_raw_all[idxs], y_c, seed=42)
        raw_cv_pre, _ = eval_cv5_oof_umap(X_raw_all[idxs], y_c, mode="pre_tulca", seed=42)
        raw_cv_cos, _ = eval_cv5_oof_umap(X_raw_all[idxs], y_c, mode="tulca_cosine", seed=42)
        raw_cv_euc, _ = eval_cv5_oof_umap(X_raw_all[idxs], y_c, mode="tulca_euclidean", seed=42)
        raw_cv = {"pre_tulca": raw_cv_pre, "tulca_cosine": raw_cv_cos, "tulca_euclidean": raw_cv_euc}

        # Semantic variants
        sem_coords = {"raw": raw_coords}
        sem_mets = {"raw": raw_mets}
        sem_cv = {"raw": raw_cv}
        for vk, Xv in [("global", Xs_g_all[idxs]), ("scratch", Xs_s), ("warmstart", Xs_w)]:
            c_v, m_v = compute_full_umap_suite(Xv, y_c, seed=42)
            sem_coords[vk] = c_v
            sem_mets[vk] = m_v
            cv_pre, _ = eval_cv5_oof_umap(Xv, y_c, mode="pre_tulca", seed=42)
            cv_cos, _ = eval_cv5_oof_umap(Xv, y_c, mode="tulca_cosine", seed=42)
            cv_euc, _ = eval_cv5_oof_umap(Xv, y_c, mode="tulca_euclidean", seed=42)
            sem_cv[vk] = {"pre_tulca": cv_pre, "tulca_cosine": cv_cos, "tulca_euclidean": cv_euc}

        # Original variants
        orig_coords = {"raw": raw_coords}
        orig_mets = {"raw": raw_mets}
        orig_cv = {"raw": raw_cv}
        for vk, Xv in [("global", Xo_g_all[idxs]), ("scratch", Xo_s), ("warmstart", Xo_w)]:
            c_v, m_v = compute_full_umap_suite(Xv, y_c, seed=42)
            orig_coords[vk] = c_v
            orig_mets[vk] = m_v
            cv_pre, _ = eval_cv5_oof_umap(Xv, y_c, mode="pre_tulca", seed=42)
            want_f0 = (tid == "def_2High_Off")
            cv_cos, f0_cos = eval_cv5_oof_umap(Xv, y_c, mode="tulca_cosine", seed=42, return_fold0=want_f0)
            cv_euc, f0_euc = eval_cv5_oof_umap(Xv, y_c, mode="tulca_euclidean", seed=42, return_fold0=want_f0)
            orig_cv[vk] = {"pre_tulca": cv_pre, "tulca_cosine": cv_cos, "tulca_euclidean": cv_euc}
            if want_f0:
                for tag_m, cv_m, f0_m in [("Orig " + vk + " cos", cv_cos, f0_cos), ("Orig " + vk + " euc", cv_euc, f0_euc)]:
                    if f0_m is not None:
                        prev = fold0_showcase.get(tid, {"score": -1.0})
                        if cv_m["oof_umap_rbf_roc"] > prev["score"]:
                            fold0_showcase[tid] = {**f0_m, "arch_tag": tag_m, "score": cv_m["oof_umap_rbf_roc"]}

        # Patch existing bundles & summary.json
        sem_summaries[tid] = patch_existing_bundle_and_summary(
            SEM_MODELS_DIR / tid / "tulca_bundle.npz",
            SEM_MODELS_DIR / tid / "summary.json",
            sem_coords, sem_mets, sem_cv,
        )
        orig_summaries[tid] = patch_existing_bundle_and_summary(
            ORIG_MODELS_DIR / tid / "tulca_bundle.npz",
            ORIG_MODELS_DIR / tid / "summary.json",
            orig_coords, orig_mets, orig_cv,
        )

        # Record in unified report
        t_rep = {"raw": raw_cv}
        for vk in ("global", "scratch", "warmstart"):
            t_rep[f"sem_{vk}"] = sem_cv[vk]
            t_rep[f"orig_{vk}"] = orig_cv[vk]
        report["per_tactic"][tid] = t_rep

        # Print concise progress summary
        s_best_oof = max(sem_cv[v][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean"))
        o_best_oof = max(orig_cv[v][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean"))
        o_pre_oof = max(orig_cv[v]["pre_tulca"]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart"))
        o_best_lift = max(orig_cv[v][m]["unseen_bd_knn15_lift"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean"))
        print(
            f"  => OOF UMAP RBF-ROC: RawPre={raw_cv_pre['oof_umap_rbf_roc']:.3f} | "
            f"RawTULCA={raw_cv_cos['oof_umap_rbf_roc']:.3f} | OrigPre={o_pre_oof:.3f} | "
            f"SemBest={s_best_oof:.3f} | OrigBest={o_best_oof:.3f} (UnseenLift={o_best_lift:.2f}x) | "
            f"{time.time()-t0:.1f}s"
        )

    # Macro averages across all 11 tactics
    tids = [t["id"] for t in tactics]
    mkeys = ["raw", "sem_global", "sem_scratch", "sem_warmstart", "orig_global", "orig_scratch", "orig_warmstart"]
    for mk in mkeys:
        report["macro_summary"][mk] = {}
        for pipe in ("pre_tulca", "tulca_cosine", "tulca_euclidean"):
            stats_list = [report["per_tactic"][t][mk][pipe] for t in tids]
            report["macro_summary"][mk][pipe] = {
                k: round(float(np.mean([s[k] for s in stats_list])), 4)
                for k in stats_list[0].keys()
            }

    # Rebuild master reports with patched summaries
    for mpath, sdict in [
        (STUDIO_DIR / "master_tactic_studio_report.json", orig_summaries),
        (STUDIO_DIR / "master_semantic_studio_report.json", sem_summaries),
    ]:
        master = json.loads(mpath.read_text(encoding="utf-8"))
        master["tactics"] = [sdict[t["id"]] for t in master["tactics"]]
        mpath.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate 3 publication-grade figures
    print("\n[3/4] Generating 3 multi-panel UMAP figures...")
    figs = generate_umap_figures(tactics, report, orig_summaries, sem_summaries, fold0_showcase)
    report["figures"] = figs
    report["fold0_showcase"] = {
        k: {sk: sv for sk, sv in v.items() if sk in ("arch_tag", "fold_fisher", "fold_bd_lift", "score")}
        for k, v in fold0_showcase.items()
    }
    report_path = UMAP_DIR / "per_tactic_umap_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Patch multi_metrics_11tactics.json with 3 new Axis-IV UMAP metrics & 3 figures
    print("[4/4] Patching multi_metrics_11tactics.json with new UMAP metrics and figures...")
    mm = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing_keys = {c["key"] for c in mm["metric_catalog"]}
    for nm in NEW_UMAP_METRICS:
        if nm["key"] not in existing_keys:
            mm["metric_catalog"].append(nm)

    for tid in tids:
        for mk in mm["model_order"]:
            if mk == "rule":
                # Keep None if not applicable to UMAP study
                mm["per_tactic"][tid][mk]["oof_umap_rbf_roc"] = None
                mm["per_tactic"][tid][mk]["umap_bd_knn15_lift"] = None
                mm["per_tactic"][tid][mk]["unseen_umap_fisher"] = None
                continue
            r_ent = report["per_tactic"][tid][mk]
            # Use best metric (cosine vs euclidean) for summary card
            c_ent, e_ent = r_ent["tulca_cosine"], r_ent["tulca_euclidean"]
            best_ent = e_ent if e_ent["oof_umap_rbf_roc"] > c_ent["oof_umap_rbf_roc"] else c_ent
            mm["per_tactic"][tid][mk]["oof_umap_rbf_roc"] = best_ent["oof_umap_rbf_roc"]
            mm["per_tactic"][tid][mk]["unseen_umap_fisher"] = best_ent["unseen_umap_fisher"]
            # Full-cohort positive-centered breakdown kNN-15 lift from patched summary
            if mk == "raw":
                sm_obj = orig_summaries[tid]["models"]["raw"]
            elif mk.startswith("sem_"):
                sm_obj = sem_summaries[tid]["models"][mk[4:]]
            else:
                sm_obj = orig_summaries[tid]["models"][mk[5:]]
            use_k = "umap_euc" if e_ent["oof_umap_rbf_roc"] > c_ent["oof_umap_rbf_roc"] else "umap"
            mm["per_tactic"][tid][mk]["umap_bd_knn15_lift"] = sm_obj["full_disc_2d"][use_k]["knn15_lift"]

    # Update macro averages for new 3 metrics
    groups_map = {
        "all_11": tids,
        "offense_3": [t["id"] for t in tactics if t["group"] == "offense"],
        "defense_4": [t["id"] for t in tactics if t["group"] == "defense"],
        "matchup_4": [t["id"] for t in tactics if t["group"] == "matchup"],
    }
    for gname, gids in groups_map.items():
        for mk in mm["model_order"]:
            for ak in ("oof_umap_rbf_roc", "umap_bd_knn15_lift", "unseen_umap_fisher"):
                vals = [mm["per_tactic"][t][mk][ak] for t in gids if mm["per_tactic"][t][mk][ak] is not None]
                mm["macro_averages"][gname][mk][ak] = round(float(np.mean(vals)), 4) if vals else None

    # Append/replace UMAP figure entries
    existing_figs = [fg for fg in mm["figures"] if not fg["key"].startswith("umap_fig")]
    mm["figures"] = existing_figs + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== UMAP STUDY COMPLETE in {time.time() - t_all:.1f}s -> {report_path} ===")
    print("Macro 11-Tactic 5-Fold Unseen UMAP RBF-ROC / BD kNN-15 Lift:")
    for mk in mkeys:
        pr = report["macro_summary"][mk]["pre_tulca"]
        co = report["macro_summary"][mk]["tulca_cosine"]
        eu = report["macro_summary"][mk]["tulca_euclidean"]
        print(
            f"  {mk:15s} | Pre={pr['oof_umap_rbf_roc']:.3f} ({pr['unseen_bd_knn15_lift']:.2f}x) "
            f"| Cos={co['oof_umap_rbf_roc']:.3f} ({co['unseen_bd_knn15_lift']:.2f}x) "
            f"| Euc={eu['oof_umap_rbf_roc']:.3f} ({eu['unseen_bd_knn15_lift']:.2f}x)"
        )


if __name__ == "__main__":
    main()
