"""
Complete 11-Tactic Pass Completion (`Complete` vs `Incomplete/INT`) Experiment
(`pass_completion_full_study.py`).

Re-runs the EXACT same experimental framework as Defensive Breakdown on:
  y_comp = (passResult == 'C').astype(int)  [1 = Complete 67.9% (1,693), 0 = Incomplete/INT 32.1% (799)]
across all 11 No-Blitz tactics (3 Offense + 4 Defense + 4 Exact Matchups) and all 8 models:
  [raw, rule, sem_global, sem_scratch, sem_warmstart, orig_global, orig_scratch, orig_warmstart]

Zero neural retraining needed: re-extracts clean, Shift-Only (±3yd), and Shift+Jitter (±3+1yd)
4D tensors from the existing 44 per-tactic + 2 global .pt checkpoints on GPU.

Inside each 5-Fold Stratified CV split, fits 4D TULCA ONCE per fold and reuses (F_tr, F_te) for:
  1. 5-Axis Metrics (ROC-AUC, PR-AUC, Comp/Inc Lift@10%, MCC, Youden's J, BSS, ECE, Core D_M,
                     Unseen 2D Fisher, Shift-Only ROC, Shift+Jitter ROC, BFPAR, Process-Max |r|)
  2. Strict Out-of-Sample UMAP (Cosine & Euclidean): OOF Lin/RBF ROC, Unseen Fisher,
     Unseen Trustworthiness T_15, AND positive/negative-centered kNN-15 Lift
     (Complete Lift for y=1 & Incomplete/INT Lift for y=0).
  3. 5-Fold Pre-TULCA Direct UMAP (zero labels used).

Also performs:
  - Canonical 4-Cluster (`C1: Deep Contested Low-Comp` -> `C4: Wide-Open Flat High-Comp`)
    decomposition on best Post-TULCA Euclidean UMAP for all 11 tactics x 2 architectures
  - Between-cluster physics (19 real-unit features from verified `t_throw_idx` inside `arrived.npz`)
    and Kruskal-Wallis tests + Completion-vs-EPA Trap Paradox quantification
  - Within-cluster `Complete` vs `Incomplete/INT` Cohen's d & Mann-Whitney U drivers
  - Head-to-head comparison against Defensive Breakdown (M_time, M_pos, BFPAR, ROC, UMAP)
  - 5 publication-grade PNG figures (`pcomp_fig1..5.png`)
  - Compact NPZ bundles (`bundles_orig/{tid}.npz`, `bundles_sem/{tid}.npz`) for instant Port-8520 UI switching!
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
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kruskal, mannwhitneyu
import seaborn as sns
import tensorly as tl
import torch
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC

from noblitz_comprehensive_experiments import prepare_graph_tensors
from per_tactic_umap_study import (
    prep_pre_tulca_features,
    safe_umap_fit,
    safe_umap_transform,
)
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
    compute_weighted_phys_corrs,
    define_tactics,
    fit_tulca_weighted,
    orient_and_norm_2d,
    standardize_mode0_stats,
)
from train_semantic_and_metrics_11tactics import (
    PROCESS_CH_NAMES,
    compute_core_mahalanobis,
    compute_ece,
    compute_lift_at_frac,
    find_youden_threshold,
)
from tulca_analysis import compute_fisher_ratio_2d
from umap_cluster_characteristics_study import (
    DEF_SHELL_IDS,
    OUTCOME_COLORS,
    OUTCOME_NAMES,
    PHYS_COLS,
    cohens_d,
    draw_field_diagram_panel,
)


BASE_DIR = Path("/home/riku/SA_TDGFormer")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
SHIFT_NPZ = BASE_DIR / "outputs/same_tactic_orig_satdgformer/cache/noblitz_shift_only_3yd.npz"
SJ_NPZ = BASE_DIR / "outputs/same_tactic_deep_retrain/cache/noblitz_noisy_shift_jitter.npz"

PREV_SEM_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_deep_retrain/checkpoints/global_noblitz_ssl.pt"
PREV_ORIG_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_orig_satdgformer/checkpoints/orig_global_noblitz_ssl.pt"

STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
ORIG_CKPT_DIR = STUDIO_DIR / "checkpoints"
SEM_CKPT_DIR = STUDIO_DIR / "checkpoints_semantic"
MULTI_METRICS_PATH = STUDIO_DIR / "multi_metrics_11tactics.json"
PHYS_CSV = STUDIO_DIR / "cluster_study/noblitz2492_physical_and_cluster_profiles.csv"

OUT_DIR = STUDIO_DIR / "pass_completion_study"
BUNDLES_ORIG = OUT_DIR / "bundles_orig"
BUNDLES_SEM = OUT_DIR / "bundles_sem"

MODEL_ORDER = ["raw", "rule", "sem_global", "sem_scratch", "sem_warmstart", "orig_global", "orig_scratch", "orig_warmstart"]

PC_CLUSTER_META = [
    {"cid": 0, "code": "C1", "name_ja": "深層タイト窓・低成功コンテスト帯", "name_en": "Deep Contested / Low-Comp", "color": "#dc2626"},
    {"cid": 1, "code": "C2", "name_ja": "中深層シーム・競り合い帯", "name_en": "Intermediate Contested", "color": "#d97706"},
    {"cid": 2, "code": "C3", "name_ja": "浅中層オープンゾーン", "name_en": "Open Underneath Zone", "color": "#0891b2"},
    {"cid": 3, "code": "C4", "name_ja": "広大クッション・高確率フラット", "name_en": "Wide-Open Flat / Checkdown", "color": "#1d4ed8"},
]


def eval_2d_pcomp_metrics(pts: np.ndarray, y_comp: np.ndarray, F_ref: Optional[np.ndarray] = None, seed: int = 42) -> Dict[str, float]:
    pts_f = np.asarray(pts, dtype=np.float64)
    fisher = float(compute_fisher_ratio_2d(pts_f, y_comp))
    clf_lin = LogisticRegression(max_iter=500, class_weight="balanced").fit(pts_f, y_comp)
    roc_lin = float(roc_auc_score(y_comp, clf_lin.predict_proba(pts_f)[:, 1]))

    k = min(15, max(5, len(y_comp) // 15))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pts_f)
    _, neigh = nn.kneighbors(pts_f)

    # Positive (Complete, y=1) centered kNN-15 Lift
    p_m = y_comp == 1
    comp_pur = float(y_comp[neigh[p_m, 1:]].mean()) if p_m.any() else 0.0
    comp_lift = comp_pur / (float(y_comp.mean()) + 1e-9)

    # Negative (Incomplete/INT, y=0) centered kNN-15 Lift (more informative because pi_inc = 32%!)
    n_m = y_comp == 0
    inc_pur = float((1 - y_comp[neigh[n_m, 1:]]).mean()) if n_m.any() else 0.0
    inc_lift = inc_pur / (float((1 - y_comp).mean()) + 1e-9)

    out = {
        "fisher_2d": round(fisher, 4),
        "roc_2d": round(roc_lin, 4),
        "comp_knn15_purity": round(comp_pur, 4),
        "comp_knn15_lift": round(comp_lift, 3),
        "inc_knn15_purity": round(inc_pur, 4),
        "inc_knn15_lift": round(inc_lift, 3),
        # Also populate knn15_lift with Inc-Lift for sparse-event consistency in UI
        "knn15_lift": round(inc_lift, 3),
    }
    if F_ref is not None:
        k_tr = min(15, max(5, len(y_comp) // 10))
        try:
            out["trustworthiness_k15"] = round(float(trustworthiness(F_ref.astype(np.float64), pts_f, n_neighbors=k_tr)), 4)
        except Exception:
            out["trustworthiness_k15"] = 0.0
    return out


def eval_cv5_fused_pcomp(
    X_clean: np.ndarray,
    X_shift: np.ndarray,
    X_sj: np.ndarray,
    y_comp: np.ndarray,
    do_umap: bool = True,
    core_max: int = 4,
    seed: int = 42,
) -> Tuple[Dict, Dict[str, Dict]]:
    """
    Fits 4D TULCA ONCE per fold and evaluates:
      - 5-Axis metrics (Clean, Shift-Only, Shift+Jitter, Platt Calibration, Youden MCC/J, D_M)
      - Strict Out-of-Sample UMAP (pre_tulca, tulca_cosine, tulca_euclidean) if do_umap=True
    """
    N = len(y_comp)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    Xf = np.asarray(X_clean, dtype=np.float32)
    Xsh = np.asarray(X_shift, dtype=np.float32)
    Xsj = np.asarray(X_sj, dtype=np.float32)

    oof_prob = np.zeros(N, dtype=np.float64)
    oof_cal = np.zeros(N, dtype=np.float64)
    oof_pred = np.zeros(N, dtype=np.int64)
    oof_sh = np.zeros(N, dtype=np.float64)
    oof_sj = np.zeros(N, dtype=np.float64)
    rocs_f, pca_f, dms = [], [], []

    umap_oof = {
        pipe: {
            "lin": np.zeros(N, dtype=np.float64),
            "rbf": np.zeros(N, dtype=np.float64),
            "fishers": [],
            "comp_lifts": [],
            "inc_lifts": [],
            "trusts": [],
        }
        for pipe in ("pre_tulca", "tulca_cosine", "tulca_euclidean")
    }

    for fi, (tr, te) in enumerate(skf.split(np.zeros(N), y_comp)):
        X_tr_s, X_te_s, mu, sd = standardize_mode0_stats(Xf[tr], Xf[te])
        X_sh_te_s = (Xsh[te] - mu) / sd
        X_sj_te_s = (Xsj[te] - mu) / sd

        tm = fit_tulca_weighted(X_tr_s, y_comp[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
        F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0).astype(np.float32)
        F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0).astype(np.float32)
        F_sh_te = tl.unfold(tm.transform(X_sh_te_s.astype(np.float64)), 0).astype(np.float32)
        F_sj_te = tl.unfold(tm.transform(X_sj_te_s.astype(np.float64)), 0).astype(np.float32)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y_comp[tr])
        p_tr = clf.predict_proba(F_tr)[:, 1]
        p_te = clf.predict_proba(F_te)[:, 1]
        oof_prob[te] = p_te
        oof_sh[te] = clf.predict_proba(F_sh_te)[:, 1]
        oof_sj[te] = clf.predict_proba(F_sj_te)[:, 1]
        rocs_f.append(float(roc_auc_score(y_comp[te], p_te)))

        # Leak-free train-fold Youden threshold
        th = find_youden_threshold(y_comp[tr], p_tr)
        oof_pred[te] = (p_te >= th).astype(np.int64)

        # Leak-free 1D Platt calibration
        eps = 1e-6
        lo_tr = np.log(np.clip(p_tr, eps, 1 - eps) / np.clip(1 - p_tr, eps, 1 - eps)).reshape(-1, 1)
        lo_te = np.log(np.clip(p_te, eps, 1 - eps) / np.clip(1 - p_te, eps, 1 - eps)).reshape(-1, 1)
        platt = LogisticRegression(C=1.0, max_iter=500).fit(lo_tr, y_comp[tr])
        oof_cal[te] = platt.predict_proba(lo_te)[:, 1]

        # PCA 2D Fisher & Core Mahalanobis
        pts_te_pca = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)
        pca_f.append(float(compute_fisher_ratio_2d(pts_te_pca, y_comp[te])))
        dms.append(compute_core_mahalanobis(F_tr, y_comp[tr], F_te, y_comp[te], shrink=0.15))

        # Out-of-Sample UMAP (reusing F_tr, F_te for post-TULCA!)
        if do_umap:
            n_nb_tr = min(18, max(6, len(tr) // 10))
            k_nn = min(15, max(5, len(tr) // 15))
            k_trw = min(15, max(5, len(te) // 8))
            F_pre_tr, F_pre_te = prep_pre_tulca_features(Xf[tr], Xf[te], max_pca=64, seed=seed + fi)
            pipe_specs = [
                ("pre_tulca", F_pre_tr, F_pre_te, "cosine", 0.25),
                ("tulca_cosine", F_tr, F_te, "cosine", 0.25),
                ("tulca_euclidean", F_tr, F_te, "euclidean", 0.20),
            ]
            for pnm, ftr, fte, metric, md in pipe_specs:
                um = safe_umap_fit(ftr, n_neighbors=n_nb_tr, min_dist=md, metric=metric, seed=seed + fi)
                ptr = um.embedding_.astype(np.float32)
                pte = safe_umap_transform(um, fte)
                mu2 = ptr.mean(axis=0, keepdims=True)
                sd2 = ptr.std(axis=0, keepdims=True) + 1e-8
                ptr_n = (ptr - mu2) / sd2
                pte_n = (pte - mu2) / sd2

                st_d = umap_oof[pnm]
                st_d["fishers"].append(float(compute_fisher_ratio_2d(pte_n, y_comp[te])))
                clin = LogisticRegression(max_iter=500, class_weight="balanced").fit(ptr_n, y_comp[tr])
                st_d["lin"][te] = clin.predict_proba(pte_n)[:, 1]
                try:
                    crbf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed + fi).fit(ptr_n, y_comp[tr])
                    st_d["rbf"][te] = crbf.predict_proba(pte_n)[:, 1]
                except Exception:
                    st_d["rbf"][te] = st_d["lin"][te]

                nn = NearestNeighbors(n_neighbors=k_nn).fit(ptr_n)
                pos_te = y_comp[te] == 1
                neg_te = y_comp[te] == 0
                if pos_te.any():
                    _, nb_p = nn.kneighbors(pte_n[pos_te])
                    st_d["comp_lifts"].append(float(y_comp[tr][nb_p].mean()) / (float(y_comp[tr].mean()) + 1e-9))
                if neg_te.any():
                    _, nb_n = nn.kneighbors(pte_n[neg_te])
                    st_d["inc_lifts"].append(float((1 - y_comp[tr][nb_n]).mean()) / (float((1 - y_comp[tr]).mean()) + 1e-9))
                try:
                    st_d["trusts"].append(float(trustworthiness(fte.astype(np.float64), pte_n.astype(np.float64), n_neighbors=k_trw)))
                except Exception:
                    pass

    # Aggregate 5-axis metrics
    pi = float(y_comp.mean())
    bs = float(brier_score_loss(y_comp, oof_cal))
    bss = 1.0 - bs / max(pi * (1.0 - pi), 1e-9)
    ece = compute_ece(y_comp, oof_cal, n_bins=10)
    c_p10, c_l10 = compute_lift_at_frac(y_comp, oof_prob, 0.10)
    i_p10, i_l10 = compute_lift_at_frac(1 - y_comp, 1.0 - oof_prob, 0.10)
    _, i_l20 = compute_lift_at_frac(1 - y_comp, 1.0 - oof_prob, 0.20)
    tpr = float(((oof_pred == 1) & (y_comp == 1)).sum()) / max(1, int((y_comp == 1).sum()))
    tnr = float(((oof_pred == 0) & (y_comp == 0)).sum()) / max(1, int((y_comp == 0).sum()))

    metrics = {
        "roc_auc": round(float(np.mean(rocs_f)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y_comp, oof_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_comp, oof_prob)), 4),
        "inc_pr_auc": round(float(average_precision_score(1 - y_comp, 1.0 - oof_prob)), 4),
        "comp_prec_top10": round(c_p10, 4),
        "comp_lift_top10": round(c_l10, 3),
        "inc_prec_top10": round(i_p10, 4),
        "inc_lift_top10": round(i_l10, 3),
        "inc_lift_top20": round(i_l20, 3),
        "mcc": round(float(matthews_corrcoef(y_comp, oof_pred)), 4),
        "youden_j": round(tpr + tnr - 1.0, 4),
        "balanced_acc": round(0.5 * (tpr + tnr), 4),
        "brier_score": round(bs, 4),
        "brier_skill_score": round(bss, 4),
        "ece_10bin": round(ece, 4),
        "unseen_2d_fisher": round(float(np.mean(pca_f)), 4),
        "unseen_core_mahalanobis": round(float(np.mean(dms)), 4),
        "shift_only_roc": round(float(roc_auc_score(y_comp, oof_sh)), 4),
        "shift_jitter_roc": round(float(roc_auc_score(y_comp, oof_sj)), 4),
    }

    umap_stats: Dict[str, Dict] = {}
    if do_umap:
        for pnm, sd_d in umap_oof.items():
            umap_stats[pnm] = {
                "oof_umap_lin_roc": round(float(roc_auc_score(y_comp, sd_d["lin"])), 4),
                "oof_umap_rbf_roc": round(float(roc_auc_score(y_comp, sd_d["rbf"])), 4),
                "unseen_umap_fisher": round(float(np.mean(sd_d["fishers"])), 4),
                "unseen_comp_knn15_lift": round(float(np.mean(sd_d["comp_lifts"])) if sd_d["comp_lifts"] else 1.0, 3),
                "unseen_inc_knn15_lift": round(float(np.mean(sd_d["inc_lifts"])) if sd_d["inc_lifts"] else 1.0, 3),
                "unseen_trustworthiness_k15": round(float(np.mean(sd_d["trusts"])) if sd_d["trusts"] else 0.0, 4),
            }
    return metrics, umap_stats


def fit_full_pcomp_variant(
    X_4d: np.ndarray,
    X_tac: np.ndarray,
    tac_names: List[str],
    y_comp: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    N = len(y_comp)
    n_nb = min(20, max(8, N // 8))
    X_f = np.asarray(X_4d, dtype=np.float32)

    # Pre-TULCA UMAP
    F_pre, _ = prep_pre_tulca_features(X_f, None, max_pca=64, seed=seed)
    um_pre = safe_umap_fit(F_pre, n_neighbors=n_nb, min_dist=0.25, metric="cosine", seed=seed)
    pts_pre = orient_and_norm_2d(um_pre.embedding_, y_comp)
    m_pre = eval_2d_pcomp_metrics(pts_pre, y_comp, F_ref=F_pre, seed=seed)

    # Post-TULCA Disc & Cont
    X_std, _, _, _ = standardize_mode0_stats(X_f)
    tm_disc = fit_tulca_weighted(X_std, y_comp, (0.0, 0.0), (1.0, 1.0), core_max=4)
    tm_cont = fit_tulca_weighted(X_std, y_comp, (0.0, 1.0), (1.0, 0.0), core_max=4)
    F_core = tl.unfold(tm_disc.transform(X_std.astype(np.float64)), 0).astype(np.float32)
    F_cont = tl.unfold(tm_cont.transform(X_std.astype(np.float64)), 0).astype(np.float32)

    pts_pca = orient_and_norm_2d(PCA(n_components=2, random_state=seed).fit_transform(F_core), y_comp)
    pts_cos = orient_and_norm_2d(safe_umap_fit(F_core, n_nb, 0.25, "cosine", seed).embedding_, y_comp)
    pts_euc = orient_and_norm_2d(safe_umap_fit(F_core, n_nb, 0.20, "euclidean", seed).embedding_, y_comp)
    pts_cpca = orient_and_norm_2d(PCA(n_components=2, random_state=seed).fit_transform(F_cont), y_comp)
    pts_cumap = orient_and_norm_2d(safe_umap_fit(F_cont, n_nb, 0.25, "cosine", seed).embedding_, y_comp)

    M_pos = tm_disc.Ms_[0].astype(np.float32)
    M_time = tm_disc.Ms_[1].astype(np.float32)
    ep = np.sum(M_pos ** 2, axis=1)
    et = np.sum(M_time ** 2, axis=1)
    e_pos = (ep / max(ep.sum(), 1e-12)).astype(np.float32)
    e_time = (et / max(et.sum(), 1e-12)).astype(np.float32)
    phys_corrs = compute_weighted_phys_corrs(X_tac, tac_names, pts_pca[:, 0], M_pos, M_time)
    proc_max = max((abs(c["r"]) for c in phys_corrs if c["name"] in PROCESS_CH_NAMES), default=0.0)
    bdist_r = next((abs(c["r"]) for c in phys_corrs if c["name"] == "dist_from_ball"), 0.0)

    summary = {
        "full_disc_2d": {
            "pre_umap": m_pre,
            "pca": eval_2d_pcomp_metrics(pts_pca, y_comp, F_ref=F_core, seed=seed),
            "umap": eval_2d_pcomp_metrics(pts_cos, y_comp, F_ref=F_core, seed=seed),
            "umap_euc": eval_2d_pcomp_metrics(pts_euc, y_comp, F_ref=F_core, seed=seed),
        },
        "full_cont_2d": {
            "pca": eval_2d_pcomp_metrics(pts_cpca, y_comp, seed=seed),
            "umap": eval_2d_pcomp_metrics(pts_cumap, y_comp, seed=seed),
        },
        "e_pos": [round(float(v), 5) for v in e_pos],
        "e_time": [round(float(v), 5) for v in e_time],
        "bfpar": round(float(1.0 - e_pos[0]), 4),
        "process_max_abs_r": round(float(proc_max), 4),
        "ball_dist_abs_r": round(float(bdist_r), 4),
        "physical_correlations": phys_corrs,
    }
    arrs = {
        "pre_umap": pts_pre,
        "disc_pca": pts_pca,
        "disc_umap": pts_cos,
        "disc_umap_euc": pts_euc,
        "cont_pca": pts_cpca,
        "cont_umap": pts_cumap,
        "axis1_score": pts_pca[:, 0].astype(np.float32),
        "e_pos": e_pos,
        "e_time": e_time,
    }
    return summary, arrs


def fit_canonical_pc_c4(pts: np.ndarray, y_comp: np.ndarray, air_yds: np.ndarray) -> Tuple[np.ndarray, str]:
    labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(np.asarray(pts, dtype=np.float64))
    method = "ward"
    if min((labels == c).sum() for c in range(4)) < 15:
        labels = KMeans(n_clusters=4, n_init=25, random_state=42).fit_predict(np.asarray(pts, dtype=np.float64))
        method = "kmeans_fallback"
    # Sort canonically from LOWEST Comp% (C1: Deep Contested) -> HIGHEST Comp% (C4: Wide-Open Flat)
    order = sorted(range(4), key=lambda c: (float(y_comp[labels == c].mean()), -float(air_yds[labels == c].mean())))
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[int(v)] for v in labels], dtype=np.int64), method


def summarize_pc_group(sub: pd.DataFrame) -> Dict:
    out4 = sub["outcome_4way"].to_numpy()
    return {
        "n": int(len(sub)),
        "comp_rate": round(float(sub["is_complete"].mean()), 4),
        "inc_int_rate": round(float((sub["is_complete"] == 0).mean()), 4),
        "int_only_rate": round(float((sub["pass_result"] == "IN").mean()), 4),
        "bd_rate": round(float(sub["is_breakdown"].mean()), 4),
        "success_rate": round(float(sub["is_success"].mean()), 4),
        "trap_comp_rate": round(float((out4 == 1).mean()), 4),
        "eff_gain_rate": round(float((out4 == 2).mean()), 4),
        "mean_epa": round(float(sub["epa"].mean()), 3),
        "mean_yards": round(float(sub["yards"].mean()), 2),
        "means": {k: round(float(sub[k].mean()), 3) for k, _, _ in PHYS_COLS},
    }


def within_cluster_comp_vs_inc(sub: pd.DataFrame) -> List[Dict]:
    pos = sub[sub["is_complete"] == 1]
    neg = sub[sub["is_complete"] == 0]
    rows = []
    for k, lbl, grp in PHYS_COLS:
        va = pos[k].to_numpy(dtype=np.float64)
        vb = neg[k].to_numpy(dtype=np.float64)
        d = cohens_d(va, vb)
        try:
            p = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue) if (len(va) >= 5 and len(vb) >= 5) else 1.0
        except Exception:
            p = 1.0
        rows.append(
            {
                "key": k,
                "label": lbl,
                "group": grp,
                "succ_mean": round(float(np.mean(va)) if len(va) else 0.0, 3),
                "fail_mean": round(float(np.mean(vb)) if len(vb) else 0.0, 3),
                "diff": round(float(np.mean(va) - np.mean(vb)) if (len(va) and len(vb)) else 0.0, 3),
                "cohens_d": round(d, 3),
                "p_val": round(p, 5),
            }
        )
    return rows


def pick_pc_reps(sub: pd.DataFrame, pts_sub: np.ndarray) -> Dict[str, List[Dict]]:
    out = {"success": [], "failure": []}
    for key, mask in [("success", sub["is_complete"].to_numpy() == 1), ("failure", sub["is_complete"].to_numpy() == 0)]:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        cent = pts_sub[idxs].mean(axis=0)
        dists = np.linalg.norm(pts_sub[idxs] - cent[None, :], axis=1)
        for li in idxs[np.argsort(dists)[:2]]:
            r = sub.iloc[int(li)]
            out[key].append(
                {
                    "row_idx": int(r["row_idx"]),
                    "week": int(r["week"]),
                    "off_team": str(r["off_team"]),
                    "def_team": str(r["def_team"]),
                    "pass_result": str(r["pass_result"]),
                    "yards": round(float(r["yards"]), 1),
                    "epa": round(float(r["epa"]), 2),
                    "air_yards": round(float(r["air_yards"]), 1),
                    "sep_throw_yd": round(float(r["sep_throw_yd"]), 2),
                    "sep_arrival_yd": round(float(r["sep_arrival_yd"]), 2),
                    "vlev_throw_yd": round(float(r["vlev_throw_yd"]), 2),
                    "lane_clear_throw_yd": round(float(r["lane_clear_throw_yd"]), 2),
                    "description": str(r["description"])[:125],
                }
            )
    return out


def generate_pcomp_figures(
    tactics: List[Dict],
    df_phys: pd.DataFrame,
    xy_arr: np.ndarray,
    t_thr_all: np.ndarray,
    oy0: np.ndarray,
    met_rep: Dict,
    cl_rep: Dict,
) -> List[Dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    tids = [t["id"] for t in tactics]
    slbls = [t["short_label"] for t in tactics]
    tid_lbl = {t["id"]: t["short_label"] for t in tactics}
    c_cols = [m["color"] for m in PC_CLUSTER_META]
    pt = met_rep["per_tactic"]
    um = met_rep["umap_per_tactic"]

    # ---------------- FIG 1: 11-Tactic Metrics, OOF UMAP, Robustness & Target Shift ----------------
    fig, axes = plt.subplots(2, 2, figsize=(21.0, 12.2))
    fig.suptitle(
        "Pass Completion Target (Complete 67.9% vs Inc/INT 32.1%): 11-Tactic 5-Fold Metrics, Out-of-Sample UMAP & Target Shift vs Breakdown",
        fontsize=13.6, fontweight="bold", y=0.975,
    )
    x = np.arange(len(tids))
    bw = 0.20

    # (A) 5-Fold TULCA Core ROC-AUC
    ax = axes[0, 0]
    r_raw = [pt[t]["raw"]["roc_auc"] for t in tids]
    r_rul = [pt[t]["rule"]["roc_auc"] for t in tids]
    r_sem = [max(pt[t][f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")) for t in tids]
    r_ori = [max(pt[t][f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")) for t in tids]
    ax.bar(x - 1.5 * bw, r_raw, bw, color="#94a3b8", label=f"Raw (x,y,s) (μ={np.mean(r_raw):.3f})")
    ax.bar(x - 0.5 * bw, r_rul, bw, color="#64748b", label=f"Rule (8ch) (μ={np.mean(r_rul):.3f})")
    ax.bar(x + 0.5 * bw, r_sem, bw, color="#0284c7", label=f"Semantic Best (32d) (μ={np.mean(r_sem):.3f})")
    ax.bar(x + 1.5 * bw, r_ori, bw, color="#10b981", label=f"Original Best (D512) (μ={np.mean(r_ori):.3f})")
    ax.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(slbls, rotation=28, ha="right", fontsize=8.3)
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) 5-Fold TULCA Core ROC-AUC on Pass Completion", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (B) Strict 5-Fold Out-of-Sample UMAP RBF-ROC
    ax = axes[0, 1]
    bw2 = 0.16
    u_rp = [um[t]["raw"]["pre_tulca"]["oof_umap_rbf_roc"] for t in tids]
    u_rt = [max(um[t]["raw"][m]["oof_umap_rbf_roc"] for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]
    u_op = [max(um[t][f"orig_{v}"]["pre_tulca"]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart")) for t in tids]
    u_sb = [max(um[t][f"sem_{v}"][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]
    u_ob = [max(um[t][f"orig_{v}"][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean")) for t in tids]
    ax.bar(x - 2 * bw2, u_rp, bw2, color="#94a3b8", label=f"Raw Direct UMAP (μ={np.mean(u_rp):.3f})")
    ax.bar(x - bw2, u_rt, bw2, color="#64748b", label=f"Raw+TULCA+UMAP (μ={np.mean(u_rt):.3f})")
    ax.bar(x, u_op, bw2, color="#f59e0b", label=f"Pre-TULCA SSL UMAP (μ={np.mean(u_op):.3f})")
    ax.bar(x + bw2, u_sb, bw2, color="#0284c7", label=f"Sem+TULCA+UMAP (μ={np.mean(u_sb):.3f})")
    ax.bar(x + 2 * bw2, u_ob, bw2, color="#10b981", label=f"Orig D512+TULCA+UMAP (μ={np.mean(u_ob):.3f})")
    ax.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(slbls, rotation=28, ha="right", fontsize=8.3)
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("5-Fold Unseen UMAP 2D RBF-ROC", fontsize=9.8, fontweight="bold")
    ax.set_title("(B) Strict Out-of-Sample UMAP 2D Nonlinear ROC-AUC", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.7, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (C) Macro Robustness & Incompletion Discovery Summary
    ax = axes[1, 0]
    m_show = ["raw", "rule", "sem_global", "sem_scratch", "orig_global", "orig_warmstart"]
    mlbls = ["Raw", "Rule", "Sem Glob", "Sem Scr", "Orig Glob", "Orig Warm"]
    xm = np.arange(len(m_show))
    bw3 = 0.20
    ma = met_rep["macro_averages"]
    ax.bar(xm - 1.5 * bw3, [ma[k]["roc_auc"] for k in m_show], bw3, color="#10b981", label="Clean ROC")
    ax.bar(xm - 0.5 * bw3, [ma[k]["shift_only_roc"] for k in m_show], bw3, color="#0284c7", label="Shift ±3yd ROC")
    ax.bar(xm + 0.5 * bw3, [ma[k]["shift_jitter_roc"] for k in m_show], bw3, color="#f59e0b", label="Shift+Jitter ROC")
    ax.bar(xm + 1.5 * bw3, [ma[k]["inc_lift_top10"] / 3.0 for k in m_show], bw3, color="#e11d48", label="Inc Lift@10% (÷3)")
    for xi, k in enumerate(m_show):
        ax.text(xi + 1.5 * bw3, ma[k]["inc_lift_top10"] / 3.0 + 0.01, f"{ma[k]['inc_lift_top10']:.2f}x", ha="center", fontsize=6.6, fontweight="bold", color="#9f1239")
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls, fontweight="bold", fontsize=8.8)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("ROC-AUC / Scaled Inc Lift@10%", fontsize=9.6, fontweight="bold")
    ax.set_title("(C) 11-Tactic Macro Robustness & Incompletion Risk Lift@10%", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (D) Target Shift: Temporal Attention M_time (Breakdown vs Pass Completion, Orig Global 4-Def Mean)
    ax = axes[1, 1]
    bd_et = np.mean([json.loads((STUDIO_DIR / f"models/{tid}/summary.json").read_text())["models"]["global"]["e_time"] for tid in DEF_SHELL_IDS], axis=0)
    pc_et = np.mean([met_rep["target_shift_attention"]["orig_global_e_time_by_tactic"][tid] for tid in DEF_SHELL_IDS], axis=0)
    bd_et_s = np.mean([json.loads((STUDIO_DIR / f"models_semantic/{tid}/summary.json").read_text())["models"]["global"]["e_time"] for tid in DEF_SHELL_IDS], axis=0)
    pc_et_s = np.mean([met_rep["target_shift_attention"]["sem_global_e_time_by_tactic"][tid] for tid in DEF_SHELL_IDS], axis=0)
    tt = np.arange(1, 17)
    ax.plot(tt, bd_et, color="#10b981", ls="--", marker="o", lw=2.2, label="Breakdown Target (Orig D512)")
    ax.plot(tt, pc_et, color="#047857", ls="-", marker="^", lw=2.5, label="Pass Comp Target (Orig D512)")
    ax.plot(tt, bd_et_s, color="#38bdf8", ls="--", marker="s", lw=2.0, label="Breakdown Target (Sem 32d)")
    ax.plot(tt, pc_et_s, color="#0369a1", ls="-", marker="D", lw=2.3, label="Pass Comp Target (Sem 32d)")
    ax.set_xticks(tt)
    ax.set_xticklabels([f"T{i}" for i in tt], fontsize=8.0)
    ax.set_xlabel("Normalized Time Phase (T1=Snap -> T16=Ball Arrival)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Mean TULCA Temporal Attention Energy (M_time)", fontsize=9.6, fontweight="bold")
    ax.set_title("(D) Target Shift in Temporal Focus: Breakdown vs Pass Completion", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.1, loc="upper left", frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0.015, 1, 0.935])
    p1 = OUT_DIR / "pcomp_fig1_11tactics_metrics_and_umap_oof.png"
    fig.savefig(p1, dpi=240)
    plt.close(fig)

    # ---------------- FIG 2: 6-Tactic x 5-Stage UMAP Ablation (Complete vs Inc/INT) ----------------
    show_tids = ["off_3x1_Trips", "off_2x2_Balanced", "def_1High_Press", "def_2High_Off", "match_3x1_x_2High", "match_2x2_x_2High"]
    fig, axes = plt.subplots(len(show_tids), 5, figsize=(21.5, 22.0))
    fig.suptitle(
        "Pass Completion UMAP Stage-by-Stage Ablation (6 Representative Tactics)\n"
        "Sky-Blue Circles = Complete (y=1) | Crimson Triangles = Incomplete/INT (y=0) | Contours = Incompletion KDE Density",
        fontsize=14.0, fontweight="bold", y=0.985,
    )
    col_hdrs = [
        "1. Raw (x,y,s) Direct UMAP\n(No SSL, No TULCA)",
        "2. Raw (x,y,s) + 4D TULCA\n+ UMAP (Best)",
        "3. Pre-TULCA SSL UMAP\n(Orig D=512, No TULCA)",
        "4. Proposed Semantic (32d)\n+ 4D TULCA + UMAP (Best)",
        "5. Original SA-TDGFormer (D=512)\n+ 4D TULCA + UMAP (Best)",
    ]
    for r, tid in enumerate(show_tids):
        bo = np.load(BUNDLES_ORIG / f"{tid}.npz")
        bs = np.load(BUNDLES_SEM / f"{tid}.npz")
        yc = bo["y_comp"].astype(np.int64)
        svk = cl_rep["sem"]["per_tactic"][tid]["best_variant"]
        ovk = cl_rep["orig"]["per_tactic"][tid]["best_variant"]

        panels = [
            (bo["raw_pre_umap"], met_rep["full_2d_summary"][tid]["raw"]["pre_umap"], um[tid]["raw"]["pre_tulca"]["oof_umap_rbf_roc"], "Raw Direct"),
            (bo["raw_disc_umap_euc"], met_rep["full_2d_summary"][tid]["raw"]["umap_euc"], um[tid]["raw"]["tulca_euclidean"]["oof_umap_rbf_roc"], "Raw+TULCA (euc)"),
            (bo[f"{ovk}_pre_umap"], met_rep["full_2d_summary"][tid][f"orig_{ovk}"]["pre_umap"], um[tid][f"orig_{ovk}"]["pre_tulca"]["oof_umap_rbf_roc"], f"Orig {ovk[:4]} Pre"),
            (bs[f"{svk}_disc_umap_euc"], met_rep["full_2d_summary"][tid][f"sem_{svk}"]["umap_euc"], um[tid][f"sem_{svk}"]["tulca_euclidean"]["oof_umap_rbf_roc"], f"Sem {svk[:4]} (euc)"),
            (bo[f"{ovk}_disc_umap_euc"], met_rep["full_2d_summary"][tid][f"orig_{ovk}"]["umap_euc"], um[tid][f"orig_{ovk}"]["tulca_euclidean"]["oof_umap_rbf_roc"], f"Orig {ovk[:4]} (euc)"),
        ]
        for c, (pts, m2d, oor, tag) in enumerate(panels):
            ax = axes[r, c]
            p1_c, p0_i = pts[yc == 1], pts[yc == 0]
            if len(p0_i) >= 15:
                try:
                    xx, yy = np.mgrid[pts[:, 0].min() - 0.5:pts[:, 0].max() + 0.5:60j, pts[:, 1].min() - 0.5:pts[:, 1].max() + 0.5:60j]
                    zz = np.reshape(gaussian_kde(p0_i.T, bw_method=0.65)(np.vstack([xx.ravel(), yy.ravel()])).T, xx.shape)
                    lv = np.quantile(zz[zz > zz.max() * 0.15], [0.3, 0.6, 0.85])
                    ax.contourf(xx, yy, zz, levels=np.unique(lv), cmap="Reds", alpha=0.16, zorder=1)
                except Exception:
                    pass
            ax.scatter(p1_c[:, 0], p1_c[:, 1], c="#0ea5e9", s=14, alpha=0.40, marker="o", lw=0, zorder=2)
            ax.scatter(p0_i[:, 0], p0_i[:, 1], c="#e11d48", s=26, alpha=0.78, marker="^", edgecolors="white", lw=0.25, zorder=3)
            c1m, c0m = p1_c.mean(axis=0), p0_i.mean(axis=0)
            ax.plot([c0m[0], c1m[0]], [c0m[1], c1m[1]], ls="--", lw=1.1, color="#111827", zorder=4)
            ax.scatter([c1m[0]], [c1m[1]], c="#0369a1", s=80, edgecolor="white", lw=1.2, zorder=5)
            ax.scatter([c0m[0]], [c0m[1]], c="#9f1239", s=105, marker="*", edgecolor="white", lw=0.9, zorder=6)
            ax.set_title(f"{tag}\nF={m2d['fisher_2d']:.2f} | IncLift={m2d['inc_knn15_lift']:.2f}x | OOF={oor:.3f}", fontsize=8.3, fontweight="bold", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{tid_lbl[tid]}\n(N={len(yc)}, C={int(yc.sum())})", fontsize=9.2, fontweight="bold", labelpad=8)
            if r == 0:
                ax.text(0.5, 1.24, col_hdrs[c], transform=ax.transAxes, ha="center", va="bottom", fontsize=9.6, fontweight="bold")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.905, bottom=0.025, wspace=0.14, hspace=0.29)
    p2 = OUT_DIR / "pcomp_fig2_umap_stage_ablation_6tactics.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)

    # ---------------- FIG 3: 4 Pass-Completion Clusters & Catchability-vs-Value Paradox ----------------
    fig = plt.figure(figsize=(22.0, 13.8))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.15, 1.0], hspace=0.34)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.14)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.1, 1.0], wspace=0.28)
    fig.suptitle(
        "Pass Completion 4 Tactical Clusters (C1: Deep Contested -> C4: Wide-Open Flat) & Catchability-vs-Value Paradox (N=2,492)\n"
        "C1: Low Comp / High Shot Risk | C2: Intermediate Contested | C3: Open Underneath | C4: High Comp / Heavy Trap Completions",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    for i, tid in enumerate(show_tids):
        ax = fig.add_subplot(gs_top[0, i])
        bo = np.load(BUNDLES_ORIG / f"{tid}.npz")
        prof = cl_rep["orig"]["per_tactic"][tid]
        vk = prof["best_variant"]
        pts = bo[f"{vk}_disc_umap_euc"]
        c4 = bo["cluster_c4_euc"]
        yc = bo["y_comp"]
        for c in range(4):
            m = c4 == c
            ax.scatter(pts[m & (yc == 1), 0], pts[m & (yc == 1), 1], c=c_cols[c], s=14, alpha=0.42, marker="o", lw=0)
            ax.scatter(pts[m & (yc == 0), 0], pts[m & (yc == 0), 1], c=c_cols[c], s=28, alpha=0.88, marker="^", edgecolors="white", lw=0.3)
            cx, cy = pts[m, 0].mean(), pts[m, 1].mean()
            cp = prof["clusters"][c]["stats"]["comp_rate"] * 100
            ax.text(cx, cy, f"C{c+1}\n{cp:.0f}%", fontsize=6.8, fontweight="bold", ha="center", va="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=c_cols[c], edgecolor="white", lw=0.8, alpha=0.92))
        ax.set_title(f"{tid_lbl[tid]}\n(Orig {vk[:4]}, N={len(pts)})", fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    ax1 = fig.add_subplot(gs_bot[0, 0])
    xs = np.arange(4)
    cl_lbls = [f"C{c+1}: {PC_CLUSTER_META[c]['name_en']}\n(n={(df_phys['pc_orig_c4']==c).sum()})" for c in range(4)]
    bot = np.zeros(4)
    for oid, (onm, ocol) in enumerate(zip(OUTCOME_NAMES, OUTCOME_COLORS)):
        vals = np.array([(df_phys.loc[df_phys["pc_orig_c4"] == c, "outcome_4way"] == oid).mean() * 100 for c in range(4)])
        ax1.bar(xs, vals, bottom=bot, width=0.58, color=ocol, edgecolor="white", lw=0.8, label=onm)
        for xi, v, b in zip(xs, vals, bot):
            if v >= 6.0:
                ax1.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        bot += vals
    ax1_r = ax1.twinx()
    comp_rs = [df_phys.loc[df_phys["pc_orig_c4"] == c, "is_complete"].mean() * 100 for c in range(4)]
    epa_ms = [df_phys.loc[df_phys["pc_orig_c4"] == c, "epa"].mean() for c in range(4)]
    ax1_r.plot(xs, comp_rs, color="#111827", marker="D", ms=7, lw=2.3, ls="--", label="Pass Comp %")
    for xi, cr, ep in zip(xs, comp_rs, epa_ms):
        ax1_r.text(xi, cr + 3.0, f"Comp {cr:.1f}%\n(EPA {ep:+.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.86, edgecolor="#cbd5e1"))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(cl_lbls, fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1_r.set_ylim(10, 108)
    ax1.set_ylabel("Outcome Share (%)", fontsize=9.8, fontweight="bold")
    ax1_r.set_ylabel("Pass Completion Rate (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(A) Catchability vs Value Paradox (Pooled 4 Defense Shells, N=2,492)", fontsize=10.8, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.1, frameon=True)

    # Bottom-Right: Empirical Pass Completion % Phase Diagram (Air Yards x Separation at Arrival)
    ax2 = fig.add_subplot(gs_bot[0, 1])
    air_e = np.array([-5, 5, 10, 15, 22, 45])
    sep_e = np.array([0, 1.5, 2.5, 3.8, 5.5, 15])
    cg = np.full((len(sep_e) - 1, len(air_e) - 1), np.nan)
    ng = np.zeros_like(cg, dtype=int)
    for r in range(len(sep_e) - 1):
        for c in range(len(air_e) - 1):
            m = (df_phys["air_yards"] >= air_e[c]) & (df_phys["air_yards"] < air_e[c + 1]) & (df_phys["sep_arrival_yd"] >= sep_e[r]) & (df_phys["sep_arrival_yd"] < sep_e[r + 1])
            ng[r, c] = int(m.sum())
            if m.sum() >= 12:
                cg[r, c] = float(df_phys.loc[m, "is_complete"].mean() * 100)
    an = np.empty_like(cg, dtype=object)
    for r in range(cg.shape[0]):
        for c in range(cg.shape[1]):
            an[r, c] = f"{cg[r,c]:.0f}%\n(n={ng[r,c]})" if np.isfinite(cg[r, c]) else f"n={ng[r,c]}"
    sns.heatmap(cg, annot=an, fmt="", cmap="YlGnBu", vmin=25, vmax=95,
                xticklabels=[f"{air_e[i]}–{air_e[i+1]}" for i in range(len(air_e) - 1)],
                yticklabels=[f"{sep_e[i]}–{sep_e[i+1]}" for i in range(len(sep_e) - 1)],
                ax=ax2, linewidths=0.6, linecolor="white", annot_kws={"fontsize": 8.0, "fontweight": "bold"},
                cbar_kws={"label": "Empirical Pass Completion Rate (%)"})
    ax2.invert_yaxis()
    ax2.set_xlabel("Air Yards at Arrival (yd)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Catch-Point Separation at Arrival (yd)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(B) Pass Completion Phase Diagram (Air Yards × Arrival Separation)", fontsize=10.8, fontweight="bold")

    fig.subplots_adjust(left=0.05, right=0.96, top=0.895, bottom=0.12)
    p3 = OUT_DIR / "pcomp_fig3_4clusters_and_flat_epa_paradox.png"
    fig.savefig(p3, dpi=230)
    plt.close(fig)

    # ---------------- FIG 4: 19 Physical Fingerprints + Within-Cluster Complete vs Inc/INT ----------------
    fig = plt.figure(figsize=(21.5, 12.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.34)
    fig.suptitle(
        "Pass Completion Cluster Physical Fingerprints & Within-Cluster Complete vs Incomplete/INT Drivers (N=2,492, Original D=512)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    ax_hm = fig.add_subplot(gs[:, 0])
    zm = np.zeros((len(PHYS_COLS), 4))
    an_h = np.empty((len(PHYS_COLS), 4), dtype=object)
    for r, (k, lbl, _) in enumerate(PHYS_COLS):
        vals = df_phys[k].to_numpy(dtype=np.float64)
        mu, sd = float(vals.mean()), float(vals.std() + 1e-8)
        for c in range(4):
            cm = float(df_phys.loc[df_phys["pc_orig_c4"] == c, k].mean())
            zm[r, c] = np.clip((cm - mu) / sd, -1.8, 1.8)
            if k == "is_stacked_throw":
                an_h[r, c] = f"{cm*100:.1f}%"
            elif k.endswith("_s"):
                an_h[r, c] = f"{cm:.2f}s"
            else:
                an_h[r, c] = f"{cm:+.1f}" if k in ("air_minus_ytg_yd", "vlev_throw_yd") else f"{cm:.2f}"
    sns.heatmap(zm, annot=an_h, fmt="", cmap="RdBu_r", center=0.0, vmin=-1.3, vmax=1.3,
                xticklabels=["C1\nDeep Low", "C2\nInt Cont", "C3\nOpen Under", "C4\nWide Flat"],
                yticklabels=[lbl for _, lbl, _ in PHYS_COLS], ax=ax_hm, linewidths=0.5, linecolor="white",
                annot_kws={"fontsize": 8.0, "fontweight": "bold"}, cbar_kws={"label": "Cluster Mean z-score"})
    ax_hm.set_title("(A) 19 Physical Features × 4 Pass-Comp Clusters", fontsize=11.0, fontweight="bold", pad=8)

    # Top-Right: Within-Cluster Complete vs Incomplete/INT Cohen's d
    ax_d = fig.add_subplot(gs[0, 1])
    dkeys = [
        ("sep_arrival_yd", "Sep at Arrival"),
        ("sep_throw_yd", "Sep at Throw"),
        ("lane_clear_throw_yd", "Lane Clear Thr"),
        ("db_closing_yd", "DB Closing"),
        ("vlev_throw_yd", "VertLev Throw"),
        ("air_yards", "Air Yards"),
        ("ball_flight_s", "Ball Flight"),
        ("time_to_throw_s", "Time to Throw"),
        ("rec_speed_arrival_yd_s", "Rec Spd Arr"),
    ]
    yp = np.arange(len(dkeys))
    bhh = 0.19
    for c in range(4):
        smap = {r["key"]: r for r in cl_rep["orig"]["pooled_defense_4"]["clusters"][c]["within_svf"]}
        ax_d.barh(yp + (1.5 - c) * bhh, [smap[k]["cohens_d"] for k, _ in dkeys], height=bhh - 0.02, color=c_cols[c], label=f"C{c+1}: {PC_CLUSTER_META[c]['name_en']}")
    ax_d.axvline(0.0, color="#111827", lw=1.0)
    ax_d.set_yticks(yp)
    ax_d.set_yticklabels([l for _, l in dkeys], fontsize=8.4, fontweight="bold")
    ax_d.set_xlabel("Cohen's d (Complete − Incomplete/INT)", fontsize=9.4, fontweight="bold")
    ax_d.set_title("(B) Within-Cluster Complete vs Incomplete/INT Effect Sizes", fontsize=10.6, fontweight="bold")
    ax_d.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax_d.grid(axis="x", alpha=0.3)

    # Bottom-Right: Throw -> Arrival Separation Slopegraph (C1..C4)
    ax_s = fig.add_subplot(gs[1, 1])
    for c, ls in [(0, "-"), (1, "--"), (2, "-."), (3, ":")]:
        cdf = df_phys[df_phys["pc_orig_c4"] == c]
        for flag, col, mkr in [(1, "#0284c7", "o"), (0, "#e11d48", "^")]:
            sdf = cdf[cdf["is_complete"] == flag]
            st, sa = sdf["sep_throw_yd"].mean(), sdf["sep_arrival_yd"].mean()
            ax_s.plot([0, 1], [st, sa], color=col, ls=ls, marker=mkr, ms=6.5, lw=2.0,
                      label=f"C{c+1} {'Comp' if flag else 'Inc'} ({st:.1f}->{sa:.1f})")
    ax_s.set_xlim(-0.12, 1.12)
    ax_s.set_xticks([0, 1])
    ax_s.set_xticklabels(["At QB Throw\n(Pre-Throw Cushion)", "At Ball Arrival\n(Catch-Point Separation)"], fontsize=9.6, fontweight="bold")
    ax_s.set_ylabel("Receiver-Defender Separation (yd)", fontsize=9.5, fontweight="bold")
    ax_s.set_title("(C) Pre-Throw Cushion -> Arrival Separation (Complete vs Inc/INT)", fontsize=10.6, fontweight="bold")
    ax_s.legend(fontsize=7.3, loc="upper right", ncol=2, frameon=True)
    ax_s.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(left=0.145, right=0.98, top=0.90, bottom=0.07)
    p4 = OUT_DIR / "pcomp_fig4_physical_fingerprints_and_within_cluster_catch_drivers.png"
    fig.savefig(p4, dpi=230)
    plt.close(fig)

    # ---------------- FIG 5: 2x4 Representative Field Diagrams (2H-Off, Comp vs Inc/INT) ----------------
    fig, axes = plt.subplots(2, 4, figsize=(21.0, 10.6))
    fig.suptitle(
        "Representative 1:1 NFL Field Trajectories Across Pass-Completion Clusters C1–C4 (2H-Off, Original D=512)\n"
        "Top Row = Representative Complete Pass | Bottom Row = Representative Incomplete / INT Pass | Cyan = Throw Sep, White = Arrival Sep",
        fontsize=12.8, fontweight="bold", y=0.975,
    )
    prof_2ho = cl_rep["orig"]["per_tactic"]["def_2High_Off"]
    for c in range(4):
        ci = prof_2ho["clusters"][c]
        for ri, kind, rlbl in [(0, "success", "COMP"), (1, "failure", "INC/INT")]:
            ax = axes[ri, c]
            plist = ci["representative_plays"][kind]
            if not plist:
                ax.axis("off")
                continue
            rp = plist[0]
            row = df_phys.iloc[rp["row_idx"]]
            t1 = f"C{c+1} [{rlbl}] W{rp['week']} {rp['off_team']} vs {rp['def_team']} ({rp['pass_result']} {rp['yards']}yd)"
            t2 = f"EPA {rp['epa']:+.2f} | Air {rp['air_yards']:+.1f}yd | Sep {rp['sep_throw_yd']:.1f}->{rp['sep_arrival_yd']:.1f} | Lane {rp['lane_clear_throw_yd']:.1f}yd"
            draw_field_diagram_panel(ax, row, xy_arr, t_thr_all, float(oy0[rp["row_idx"]]), t1, t2)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.885, bottom=0.045, wspace=0.14, hspace=0.28)
    p5 = OUT_DIR / "pcomp_fig5_archetype_field_diagrams.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)

    return [
        {"key": "pcomp_fig1", "title": "[パス成否] 全11戦術 5-Fold指標・未知UMAP・時間注意シフト比較", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "pcomp_fig2", "title": "[パス成否] UMAP 段階別アブレーション (6戦術×5段階)", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "pcomp_fig3", "title": "[パス成否] 4戦術クラスタ (C1-C4) & 捕球率vs価値パラドックス", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "pcomp_fig4", "title": "[パス成否] 19物理特徴フィンガープリント & クラスタ内成否要因", "file": str(p4.relative_to(BASE_DIR))},
        {"key": "pcomp_fig5", "title": "[パス成否] C1-C4 代表プレー 1:1 NFL フィールド軌跡図 (2H-Off)", "file": str(p5.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    for d in (OUT_DIR, BUNDLES_ORIG, BUNDLES_SEM):
        d.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Complete 11-Tactic Pass Completion Experiment | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    y_comp = (z["passResult"].astype(str) == "C").astype(np.int64)
    x_clean = z["data"].astype(np.float32)
    x_shift = np.load(SHIFT_NPZ)["data"].astype(np.float32)
    x_sj = np.load(SJ_NPZ)["data"].astype(np.float32)
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)
    tactics = define_tactics(z)
    tids = [t["id"] for t in tactics]

    df_phys = pd.read_csv(PHYS_CSV)
    t_thr_all = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)

    print("[1/5] Preparing Clean/Shift/Jitter graph bundles & extracting Global checkpoints...")
    b_clean = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    b_shift = prepare_graph_tensors(SHIFT_NPZ, "full_14")
    b_sj = prepare_graph_tensors(SJ_NPZ, "full_14")
    tac_names = list(b_clean["feature_names"])

    X_raw_c = np.transpose(b_clean["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sh = np.transpose(b_shift["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sj = np.transpose(b_sj["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_c = np.transpose(b_clean["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sh = np.transpose(b_shift["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sj = np.transpose(b_sj["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    m_sg = make_sem_model(b_clean, device)
    m_sg.load_state_dict({k: v.to(device) for k, v in torch.load(PREV_SEM_GLOBAL_CKPT, map_location="cpu", weights_only=False).items()})
    Xs_g_c = extract_4d(m_sg, b_clean["x_rel"], b_clean["e_sem"], device, use_online_gnet=False)
    Xs_g_sh = extract_4d(m_sg, b_shift["x_rel"], b_shift["e_sem"], device, use_online_gnet=False)
    Xs_g_sj = extract_4d(m_sg, b_sj["x_rel"], b_sj["e_sem"], device, use_online_gnet=False)
    del m_sg
    torch.cuda.empty_cache()

    m_og = make_orig_model(device)
    m_og.load_state_dict({k: v.to(device) for k, v in torch.load(PREV_ORIG_GLOBAL_CKPT, map_location="cpu", weights_only=False).items()})
    Xo_g_c, _ = extract_orig_4d_and_flat(m_og, x_clean, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sh, _ = extract_orig_4d_and_flat(m_og, x_shift, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sj, _ = extract_orig_4d_and_flat(m_og, x_sj, device, use_online_gnet=False, as_fp16=True)
    del m_og
    torch.cuda.empty_cache()

    met_rep: Dict = {
        "meta": {"target": "passResult == 'C' (Complete vs Incomplete/INT)", "n_total": int(len(y_comp)), "n_complete": int(y_comp.sum())},
        "tactics_order": tids,
        "tactic_labels": {t["id"]: t["short_label"] for t in tactics},
        "tactic_counts": {t["id"]: {"n": int(len(t["idxs"])), "comp": int(y_comp[t["idxs"]].sum()), "inc": int((1 - y_comp[t["idxs"]]).sum())} for t in tactics},
        "per_tactic": {},
        "umap_per_tactic": {},
        "full_2d_summary": {},
        "target_shift_attention": {"orig_global_e_time_by_tactic": {}, "sem_global_e_time_by_tactic": {}},
        "macro_averages": {},
        "umap_macro_summary": {},
    }
    cl_rep: Dict = {
        "meta": {"cluster_meta": PC_CLUSTER_META, "outcome_names": OUTCOME_NAMES, "physical_features": [{"key": k, "label": l, "group": g} for k, l, g in PHYS_COLS]},
        "orig": {"per_tactic": {}, "pooled_defense_4": {}},
        "sem": {"per_tactic": {}, "pooled_defense_4": {}},
    }

    pooled_c4 = {"orig": np.full(len(y_comp), -1, dtype=int), "sem": np.full(len(y_comp), -1, dtype=int)}
    pooled_pts = {"orig": np.zeros((len(y_comp), 2), dtype=np.float32), "sem": np.zeros((len(y_comp), 2), dtype=np.float32)}

    print("[2/5] Running fused 5-Axis CV + Out-of-Sample UMAP + Full Projections across 11 tactics...")
    for ti, td in enumerate(tactics):
        t0 = time.time()
        tid, idxs = td["id"], td["idxs"]
        yc = y_comp[idxs]
        X_tac_c = X_rule_c[idxs]
        print(f"\n[{ti+1:2d}/11] {tid} | N={len(idxs)}, Comp={int(yc.sum())} ({100*yc.mean():.1f}%)")

        # Extract Semantic & Original scratch/warmstart
        m_ss = make_sem_model(b_clean, device)
        m_ss.load_state_dict({k: v.to(device) for k, v in torch.load(SEM_CKPT_DIR / f"{tid}_scratch.pt", map_location="cpu", weights_only=False).items()})
        Xs_s_c = extract_4d(m_ss, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        Xs_s_sh = extract_4d(m_ss, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False)
        Xs_s_sj = extract_4d(m_ss, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False)
        del m_ss
        m_sw = make_sem_model(b_clean, device)
        m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(SEM_CKPT_DIR / f"{tid}_warmstart.pt", map_location="cpu", weights_only=False).items()})
        Xs_w_c = extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        Xs_w_sh = extract_4d(m_sw, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False)
        Xs_w_sj = extract_4d(m_sw, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False)
        del m_sw
        torch.cuda.empty_cache()

        m_os = make_orig_model(device)
        m_os.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_scratch.pt", map_location="cpu", weights_only=False).items()})
        Xo_s_c, _ = extract_orig_4d_and_flat(m_os, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_s_sh, _ = extract_orig_4d_and_flat(m_os, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_s_sj, _ = extract_orig_4d_and_flat(m_os, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_os
        m_ow = make_orig_model(device)
        m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_warmstart.pt", map_location="cpu", weights_only=False).items()})
        Xo_w_c, _ = extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_w_sh, _ = extract_orig_4d_and_flat(m_ow, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_w_sj, _ = extract_orig_4d_and_flat(m_ow, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_ow
        torch.cuda.empty_cache()

        specs = [
            ("raw", X_raw_c[idxs], X_raw_sh[idxs], X_raw_sj[idxs], True),
            ("rule", X_rule_c[idxs], X_rule_sh[idxs], X_rule_sj[idxs], False),
            ("sem_global", Xs_g_c[idxs], Xs_g_sh[idxs], Xs_g_sj[idxs], True),
            ("sem_scratch", Xs_s_c, Xs_s_sh, Xs_s_sj, True),
            ("sem_warmstart", Xs_w_c, Xs_w_sh, Xs_w_sj, True),
            ("orig_global", Xo_g_c[idxs], Xo_g_sh[idxs], Xo_g_sj[idxs], True),
            ("orig_scratch", Xo_s_c, Xo_s_sh, Xo_s_sj, True),
            ("orig_warmstart", Xo_w_c, Xo_w_sh, Xo_w_sj, True),
        ]

        t_met, t_um, t_f2d = {}, {}, {}
        save_orig = {"row_idx": idxs.astype(np.int64), "y_comp": yc.astype(np.int64)}
        save_sem = {"row_idx": idxs.astype(np.int64), "y_comp": yc.astype(np.int64)}
        arch_summaries = {"orig": {}, "sem": {}}

        for mk, xc, xsh, xsj, do_um in specs:
            mm, us = eval_cv5_fused_pcomp(xc, xsh, xsj, yc, do_umap=do_um, core_max=4, seed=42)
            if do_um:
                fs, arrs = fit_full_pcomp_variant(xc, X_tac_c, tac_names, yc, seed=42)
                mm["bfpar"] = fs["bfpar"]
                mm["process_max_abs_r"] = fs["process_max_abs_r"]
                mm["ball_dist_abs_r"] = fs["ball_dist_abs_r"]
                mm["umap_trustworthiness_k15"] = fs["full_disc_2d"]["umap_euc"]["trustworthiness_k15"]
                mm["oof_umap_rbf_roc"] = max(us["tulca_cosine"]["oof_umap_rbf_roc"], us["tulca_euclidean"]["oof_umap_rbf_roc"])
                mm["inc_knn15_lift"] = fs["full_disc_2d"]["umap_euc"]["inc_knn15_lift"]
                t_um[mk] = us
                t_f2d[mk] = fs["full_disc_2d"]
                if mk == "raw":
                    for ak, av in arrs.items():
                        save_orig[f"raw_{ak}"] = av
                        save_sem[f"raw_{ak}"] = av
                    arch_summaries["orig"]["raw"] = fs
                    arch_summaries["sem"]["raw"] = fs
                elif mk.startswith("sem_"):
                    vk = mk[4:]
                    for ak, av in arrs.items():
                        save_sem[f"{vk}_{ak}"] = av
                    arch_summaries["sem"][vk] = fs
                    if vk == "global":
                        met_rep["target_shift_attention"]["sem_global_e_time_by_tactic"][tid] = fs["e_time"]
                elif mk.startswith("orig_"):
                    vk = mk[5:]
                    for ak, av in arrs.items():
                        save_orig[f"{vk}_{ak}"] = av
                    arch_summaries["orig"][vk] = fs
                    if vk == "global":
                        met_rep["target_shift_attention"]["orig_global_e_time_by_tactic"][tid] = fs["e_time"]
            else:
                mm["bfpar"] = None
                mm["process_max_abs_r"] = None
                mm["ball_dist_abs_r"] = None
                mm["umap_trustworthiness_k15"] = None
                mm["oof_umap_rbf_roc"] = None
                mm["inc_knn15_lift"] = None
            t_met[mk] = mm

        met_rep["per_tactic"][tid] = t_met
        met_rep["umap_per_tactic"][tid] = t_um
        met_rep["full_2d_summary"][tid] = t_f2d

        # 4-Cluster profiling on best Post-TULCA Euclidean UMAP for both archs
        sub_df = df_phys.iloc[idxs].copy().reset_index(drop=True)
        for arch, sdict, bpath in [("orig", save_orig, BUNDLES_ORIG / f"{tid}.npz"), ("sem", save_sem, BUNDLES_SEM / f"{tid}.npz")]:
            best_vk = max(
                ("global", "scratch", "warmstart"),
                key=lambda vk: max(t_um[f"{arch}_{vk}"]["tulca_cosine"]["oof_umap_rbf_roc"], t_um[f"{arch}_{vk}"]["tulca_euclidean"]["oof_umap_rbf_roc"]),
            )
            pts_e = sdict[f"{best_vk}_disc_umap_euc"]
            c4, cmethod = fit_canonical_pc_c4(pts_e, yc, sub_df["air_yards"].to_numpy())
            sdict["cluster_c4_euc"] = c4.astype(np.int64)
            sdict["summary_json"] = np.array([json.dumps({"models": arch_summaries[arch], "best_variant": best_vk}, ensure_ascii=False)])
            np.savez_compressed(bpath, **sdict)

            sdf = sub_df.copy()
            sdf["pc_c4"] = c4
            kw = {}
            for k, _, _ in PHYS_COLS:
                try:
                    H, p = kruskal(*[sdf.loc[sdf["pc_c4"] == c, k].to_numpy(dtype=np.float64) for c in range(4)])
                except Exception:
                    H, p = 0.0, 1.0
                kw[k] = {"H": round(float(H), 2), "p": round(float(p), 6)}
            cl_list = []
            for c in range(4):
                m = c4 == c
                cdf = sdf.loc[m]
                cl_list.append({
                    **PC_CLUSTER_META[c],
                    "stats": summarize_pc_group(cdf),
                    "within_svf": within_cluster_comp_vs_inc(cdf),
                    "representative_plays": pick_pc_reps(cdf, pts_e[m]),
                })
            cl_rep[arch]["per_tactic"][tid] = {
                "tactic_id": tid,
                "arch": arch,
                "best_variant": best_vk,
                "clustering_method": cmethod,
                "min_cluster_size": int(min((c4 == c).sum() for c in range(4))),
                "kruskal_wallis": kw,
                "clusters": cl_list,
            }
            if tid in DEF_SHELL_IDS:
                pooled_c4[arch][idxs] = c4
                pooled_pts[arch][idxs] = pts_e

        sb = max(t_met[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart"))
        ob = max(t_met[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart"))
        ou = max(t_um[f"orig_{v}"][m]["oof_umap_rbf_roc"] for v in ("global", "scratch", "warmstart") for m in ("tulca_cosine", "tulca_euclidean"))
        print(f"  => Core ROC: Raw={t_met['raw']['roc_auc']:.3f} | Rule={t_met['rule']['roc_auc']:.3f} | SemBest={sb:.3f} | OrigBest={ob:.3f} | OOF-UMAP={ou:.3f} | {time.time()-t0:.1f}s")

    # Macro averages
    print("\n[3/5] Computing macro averages & pooled N=2,492 Pass-Completion cluster summaries...")
    avg_keys = [
        "roc_auc", "pr_auc", "inc_pr_auc", "comp_lift_top10", "inc_lift_top10", "inc_lift_top20",
        "mcc", "youden_j", "balanced_acc", "brier_skill_score", "ece_10bin",
        "unseen_2d_fisher", "unseen_core_mahalanobis", "shift_only_roc", "shift_jitter_roc",
        "bfpar", "process_max_abs_r", "ball_dist_abs_r", "umap_trustworthiness_k15", "oof_umap_rbf_roc", "inc_knn15_lift",
    ]
    for mk in MODEL_ORDER:
        met_rep["macro_averages"][mk] = {
            ak: round(float(np.mean([met_rep["per_tactic"][t][mk][ak] for t in tids if met_rep["per_tactic"][t][mk][ak] is not None])), 4)
            if any(met_rep["per_tactic"][t][mk][ak] is not None for t in tids) else None
            for ak in avg_keys
        }
    for mk in [m for m in MODEL_ORDER if m != "rule"]:
        met_rep["umap_macro_summary"][mk] = {}
        for pipe in ("pre_tulca", "tulca_cosine", "tulca_euclidean"):
            sl = [met_rep["umap_per_tactic"][t][mk][pipe] for t in tids]
            met_rep["umap_macro_summary"][mk][pipe] = {k: round(float(np.mean([s[k] for s in sl])), 4) for k in sl[0].keys()}

    assert (pooled_c4["orig"] >= 0).all() and (pooled_c4["sem"] >= 0).all()
    df_phys["pc_orig_c4"] = pooled_c4["orig"]
    df_phys["pc_sem_c4"] = pooled_c4["sem"]
    df_phys.to_csv(OUT_DIR / "noblitz2492_pass_comp_clusters.csv", index=False)

    for arch in ("orig", "sem"):
        col = f"pc_{arch}_c4"
        kw_p = {}
        for k, _, _ in PHYS_COLS:
            H, p = kruskal(*[df_phys.loc[df_phys[col] == c, k].to_numpy(dtype=np.float64) for c in range(4)])
            kw_p[k] = {"H": round(float(H), 2), "p": round(float(p), 8)}
        cl_list = []
        for c in range(4):
            m = df_phys[col].to_numpy() == c
            cdf = df_phys.loc[m]
            cl_list.append({
                **PC_CLUSTER_META[c],
                "stats": summarize_pc_group(cdf),
                "within_svf": within_cluster_comp_vs_inc(cdf),
                "representative_plays": pick_pc_reps(cdf, pooled_pts[arch][m]),
            })
        cl_rep[arch]["pooled_defense_4"] = {"n_plays": int(len(df_phys)), "kruskal_wallis": kw_p, "clusters": cl_list}

    print("\n=== PASS COMPLETION MACRO AVERAGES (11 TACTICS) ===")
    for mk in MODEL_ORDER:
        m = met_rep["macro_averages"][mk]
        print(f"  {mk:14s} | ROC={m['roc_auc']:.3f} | IncL10={m['inc_lift_top10']:.2f}x | MCC={m['mcc']:.3f} | F={m['unseen_2d_fisher']:.3f} | Shift={m['shift_only_roc']:.3f} | Jit={m['shift_jitter_roc']:.3f} | BFPAR={str(m['bfpar'])} | Proc|r|={str(m['process_max_abs_r'])}")

    print("\n=== POOLED N=2,492 PASS-COMPLETION CLUSTERS (Original D=512) ===")
    for cl in cl_rep["orig"]["pooled_defense_4"]["clusters"]:
        st, ms = cl["stats"], cl["stats"]["means"]
        print(f"  {cl['code']} {cl['name_en']:27s} (n={st['n']:4d}) | Comp={st['comp_rate']*100:4.1f}% | INT={st['int_only_rate']*100:3.1f}% | BD={st['bd_rate']*100:4.1f}% | Trap={st['trap_comp_rate']*100:4.1f}% | EPA={st['mean_epa']:+.2f} | Air={ms['air_yards']:4.1f}yd | Sep={ms['sep_throw_yd']:.2f}->{ms['sep_arrival_yd']:.2f} | VLev={ms['vlev_throw_yd']:+.2f} | Lane={ms['lane_clear_throw_yd']:.2f}")

    print("\n[4/5] Generating 5 publication-grade figures...")
    figs = generate_pcomp_figures(tactics, df_phys, xy_arr, t_thr_all, oy0, met_rep, cl_rep)
    met_rep["figures"] = figs
    cl_rep["figures"] = figs

    (OUT_DIR / "pass_comp_metrics_and_umap_report.json").write_text(json.dumps(met_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "pass_comp_cluster_report.json").write_text(json.dumps(cl_rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[5/5] Registering pcomp_fig1..5 in multi_metrics_11tactics.json...")
    mm = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm["figures"] if not fg["key"].startswith("pcomp_fig")]
    mm["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== PASS COMPLETION STUDY COMPLETE in {time.time() - t_all:.1f}s -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
