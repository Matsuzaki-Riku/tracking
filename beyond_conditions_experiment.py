"""
Systematic Exploration of 11 Differentiating Conditions Beyond Defensive Breakdown
and Pass Completion (`beyond_conditions_experiment.py`).

Categories:
  I.   True Offensive Value & Post-Catch Creation
       - C1_productive_vs_trap_comp   : Among Completions, EPA > 0 vs EPA <= 0 (N=1,693)
       - C2_first_down_conv           : Yards >= YardsToGo (N=2,492)
       - C3_high_yac_ge5_comp         : Among Completions, YAC >= 5yd from pre-arrival only! (N=1,693)
       - C4_positive_epa_all          : All plays, EPA > 0 vs EPA <= 0 (N=2,492)
  II.  Coverage Disguise & Situational Structure
       - C5_safety_shell_rotation     : Post-snap safety shell rotation (N=2,492)
       - C9_personnel_heavy_vs_11     : Heavy (12/21/etc.) vs 11 Personnel (N=2,492)
       - C10_third_down_situation     : 3rd Down vs 1st/2nd Down (N=2,492)
  III. Route Win & Pocket Dynamics
       - C6_vertical_stack_throw      : Pre-throw vertical leverage VLev < 0 (N=2,492)
       - C7_downfield_air_ge10        : Air Yards >= 10yd vs underneath (N=2,492)
       - C8_extended_pocket_scramble  : TTT >= 3.0s or QB Lat Move >= 2.0yd (N=2,492)
  IV.  High-Risk Rare Event (Pooled)
       - C11_interception_vs_inc      : IN (68) vs I (731) among Incompletions (N=799)
       - C11b_interception_vs_all     : IN (68) vs All Other (2,424) (N=2,492)

Evaluates BOTH SSL architectures (`Semantic SA-TDGFormer 32d` & `Original SA-TDGFormer Direct D=512`,
under Global / Scratch / Warm-Start) + `Raw (x,y,s)` + `Rule (8ch)` across all 11 No-Blitz tactics.
Outputs JSON report + 4 publication-grade PNG figures in
`outputs/per_tactic_studio/beyond_conditions_study/`.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import concurrent.futures
import json
import threading

_UMAP_LOCK = threading.Lock()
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
from scipy.stats import gaussian_kde, mannwhitneyu
import seaborn as sns
import tensorly as tl
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC

from noblitz_comprehensive_experiments import prepare_graph_tensors
from per_tactic_umap_study import prep_pre_tulca_features, safe_umap_fit, safe_umap_transform
from same_tactic_deep_retrain_study import extract_4d, get_device, make_model as make_sem_model
from same_tactic_orig_satdgformer_study import extract_orig_4d_and_flat, make_orig_model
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
    compute_lift_at_frac,
    find_youden_threshold,
)
from tulca_analysis import compute_fisher_ratio_2d
from umap_cluster_characteristics_study import PHYS_COLS, cohens_d, draw_field_diagram_panel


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
PCOMP_METRICS_PATH = STUDIO_DIR / "pass_completion_study/pass_comp_metrics_and_umap_report.json"
PHYS_CSV = STUDIO_DIR / "cluster_study/noblitz2492_physical_and_cluster_profiles.csv"

OUT_DIR = STUDIO_DIR / "beyond_conditions_study"
MODEL_ORDER = ["raw", "rule", "sem_global", "sem_scratch", "sem_warmstart", "orig_global", "orig_scratch", "orig_warmstart"]
SHOWCASE_OOF_TACTICS = ("def_2High_Off",)


def build_conditions(z: np.lib.npyio.NpzFile, df_phys: pd.DataFrame) -> List[Dict]:
    xa = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    ni = np.arange(len(df_phys))
    t_thr = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)

    n_deep_t0 = (xa[:, 0, 0, 7:14] >= 10.0).sum(axis=1)
    n_deep_thr = (xa[ni, 0, t_thr, 7:14] >= 12.0).sum(axis=1)
    saf_rot = (n_deep_t0 != np.clip(n_deep_thr, 1, 2)).astype(np.int64)

    yac = df_phys["yards"].to_numpy() - df_phys["air_yards"].to_numpy()
    comp_m = df_phys["is_complete"].to_numpy() == 1
    all_m = np.ones(len(df_phys), dtype=bool)
    pers = z["personnelO"].astype(str)

    conds = [
        ("C1_productive_vs_trap_comp", "I. Value", "Productive vs Trap Comp", "有効パス成功 vs 罠パス成功 (成功限定)", (df_phys["epa"].to_numpy() > 0).astype(np.int64), comp_m, "EPA>0", "Trap(EPA<=0)"),
        ("C2_first_down_conv", "I. Value", "1st Down Conversion", "ファーストダウン更新成否", (df_phys["yards"].to_numpy() >= df_phys["yards_to_go"].to_numpy()).astype(np.int64), all_m, "1st Down", "Short"),
        ("C3_high_yac_ge5_comp", "I. Value", "Future YAC >= 5yd", "キャッチ後YAC>=5yd予測 (到着前のみ)", (yac >= 5.0).astype(np.int64), comp_m, "YAC>=5", "YAC<5"),
        ("C4_positive_epa_all", "I. Value", "Positive EPA (All)", "全プレー効率成否 (EPA>0)", (df_phys["epa"].to_numpy() > 0).astype(np.int64), all_m, "EPA>0", "EPA<=0"),
        ("C5_safety_shell_rotation", "II. Structure", "Safety Shell Rotation", "スナップ後セーフティ回転・偽装", saf_rot, all_m, "Rotated", "Static"),
        ("C6_vertical_stack_throw", "III. Mechanics", "Vert Stack (VLev<0)", "投球前縦スタック突破 (VLev<0)", (df_phys["vlev_throw_yd"].to_numpy() < 0.0).astype(np.int64), all_m, "Stacked", "Capped"),
        ("C7_downfield_air_ge10", "III. Mechanics", "Downfield Air>=10yd", "中深層(Air>=10yd) vs 浅層", (df_phys["air_yards"].to_numpy() >= 10.0).astype(np.int64), all_m, "Air>=10", "Air<10"),
        ("C8_extended_pocket_scramble", "III. Mechanics", "Extended Pocket/Scramble", "ポケット延長・スクランブル展開", ((df_phys["time_to_throw_s"].to_numpy() >= 3.0) | (df_phys["qb_lat_move_yd"].to_numpy() >= 2.0)).astype(np.int64), all_m, "Extended", "On-Sched"),
        ("C9_personnel_heavy_vs_11", "II. Structure", "Heavy vs 11 Personnel", "重厚パーソネル(12/21等) vs 11", (pers != "1 RB, 1 TE, 3 WR").astype(np.int64), all_m, "Heavy", "11 Pers"),
        ("C10_third_down_situation", "II. Structure", "3rd Down vs Early Down", "3rd Down 勝負プレー変容", (df_phys["down"].to_numpy() == 3).astype(np.int64), all_m, "3rd Down", "1st/2nd"),
    ]
    return [
        {"id": cid, "cat": cat, "short": sh, "title_ja": tj, "y": y, "mask": msk, "pos_lbl": pl, "neg_lbl": nl, "prevalence": round(float(y[msk].mean()), 4), "n_total": int(msk.sum()), "n_pos": int(y[msk].sum())}
        for cid, cat, sh, tj, y, msk, pl, nl in conds
    ]


def eval_cv5_fast(
    X_clean: np.ndarray,
    X_shift: np.ndarray,
    X_sj: np.ndarray,
    y: np.ndarray,
    core_max: int = 4,
    seed: int = 42,
) -> Tuple[Dict, np.ndarray]:
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    Xf = np.asarray(X_clean, dtype=np.float32)
    Xsh = np.asarray(X_shift, dtype=np.float32)
    Xsj = np.asarray(X_sj, dtype=np.float32)

    oof_p = np.zeros(N, dtype=np.float64)
    oof_sh = np.zeros(N, dtype=np.float64)
    oof_sj = np.zeros(N, dtype=np.float64)
    oof_pred = np.zeros(N, dtype=np.int64)
    rocs, pca_f, dms = [], [], []

    for tr, te in skf.split(np.zeros(N), y):
        X_tr_s, X_te_s, mu, sd = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(X_tr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
        F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0).astype(np.float32)
        F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0).astype(np.float32)
        F_sh = tl.unfold(tm.transform(((Xsh[te] - mu) / sd).astype(np.float64)), 0).astype(np.float32)
        F_sj = tl.unfold(tm.transform(((Xsj[te] - mu) / sd).astype(np.float64)), 0).astype(np.float32)

        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0).fit(F_tr, y[tr])
        ptr = clf.predict_proba(F_tr)[:, 1]
        pte = clf.predict_proba(F_te)[:, 1]
        oof_p[te] = pte
        oof_sh[te] = clf.predict_proba(F_sh)[:, 1]
        oof_sj[te] = clf.predict_proba(F_sj)[:, 1]
        rocs.append(float(roc_auc_score(y[te], pte)))
        th = find_youden_threshold(y[tr], ptr)
        oof_pred[te] = (pte >= th).astype(np.int64)
        pts_te_pca = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)
        pca_f.append(float(compute_fisher_ratio_2d(pts_te_pca, y[te])))
        dms.append(compute_core_mahalanobis(F_tr, y[tr], F_te, y[te], shrink=0.15))

    # Minority-class lift@10% so imbalanced conditions are fairly compared
    pos_rate = float(y.mean())
    if pos_rate <= 0.5:
        _, min_l10 = compute_lift_at_frac(y, oof_p, 0.10)
    else:
        _, min_l10 = compute_lift_at_frac(1 - y, 1.0 - oof_p, 0.10)
    _, pos_l10 = compute_lift_at_frac(y, oof_p, 0.10)
    tpr = float(((oof_pred == 1) & (y == 1)).sum()) / max(1, int((y == 1).sum()))
    tnr = float(((oof_pred == 0) & (y == 0)).sum()) / max(1, int((y == 0).sum()))

    return {
        "roc_auc": round(float(np.mean(rocs)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y, oof_p)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_p)), 4),
        "minority_lift_top10": round(float(min_l10), 3),
        "pos_lift_top10": round(float(pos_l10), 3),
        "mcc": round(float(matthews_corrcoef(y, oof_pred)), 4),
        "youden_j": round(tpr + tnr - 1.0, 4),
        "unseen_2d_fisher": round(float(np.mean(pca_f)), 4),
        "unseen_core_mahalanobis": round(float(np.mean(dms)), 4),
        "shift_only_roc": round(float(roc_auc_score(y, oof_sh)), 4),
        "shift_jitter_roc": round(float(roc_auc_score(y, oof_sj)), 4),
    }, oof_p


def paired_boot_p(y: np.ndarray, p_m: np.ndarray, p_raw: np.ndarray, n_boot: int = 300, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    diffs = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        diffs.append(roc_auc_score(y[bi], p_m[bi]) - roc_auc_score(y[bi], p_raw[bi]))
    da = np.asarray(diffs)
    return round(float(min(1.0, 2.0 * min(np.mean(da <= 0), np.mean(da >= 0)))), 4)


def fit_full_umap_euc_and_attn(X_4d: np.ndarray, X_tac: np.ndarray, tac_names: List[str], y: np.ndarray, seed: int = 42, compute_pre: bool = False) -> Tuple[Dict, np.ndarray, Optional[np.ndarray]]:
    X_std, _, _, _ = standardize_mode0_stats(X_4d.astype(np.float32))
    tm = fit_tulca_weighted(X_std, y, (0.0, 0.0), (1.0, 1.0), core_max=4)
    F_core = tl.unfold(tm.transform(X_std.astype(np.float64)), 0).astype(np.float32)

    n_nb = min(20, max(8, len(y) // 8))
    um = safe_umap_fit(F_core, n_nb, 0.20, "euclidean", seed=seed)
    pts = orient_and_norm_2d(um.embedding_, y)

    pts_pre = None
    pre_f = None
    if compute_pre:
        F_pre, _ = prep_pre_tulca_features(X_4d, None, max_pca=64, seed=seed)
        pts_pre = orient_and_norm_2d(safe_umap_fit(F_pre, n_nb, 0.25, "cosine", seed=seed).embedding_, y)
        pre_f = round(float(compute_fisher_ratio_2d(pts_pre, y)), 4)

    fisher = float(compute_fisher_ratio_2d(pts, y))
    roc2d = float(roc_auc_score(y, LogisticRegression(max_iter=500, class_weight="balanced").fit(pts, y).predict_proba(pts)[:, 1]))

    k = min(15, max(5, len(y) // 15))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pts)
    _, neigh = nn.kneighbors(pts)
    min_cls = 1 if y.mean() <= 0.5 else 0
    mm = y == min_cls
    min_pur = float((y[neigh[mm, 1:]] == min_cls).mean()) if mm.any() else 0.0
    min_lift = min_pur / (float(mm.mean()) + 1e-9)

    try:
        tw = float(trustworthiness(F_core.astype(np.float64), pts.astype(np.float64), n_neighbors=min(15, max(5, len(y) // 10))))
    except Exception:
        tw = 0.0

    M_pos, M_time = tm.Ms_[0].astype(np.float32), tm.Ms_[1].astype(np.float32)
    ep = np.sum(M_pos ** 2, axis=1)
    et = np.sum(M_time ** 2, axis=1)
    e_pos = (ep / max(ep.sum(), 1e-12)).astype(np.float32)
    e_time = (et / max(et.sum(), 1e-12)).astype(np.float32)
    corrs = compute_weighted_phys_corrs(X_tac, tac_names, pts[:, 0], M_pos, M_time)
    proc_max = max((abs(c["r"]) for c in corrs if c["name"] in PROCESS_CH_NAMES), default=0.0)

    return {
        "umap_fisher_2d": round(fisher, 4),
        "umap_roc_2d": round(roc2d, 4),
        "umap_minority_knn15_lift": round(min_lift, 3),
        "umap_trustworthiness_k15": round(tw, 4),
        "pre_umap_fisher_2d": pre_f,
        "bfpar": round(float(1.0 - e_pos[0]), 4),
        "process_max_abs_r": round(float(proc_max), 4),
        "e_pos": [round(float(v), 5) for v in e_pos],
        "e_time": [round(float(v), 5) for v in e_time],
    }, pts, pts_pre


def eval_oof_umap_euc(X_4d: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, float]:
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_rbf = np.zeros(N, dtype=np.float64)
    fishers, lifts = [], []
    Xf = np.asarray(X_4d, dtype=np.float32)
    min_cls = 1 if y.mean() <= 0.5 else 0
    for fi, (tr, te) in enumerate(skf.split(np.zeros(N), y)):
        X_tr_s, X_te_s, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(X_tr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=4)
        F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0).astype(np.float32)
        F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0).astype(np.float32)
        with _UMAP_LOCK:
            um = safe_umap_fit(F_tr, min(18, max(6, len(tr) // 10)), 0.20, "euclidean", seed=seed + fi)
            ptr = um.embedding_.astype(np.float32)
            pte = safe_umap_transform(um, F_te)
        mu2, sd2 = ptr.mean(axis=0, keepdims=True), ptr.std(axis=0, keepdims=True) + 1e-8
        ptr_n, pte_n = (ptr - mu2) / sd2, (pte - mu2) / sd2
        fishers.append(float(compute_fisher_ratio_2d(pte_n, y[te])))
        try:
            oof_rbf[te] = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed + fi).fit(ptr_n, y[tr]).predict_proba(pte_n)[:, 1]
        except Exception:
            oof_rbf[te] = LogisticRegression(class_weight="balanced").fit(ptr_n, y[tr]).predict_proba(pte_n)[:, 1]
        nn = NearestNeighbors(n_neighbors=min(15, max(5, len(tr) // 15))).fit(ptr_n)
        mm = y[te] == min_cls
        if mm.any():
            _, nb = nn.kneighbors(pte_n[mm])
            lifts.append(float((y[tr][nb] == min_cls).mean()) / (float((y[tr] == min_cls).mean()) + 1e-9))
    return {
        "oof_umap_rbf_roc": round(float(roc_auc_score(y, oof_rbf)), 4),
        "unseen_umap_fisher": round(float(np.mean(fishers)), 4),
        "unseen_minority_lift": round(float(np.mean(lifts)) if lifts else 1.0, 3),
    }


def draw_umap_mini(ax: plt.Axes, pts: np.ndarray, y: np.ndarray, title: str, sub: str, p_lbl: str, n_lbl: str) -> None:
    p0, p1 = pts[y == 0], pts[y == 1]
    if len(p1) >= 12:
        try:
            xx, yy = np.mgrid[pts[:, 0].min() - 0.5:pts[:, 0].max() + 0.5:55j, pts[:, 1].min() - 0.5:pts[:, 1].max() + 0.5:55j]
            zz = np.reshape(gaussian_kde(p1.T, bw_method=0.65)(np.vstack([xx.ravel(), yy.ravel()])).T, xx.shape)
            lv = np.quantile(zz[zz > zz.max() * 0.15], [0.3, 0.6, 0.85])
            ax.contourf(xx, yy, zz, levels=np.unique(lv), cmap="Reds", alpha=0.16, zorder=1)
        except Exception:
            pass
    ax.scatter(p0[:, 0], p0[:, 1], c="#38bdf8", s=13, alpha=0.42, marker="o", lw=0, zorder=2, label=n_lbl)
    ax.scatter(p1[:, 0], p1[:, 1], c="#e11d48", s=24, alpha=0.80, marker="^", edgecolors="white", lw=0.25, zorder=3, label=p_lbl)
    if len(p0) > 0 and len(p1) > 0:
        c0, c1 = p0.mean(axis=0), p1.mean(axis=0)
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], ls="--", lw=1.1, color="#111827", zorder=4)
        ax.scatter([c0[0]], [c0[1]], c="#0284c7", s=72, edgecolor="white", lw=1.1, zorder=5)
        ax.scatter([c1[0]], [c1[1]], c="#9f1239", s=98, marker="*", edgecolor="white", lw=0.8, zorder=6)
    ax.set_title(f"{title}\n{sub}", fontsize=8.4, fontweight="bold", pad=4)
    ax.set_xticks([])
    ax.set_yticks([])


def generate_beyond_figures(
    conds: List[Dict],
    tactics: List[Dict],
    rep: Dict,
    fig2_cache: Dict,
    int_showcase: Dict,
    df_phys: pd.DataFrame,
    xy_arr: np.ndarray,
    oy0: np.ndarray,
) -> List[Dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    tids = [t["id"] for t in tactics]
    slbls = [t["short_label"] for t in tactics]
    cids = [c["id"] for c in conds]
    c_short = {c["id"]: c["short"] for c in conds}

    # ---------------- FIG 1: Grand 12-Condition Leaderboard + Robustness + Matrix ----------------
    fig = plt.figure(figsize=(22.0, 14.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.22, 1.0], wspace=0.26, hspace=0.36)
    fig.suptitle(
        "Grand Benchmark: 10 New Tactical/Outcome Conditions + Defensive Breakdown + Pass Completion (11-Tactic Macro Mean, 5-Fold CV)",
        fontsize=13.8, fontweight="bold", y=0.975,
    )

    # (A) 12-Condition Leaderboard
    ax = fig.add_subplot(gs[0, :])
    lb = rep["grand_12_leaderboard"]
    lb_sorted = sorted(lb, key=lambda r: max(r["raw"], r["rule"], r["sem_best"], r["orig_best"]), reverse=True)
    xl = np.arange(len(lb_sorted))
    bw = 0.20
    ax.bar(xl - 1.5 * bw, [r["raw"] for r in lb_sorted], bw, color="#94a3b8", label="Raw (x,y,s)")
    ax.bar(xl - 0.5 * bw, [r["rule"] for r in lb_sorted], bw, color="#475569", label="Rule (8ch)")
    ax.bar(xl + 0.5 * bw, [r["sem_best"] for r in lb_sorted], bw, color="#0284c7", label="Semantic SA-TDGFormer (32d Best)")
    ax.bar(xl + 1.5 * bw, [r["orig_best"] for r in lb_sorted], bw, color="#10b981", label="Original SA-TDGFormer (D=512 Best)")
    for xi, r in enumerate(lb_sorted):
        peak = max(r["raw"], r["rule"], r["sem_best"], r["orig_best"])
        dlt = max(r["sem_best"], r["orig_best"]) - max(r["raw"], r["rule"])
        col = "#047857" if dlt > 0.005 else ("#b91c1c" if dlt < -0.01 else "#334155")
        ax.text(xi, peak + 0.012, f"{dlt:+.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax.set_xticks(xl)
    ax.set_xticklabels([r["label"] for r in lb_sorted], rotation=18, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("11-Tactic Mean 5-Fold CV ROC-AUC", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) Grand 12-Condition ROC-AUC Leaderboard  (Annotation = Best SSL − max(Raw, Rule))", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper right", ncol=4, fontsize=8.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (B) Noise Robustness Drop (Jitter ROC across 10 new conditions)
    ax = fig.add_subplot(gs[1, 0])
    xj = np.arange(len(cids))
    bwr = 0.20
    ma = rep["macro_by_condition"]
    ax.bar(xj - 1.5 * bwr, [ma[c]["raw"]["shift_jitter_roc"] for c in cids], bwr, color="#94a3b8", label="Raw Jitter")
    ax.bar(xj - 0.5 * bwr, [ma[c]["rule"]["shift_jitter_roc"] for c in cids], bwr, color="#475569", label="Rule Jitter")
    ax.bar(xj + 0.5 * bwr, [ma[c]["sem_global"]["shift_jitter_roc"] for c in cids], bwr, color="#0284c7", label="Sem Glob Jitter")
    ax.bar(xj + 1.5 * bwr, [ma[c]["orig_global"]["shift_jitter_roc"] for c in cids], bwr, color="#10b981", label="Orig Glob Jitter")
    ax.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax.set_xticks(xj)
    ax.set_xticklabels([c_short[c] for c in cids], rotation=28, ha="right", fontsize=8.2)
    ax.set_ylim(0.45, 1.00)
    ax.set_ylabel("Shift+Jitter (±3+1yd) ROC-AUC", fontsize=9.6, fontweight="bold")
    ax.set_title("(B) Robustness Under Translation + Sensor Jitter (10 New Conditions)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (C) 10 New Conditions x 11 Tactics Best-Model & ROC Heatmap
    ax = fig.add_subplot(gs[1, 1])
    hmat = np.zeros((len(cids), len(tids)))
    ann = np.empty((len(cids), len(tids)), dtype=object)
    for r, cid in enumerate(cids):
        for c, tid in enumerate(tids):
            tm = rep["per_condition"][cid]["per_tactic"][tid]
            cands = {
                "R": max(tm["raw"]["roc_auc"], tm["rule"]["roc_auc"]),
                "S": max(tm[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
                "O": max(tm[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
            }
            wk = max(cands, key=cands.get)
            hmat[r, c] = cands[wk]
            ann[r, c] = f"{wk}\n{cands[wk]:.2f}"
    sns.heatmap(hmat, annot=ann, fmt="", cmap="YlGnBu", vmin=0.52, vmax=0.95,
                xticklabels=slbls, yticklabels=[c_short[c] for c in cids], ax=ax,
                linewidths=0.4, linecolor="white", annot_kws={"fontsize": 6.4, "fontweight": "bold"},
                cbar_kws={"label": "Best 5-Fold ROC-AUC"})
    ax.tick_params(axis="x", rotation=32, labelsize=7.7)
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_title("(C) Best Model Winner Matrix (O=Orig D512, S=Semantic 32d, R=Raw/Rule)", fontsize=10.6, fontweight="bold")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.915, bottom=0.105)
    p1 = OUT_DIR / "beyond_fig1_12conditions_grand_leaderboard.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)

    # ---------------- FIG 2: 6 Headline New Conditions x 4 UMAP Stages ----------------
    show_c = [
        ("C1_productive_vs_trap_comp", "def_2High_Off"),
        ("C2_first_down_conv", "off_3x1_Trips"),
        ("C3_high_yac_ge5_comp", "off_3x1_Trips"),
        ("C5_safety_shell_rotation", "def_2High_Off"),
        ("C6_vertical_stack_throw", "def_2High_Off"),
        ("C8_extended_pocket_scramble", "off_3x1_Trips"),
    ]
    fig, axes = plt.subplots(len(show_c), 4, figsize=(20.5, 22.0))
    fig.suptitle(
        "UMAP Visual Separation Gallery: 6 New Tactical Conditions Beyond Breakdown & Pass Completion\n"
        "Blue Circles = Class 0 | Crimson Triangles = Class 1 (Positive Event) | Contours = Class 1 KDE Density",
        fontsize=13.8, fontweight="bold", y=0.985,
    )
    cols_lbl = [
        "1. Raw Direct UMAP\n(No TULCA)",
        "2. Raw + 4D TULCA\n+ Euclidean UMAP",
        "3. Semantic (32d)\n+ 4D TULCA + UMAP",
        "4. Original (D=512)\n+ 4D TULCA + UMAP",
    ]
    c_map = {c["id"]: c for c in conds}
    for r, (cid, tid) in enumerate(show_c):
        ent = fig2_cache[(cid, tid)]
        co = c_map[cid]
        y_s = ent["y"]
        pans = [
            (ent["raw_pre"], f"F={ent['raw_pre_f']:.2f} | No TULCA", "Raw Pre"),
            (ent["raw_pts"], f"F={ent['raw_f']:.2f} | Lift={ent['raw_l']:.2f}x | ROC={ent['raw_roc']:.3f}", "Raw+TULCA"),
            (ent["sem_pts"], f"F={ent['sem_f']:.2f} | Lift={ent['sem_l']:.2f}x | ROC={ent['sem_roc']:.3f}", f"Sem {ent['sem_vk'][:4]}"),
            (ent["ori_pts"], f"F={ent['ori_f']:.2f} | Lift={ent['ori_l']:.2f}x | ROC={ent['ori_roc']:.3f}", f"Orig {ent['ori_vk'][:4]}"),
        ]
        for c, (pts, sub, tag) in enumerate(pans):
            ax = axes[r, c]
            draw_umap_mini(ax, pts, y_s, tag, sub, co["pos_lbl"], co["neg_lbl"])
            if c == 0:
                ax.set_ylabel(f"{co['short']}\n[{tid.replace('def_','').replace('off_','')}]\nN={len(y_s)}, P={int(y_s.sum())}", fontsize=8.8, fontweight="bold", labelpad=8)
            if r == 0:
                ax.text(0.5, 1.24, cols_lbl[c], transform=ax.transAxes, ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.905, bottom=0.025, wspace=0.14, hspace=0.30)
    p2 = OUT_DIR / "beyond_fig2_umap_gallery_6new_conditions.png"
    fig.savefig(p2, dpi=210)
    plt.close(fig)

    # ---------------- FIG 3: Attention Shifts Across 10 Conditions + Interception Study ----------------
    fig, axes = plt.subplots(2, 2, figsize=(21.0, 12.2))
    fig.suptitle(
        "Where TULCA Looks Across 10 New Conditions (Orig D=512 Attention) & Rare Event Study: Interception vs Incompletion (N=799)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    # (A) M_time heatmap
    mt = np.array([rep["per_condition"][c]["mean_orig_e_time"] for c in cids])
    sns.heatmap(mt, cmap="YlGnBu", ax=axes[0, 0], xticklabels=[f"T{i}" for i in range(1, 17)], yticklabels=[c_short[c] for c in cids],
                linewidths=0.3, linecolor="white", cbar_kws={"label": "Normalized Energy"})
    axes[0, 0].set_title("(A) Temporal Attention Shift (M_time: T1=Snap -> T16=Arrival)", fontsize=10.8, fontweight="bold")

    # (B) M_pos heatmap
    mp = np.array([rep["per_condition"][c]["mean_orig_e_pos"] for c in cids])
    nnms = ["Ball", "QB", "O1", "O2", "O3", "O4", "O5", "D1", "D2", "D3", "D4", "D5", "D6", "D7"]
    sns.heatmap(mp, cmap="Magma_r" if False else "OrRd", ax=axes[0, 1], xticklabels=nnms, yticklabels=[c_short[c] for c in cids],
                linewidths=0.3, linecolor="white", cbar_kws={"label": "Normalized Energy"})
    axes[0, 1].set_title("(B) Spatial Node Attention Shift (M_pos: 14 Graph Nodes)", fontsize=10.8, fontweight="bold")

    # (C) Interception vs Incomplete UMAP (Orig Global D=512)
    ax = axes[1, 0]
    ic = rep["pooled_c11_interception"]["vs_incompletion"]
    draw_umap_mini(
        ax,
        np.asarray(int_showcase["orig_pts"], dtype=np.float32),
        np.asarray(int_showcase["y_in"], dtype=np.int64),
        "C11: Interception (IN=68) vs Incomplete (I=731) — Orig Global (D=512)",
        f"5-Fold ROC: Raw={ic['raw']['roc_auc']:.3f} | Rule={ic['rule']['roc_auc']:.3f} | Sem={ic['sem_global']['roc_auc']:.3f} | Orig={ic['orig_global']['roc_auc']:.3f} (OOF-UMAP={ic['orig_global']['oof_umap_rbf_roc']:.3f})",
        "INT (n=68)", "Incomplete (n=731)",
    )
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)

    # (D) Interception vs Incomplete Physical Drivers (Cohen's d)
    ax = axes[1, 1]
    drvs = sorted(ic["physical_drivers_in_vs_i"], key=lambda r: abs(r["cohens_d"]), reverse=True)[:12]
    yp = np.arange(len(drvs))
    ax.barh(yp, [d["cohens_d"] for d in drvs], color=["#e11d48" if d["cohens_d"] > 0 else "#0284c7" for d in drvs])
    ax.axvline(0.0, color="#111827", lw=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels([d["label"] for d in drvs], fontsize=8.4, fontweight="bold")
    ax.invert_yaxis()
    for i, d in enumerate(drvs):
        st = "**" if d["p_val"] < 0.01 else ("*" if d["p_val"] < 0.05 else "")
        ax.text(d["cohens_d"] + (0.015 if d["cohens_d"] >= 0 else -0.015), i, f"{d['cohens_d']:+.2f}{st}",
                va="center", ha="left" if d["cohens_d"] >= 0 else "right", fontsize=7.6, fontweight="bold")
    ax.set_xlabel("Cohen's d (INT − Incomplete)", fontsize=9.5, fontweight="bold")
    ax.set_title("(D) Physical Drivers Turning an Incompletion into an INT (*p<0.05, **p<0.01)", fontsize=10.6, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0.015, 1, 0.935])
    p3 = OUT_DIR / "beyond_fig3_attention_shifts_and_interception_study.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)

    # ---------------- FIG 4: Future YAC & Productive-vs-Trap Mechanisms + Field Archetypes ----------------
    fig, axes = plt.subplots(2, 2, figsize=(21.0, 11.4))
    fig.suptitle(
        "Mechanisms Behind Future Post-Catch YAC (C3, Pre-Arrival Only!) & Productive vs Trap Completions (C1)",
        fontsize=13.6, fontweight="bold", y=0.975,
    )
    for pi, (cid, ttl, col_pos, col_neg) in enumerate([
        ("C3_high_yac_ge5_comp", "(A) C3: Pre-Arrival Drivers of Future YAC >= 5yd (Among Catches)", "#10b981", "#64748b"),
        ("C1_productive_vs_trap_comp", "(B) C1: Productive (EPA>0) vs Trap (EPA<=0) Completions", "#0284c7", "#f59e0b"),
    ]):
        ax = axes[0, pi]
        drs = sorted(rep["per_condition"][cid]["pooled_drivers"], key=lambda r: abs(r["cohens_d"]), reverse=True)[:10]
        yp = np.arange(len(drs))
        ax.barh(yp, [d["cohens_d"] for d in drs], color=[col_pos if d["cohens_d"] > 0 else col_neg for d in drs])
        ax.axvline(0.0, color="#111827", lw=1.0)
        ax.set_yticks(yp)
        ax.set_yticklabels([d["label"] for d in drs], fontsize=8.4, fontweight="bold")
        ax.invert_yaxis()
        for i, d in enumerate(drs):
            st = "**" if d["p_val"] < 0.01 else ("*" if d["p_val"] < 0.05 else "")
            ax.text(d["cohens_d"] + (0.015 if d["cohens_d"] >= 0 else -0.015), i, f"{d['cohens_d']:+.2f}{st}",
                    va="center", ha="left" if d["cohens_d"] >= 0 else "right", fontsize=7.6, fontweight="bold")
        ax.set_xlabel("Cohen's d (Class 1 − Class 0)", fontsize=9.4, fontweight="bold")
        ax.set_title(ttl, fontsize=10.6, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    # Bottom 2 1:1 NFL field diagrams: High YAC play & Safety Shell Rotation play
    comp_df = df_phys[df_phys["is_complete"] == 1].copy()
    comp_df["yac"] = comp_df["yards"] - comp_df["air_yards"]
    row_yac = comp_df.sort_values("yac", ascending=False).iloc[3]  # dramatic clean YAC play
    t_thr_all = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)
    draw_field_diagram_panel(
        axes[1, 0], row_yac, xy_arr, t_thr_all, float(oy0[int(row_yac["row_idx"])]),
        f"(C) C3 High-YAC Archetype: W{int(row_yac['week'])} {row_yac['off_team']} vs {row_yac['def_team']} (Air {row_yac['air_yards']:.1f} -> {row_yac['yards']:.1f}yd, YAC +{row_yac['yac']:.1f}yd)",
        f"EPA {row_yac['epa']:+.2f} | SepArr {row_yac['sep_arrival_yd']:.1f}yd | RecSpdArr {row_yac['rec_speed_arrival_yd_s']:.1f}yd/s | No post-catch frames fed!",
    )

    c5_y = next(c["y"] for c in conds if c["id"] == "C5_safety_shell_rotation")
    rot_df = df_phys[(c5_y == 1) & (df_phys["def_shell"].str.startswith("2High"))]
    row_rot = rot_df.iloc[12]
    draw_field_diagram_panel(
        axes[1, 1], row_rot, xy_arr, t_thr_all, float(oy0[int(row_rot["row_idx"])]),
        f"(D) C5 Safety Rotation Disguise: W{int(row_rot['week'])} {row_rot['off_team']} vs {row_rot['def_team']} ({row_rot['pass_result']} {row_rot['yards']:.1f}yd)",
        f"Pre-Snap {row_rot['def_shell']} -> Post-Snap Rotation | EPA {row_rot['epa']:+.2f} | TTT {row_rot['time_to_throw_s']:.2f}s | VLev {row_rot['vlev_throw_yd']:+.1f}yd",
    )

    fig.tight_layout(rect=[0, 0.015, 1, 0.935])
    p4 = OUT_DIR / "beyond_fig4_future_yac_and_trap_completion_mechanisms.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)

    return [
        {"key": "beyond_fig1", "title": "[新条件11種] 全12条件ランキング・ノイズ耐性・勝者ヒートマップ", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "beyond_fig2", "title": "[新条件11種] 代表6条件 UMAP 分離ギャラリー", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "beyond_fig3", "title": "[新条件11種] 時空間注意シフト & INT vs 不成功 (C11) 解析", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "beyond_fig4", "title": "[新条件11種] 到着前からの未来YAC予測 & 罠パス/偽装回転メカニズム", "file": str(p4.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== 11 New Conditions Beyond Breakdown & Pass Completion | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    x_clean = z["data"].astype(np.float32)
    x_shift = np.load(SHIFT_NPZ)["data"].astype(np.float32)
    x_sj = np.load(SJ_NPZ)["data"].astype(np.float32)
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)
    tactics = define_tactics(z)
    tids = [t["id"] for t in tactics]
    df_phys = pd.read_csv(PHYS_CSV)
    conds = build_conditions(z, df_phys)

    print("[1/4] Preparing Clean/Shift/Jitter bundles & Global SSL extractions...")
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

    rep: Dict = {
        "meta": {"num_new_conditions": len(conds) + 1, "num_tactics": len(tactics), "n_total": int(len(df_phys))},
        "conditions_catalog": [{k: c[k] for k in ("id", "cat", "short", "title_ja", "pos_lbl", "neg_lbl", "prevalence", "n_total", "n_pos")} for c in conds],
        "per_condition": {c["id"]: {"per_tactic": {}, "oof_umap_showcase": {}, "full_umap_best": {}, "pooled_drivers": []} for c in conds},
        "macro_by_condition": {},
        "pooled_c11_interception": {},
        "grand_12_leaderboard": [],
        "figures": [],
    }
    fig2_targets = {
        ("C1_productive_vs_trap_comp", "def_2High_Off"),
        ("C2_first_down_conv", "off_3x1_Trips"),
        ("C3_high_yac_ge5_comp", "off_3x1_Trips"),
        ("C5_safety_shell_rotation", "def_2High_Off"),
        ("C6_vertical_stack_throw", "def_2High_Off"),
        ("C8_extended_pocket_scramble", "off_3x1_Trips"),
    }
    fig2_cache: Dict = {}
    orig_et_acc: Dict[str, List] = {c["id"]: [] for c in conds}
    orig_ep_acc: Dict[str, List] = {c["id"]: [] for c in conds}

    # Compute pooled physical drivers for each condition
    for co in conds:
        sub_p = df_phys.loc[co["mask"]].copy()
        yv = co["y"][co["mask"]]
        drvs = []
        for k, lbl, grp in PHYS_COLS:
            va, vb = sub_p.loc[yv == 1, k].to_numpy(float), sub_p.loc[yv == 0, k].to_numpy(float)
            pv = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue) if (len(va) >= 5 and len(vb) >= 5) else 1.0
            drvs.append({"key": k, "label": lbl, "cohens_d": round(cohens_d(va, vb), 3), "p_val": round(pv, 5), "pos_mean": round(float(va.mean()), 3), "neg_mean": round(float(vb.mean()), 3)})
        rep["per_condition"][co["id"]]["pooled_drivers"] = drvs

    print("[2/4] Evaluating 10 conditions x 11 tactics x 8 models (880 5-Fold CVs)...")
    for ti, td in enumerate(tactics):
        t0 = time.time()
        tid, idxs = td["id"], td["idxs"]
        print(f"\n[{ti+1:2d}/11] {tid} (N={len(idxs)})")

        # Extract Semantic & Original scratch/warmstart ONCE per tactic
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

        m_tensors = {
            "raw": (X_raw_c[idxs], X_raw_sh[idxs], X_raw_sj[idxs]),
            "rule": (X_rule_c[idxs], X_rule_sh[idxs], X_rule_sj[idxs]),
            "sem_global": (Xs_g_c[idxs], Xs_g_sh[idxs], Xs_g_sj[idxs]),
            "sem_scratch": (Xs_s_c, Xs_s_sh, Xs_s_sj),
            "sem_warmstart": (Xs_w_c, Xs_w_sh, Xs_w_sj),
            "orig_global": (Xo_g_c[idxs], Xo_g_sh[idxs], Xo_g_sj[idxs]),
            "orig_scratch": (Xo_s_c, Xo_s_sh, Xo_s_sj),
            "orig_warmstart": (Xo_w_c, Xo_w_sh, Xo_w_sj),
        }
        X_tac_local = X_rule_c[idxs]

        # Run ONLY pure numpy/sklearn 5-Fold CV in parallel across models (zero numba/UMAP lock!)
        for ci, co in enumerate(conds):
            tc0 = time.time()
            cid = co["id"]
            lmask = co["mask"][idxs]
            lidx = np.flatnonzero(lmask)
            yc = co["y"][idxs][lidx]

            def _run_model(mk: str):
                xc, xsh, xsj = m_tensors[mk]
                met, oof_p = eval_cv5_fast(xc[lidx], xsh[lidx], xsj[lidx], yc, core_max=4, seed=42)
                return mk, met, oof_p

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                m_outs = list(ex.map(_run_model, MODEL_ORDER))

            t_res = {}
            oof_raw = next(op for mk, _, op in m_outs if mk == "raw")
            for mk, met, oof_p in m_outs:
                met["pval_vs_raw"] = None if mk == "raw" else paired_boot_p(yc, oof_p, oof_raw, n_boot=200, seed=42)
                t_res[mk] = met

            sem_best_k = max(("sem_global", "sem_scratch", "sem_warmstart"), key=lambda k: t_res[k]["roc_auc"])
            ori_best_k = max(("orig_global", "orig_scratch", "orig_warmstart"), key=lambda k: t_res[k]["roc_auc"])

            want_f2 = (cid, tid) in fig2_targets
            ur, pts_r, pts_r_pre = fit_full_umap_euc_and_attn(m_tensors["raw"][0][lidx], X_tac_local[lidx], tac_names, yc, compute_pre=want_f2)
            us, pts_s, _ = fit_full_umap_euc_and_attn(m_tensors[sem_best_k][0][lidx], X_tac_local[lidx], tac_names, yc, compute_pre=False)
            uo, pts_o, _ = fit_full_umap_euc_and_attn(m_tensors[ori_best_k][0][lidx], X_tac_local[lidx], tac_names, yc, compute_pre=False)

            rep["per_condition"][cid]["per_tactic"][tid] = t_res
            orig_et_acc[cid].append(uo["e_time"])
            orig_ep_acc[cid].append(uo["e_pos"])
            rep["per_condition"][cid]["full_umap_best"][tid] = {
                "raw": {k: v for k, v in ur.items() if k not in ("e_pos", "e_time")},
                "sem_best": {"variant": sem_best_k, **{k: v for k, v in us.items() if k not in ("e_pos", "e_time")}},
                "orig_best": {"variant": ori_best_k, **{k: v for k, v in uo.items() if k not in ("e_pos", "e_time")}},
            }
            if tid in SHOWCASE_OOF_TACTICS:
                rep["per_condition"][cid]["oof_umap_showcase"][tid] = {
                    "raw": eval_oof_umap_euc(m_tensors["raw"][0][lidx], yc),
                    sem_best_k: eval_oof_umap_euc(m_tensors[sem_best_k][0][lidx], yc),
                    ori_best_k: eval_oof_umap_euc(m_tensors[ori_best_k][0][lidx], yc),
                }
            if want_f2:
                fig2_cache[(cid, tid)] = {
                    "y": yc,
                    "raw_pre": pts_r_pre, "raw_pre_f": ur["pre_umap_fisher_2d"],
                    "raw_pts": pts_r, "raw_f": ur["umap_fisher_2d"], "raw_l": ur["umap_minority_knn15_lift"], "raw_roc": t_res["raw"]["roc_auc"],
                    "sem_pts": pts_s, "sem_f": us["umap_fisher_2d"], "sem_l": us["umap_minority_knn15_lift"], "sem_roc": t_res[sem_best_k]["roc_auc"], "sem_vk": sem_best_k[4:],
                    "ori_pts": pts_o, "ori_f": uo["umap_fisher_2d"], "ori_l": uo["umap_minority_knn15_lift"], "ori_roc": t_res[ori_best_k]["roc_auc"], "ori_vk": ori_best_k[5:],
                }
            print(f"    [{ci+1:2d}/10] {co['short']:25s} Raw={t_res['raw']['roc_auc']:.3f} Rule={t_res['rule']['roc_auc']:.3f} Sem={t_res[sem_best_k]['roc_auc']:.3f} Orig={t_res[ori_best_k]['roc_auc']:.3f} ({time.time()-tc0:.1f}s)", flush=True)

        (OUT_DIR / "beyond_conditions_report.partial.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

        print(f"  done in {time.time()-t0:.1f}s")

    # Macro averages across 11 tactics + mean attention
    mkeys_avg = ["roc_auc", "pr_auc", "minority_lift_top10", "pos_lift_top10", "mcc", "youden_j", "unseen_2d_fisher", "unseen_core_mahalanobis", "shift_only_roc", "shift_jitter_roc"]
    print("\n=== MACRO AVERAGES ACROSS 11 TACTICS (10 NEW CONDITIONS) ===")
    for co in conds:
        cid = co["id"]
        rep["per_condition"][cid]["mean_orig_e_time"] = np.round(np.mean(orig_et_acc[cid], axis=0), 5).tolist()
        rep["per_condition"][cid]["mean_orig_e_pos"] = np.round(np.mean(orig_ep_acc[cid], axis=0), 5).tolist()
        rep["macro_by_condition"][cid] = {}
        for mk in MODEL_ORDER:
            rep["macro_by_condition"][cid][mk] = {ak: round(float(np.mean([rep["per_condition"][cid]["per_tactic"][t][mk][ak] for t in tids])), 4) for ak in mkeys_avg}
        mm = rep["macro_by_condition"][cid]
        sb = max(mm[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart"))
        ob = max(mm[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart"))
        print(f"  {co['short']:26s} | Raw={mm['raw']['roc_auc']:.3f} | Rule={mm['rule']['roc_auc']:.3f} | SemBest={sb:.3f} | OrigBest={ob:.3f} | Jit(O/S/Ru)={mm['orig_global']['shift_jitter_roc']:.3f}/{mm['sem_global']['shift_jitter_roc']:.3f}/{mm['rule']['shift_jitter_roc']:.3f}")

    # ---------------- Pooled C11: Interception vs Incomplete (N=799) & vs All (N=2,492) ----------------
    print("\n[3/4] Running pooled C11 Interception study (IN=68 vs I=731, and IN vs All)...")
    pr_arr = z["passResult"].astype(str)
    inc_idx = np.flatnonzero(np.isin(pr_arr, ["I", "IN"]))
    y_in_inc = (pr_arr[inc_idx] == "IN").astype(np.int64)
    y_in_all = (pr_arr == "IN").astype(np.int64)

    int_showcase = {"y_in": y_in_inc}
    for sub_key, idxs_u, y_u in [("vs_incompletion", inc_idx, y_in_inc), ("vs_all_plays", np.arange(len(pr_arr)), y_in_all)]:
        res_u = {}
        for mk, Xc, Xsh, Xsj in [
            ("raw", X_raw_c[idxs_u], X_raw_sh[idxs_u], X_raw_sj[idxs_u]),
            ("rule", X_rule_c[idxs_u], X_rule_sh[idxs_u], X_rule_sj[idxs_u]),
            ("sem_global", Xs_g_c[idxs_u], Xs_g_sh[idxs_u], Xs_g_sj[idxs_u]),
            ("orig_global", Xo_g_c[idxs_u], Xo_g_sh[idxs_u], Xo_g_sj[idxs_u]),
        ]:
            mm, _ = eval_cv5_fast(Xc, Xsh, Xsj, y_u, core_max=4, seed=42)
            oo = eval_oof_umap_euc(Xc, y_u, seed=42)
            uu, pts_u, _ = fit_full_umap_euc_and_attn(Xc, X_rule_c[idxs_u], tac_names, y_u, seed=42)
            res_u[mk] = {**mm, **oo, "umap_fisher_2d": uu["umap_fisher_2d"], "umap_minority_knn15_lift": uu["umap_minority_knn15_lift"]}
            if sub_key == "vs_incompletion" and mk == "orig_global":
                int_showcase["orig_pts"] = pts_u
        rep["pooled_c11_interception"][sub_key] = res_u

    # Physical drivers IN vs I
    sub_inc = df_phys.iloc[inc_idx]
    drv_int = []
    for k, lbl, _ in PHYS_COLS:
        va, vb = sub_inc.loc[y_in_inc == 1, k].to_numpy(float), sub_inc.loc[y_in_inc == 0, k].to_numpy(float)
        pv = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
        drv_int.append({"key": k, "label": lbl, "cohens_d": round(cohens_d(va, vb), 3), "p_val": round(pv, 5), "in_mean": round(float(va.mean()), 3), "i_mean": round(float(vb.mean()), 3)})
    rep["pooled_c11_interception"]["vs_incompletion"]["physical_drivers_in_vs_i"] = drv_int
    print("  C11 IN vs I ROC:", {k: rep["pooled_c11_interception"]["vs_incompletion"][k]["roc_auc"] for k in ("raw", "rule", "sem_global", "orig_global")})

    # Grand 12-Condition Leaderboard (10 new + Breakdown + Pass Completion)
    bd_mm = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))["macro_averages"]["all_11"]
    pc_mm = json.loads(PCOMP_METRICS_PATH.read_text(encoding="utf-8"))["macro_averages"]
    rep["grand_12_leaderboard"].append({
        "id": "REF_breakdown", "label": "[Ref] Def Breakdown",
        "raw": bd_mm["raw"]["roc_auc"], "rule": bd_mm["rule"]["roc_auc"],
        "sem_best": max(bd_mm[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
        "orig_best": max(bd_mm[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
    })
    rep["grand_12_leaderboard"].append({
        "id": "REF_pass_comp", "label": "[Ref] Pass Completion",
        "raw": pc_mm["raw"]["roc_auc"], "rule": pc_mm["rule"]["roc_auc"],
        "sem_best": max(pc_mm[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
        "orig_best": max(pc_mm[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
    })
    for co in conds:
        mm = rep["macro_by_condition"][co["id"]]
        rep["grand_12_leaderboard"].append({
            "id": co["id"], "label": co["short"],
            "raw": mm["raw"]["roc_auc"], "rule": mm["rule"]["roc_auc"],
            "sem_best": max(mm[f"sem_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
            "orig_best": max(mm[f"orig_{v}"]["roc_auc"] for v in ("global", "scratch", "warmstart")),
        })

    print("\n[4/4] Generating 4 publication-grade figures & saving report...")
    figs = generate_beyond_figures(conds, tactics, rep, fig2_cache, int_showcase, df_phys, xy_arr, oy0)
    rep["figures"] = figs

    rep_path = OUT_DIR / "beyond_conditions_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    mm_full = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm_full["figures"] if not fg["key"].startswith("beyond_fig")]
    mm_full["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm_full, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== ALL 11 NEW CONDITIONS COMPLETE in {time.time() - t_all:.1f}s -> {rep_path} ===")


if __name__ == "__main__":
    main()
