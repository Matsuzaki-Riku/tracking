"""
Per-Tactic Proposed Semantic SA-TDGFormer (32d) Training + Unified 5-Axis / 14-Metric
Evaluation Suite Across All 11 No-Blitz Tactics (`train_semantic_and_metrics_11tactics.py`).

1. Trains (or reuses 4 existing checkpoints) Proposed Semantic SA-TDGFormer (`ConfigurableSemanticSSL`:
   8ch relational features + 4ch dynamic distance edges + 0.8s future delta prediction, 32d bottleneck)
   across all 11 No-Blitz tactics (3 Offense + 4 Defense + 4 Exact Matchups) under BOTH:
     - Tactic-Scratch SSL (`epochs=50, lr=1.2e-3`)
     - Warm-Start Tactic SSL (`epochs=30, lr=3.0e-4` from Global Semantic SSL)
   Saves `outputs/per_tactic_studio/models_semantic/{tactic_id}/{summary.json, tulca_bundle.npz}`.

2. Re-extracts Original SA-TDGFormer (raw (x,y,s) -> 512d) from the saved 22 .pt checkpoints + Global ckpt
   on Clean, Shift-Only (±3yd), and Shift+Jitter (±3yd + ±1yd/frame).

3. Evaluates ALL 8 models × ALL 11 tactics strictly leak-free (5-Fold Stratified CV):
     [raw, rule, sem_global, sem_scratch, sem_warmstart, orig_global, orig_scratch, orig_warmstart]
   using the unified 5-Axis / 14-Metric framework:
     - Axis I   (Ranking)     : ROC-AUC (+95% bootstrap CI & paired p vs Raw), PR-AUC, Precision@Top10%, Lift@Top10%, Lift@Top20%
     - Axis II  (Decision)    : MCC, Youden's J, Balanced Acc, Macro-F1 (zero-leak train-fold Youden threshold)
     - Axis III (Calibration) : Brier Score, Brier Skill Score (BSS), ECE (10-bin) (zero-leak Platt calibration)
     - Axis IV  (Geometry)    : Unseen 2D Fisher, Unseen Core Mahalanobis D_M (shrinkage), Manifold Trustworthiness T_15 (PCA & UMAP)
     - Axis V   (Robust/Pure) : Shift-Only ROC (±3yd), Shift+Jitter ROC (±3yd+1yd), Ball-Free Player Attention Ratio (BFPAR), Process-Max |r|

4. Generates 3 publication-grade figures in `outputs/per_tactic_studio/figures/` and saves:
     - `outputs/per_tactic_studio/master_semantic_studio_report.json`
     - `outputs/per_tactic_studio/multi_metrics_11tactics.json`
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorly as tl
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from noblitz_comprehensive_experiments import prepare_graph_tensors
from same_tactic_deep_retrain_study import (
    extract_4d,
    get_device,
    make_model as make_sem_model,
    train_ssl_model as train_sem_ssl,
)
from same_tactic_orig_satdgformer_study import (
    extract_orig_4d_and_flat,
    make_orig_model,
)
from train_per_tactic_tulca_studio import (
    define_tactics,
    fit_tulca_weighted,
    process_model_variant,
    standardize_mode0_stats,
)
from tulca_analysis import compute_fisher_ratio_2d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
SHIFT_NPZ = BASE_DIR / "outputs/same_tactic_orig_satdgformer/cache/noblitz_shift_only_3yd.npz"
SJ_NPZ = BASE_DIR / "outputs/same_tactic_deep_retrain/cache/noblitz_noisy_shift_jitter.npz"

PREV_SEM_DIR = BASE_DIR / "outputs/same_tactic_deep_retrain"
PREV_SEM_GLOBAL_CKPT = PREV_SEM_DIR / "checkpoints/global_noblitz_ssl.pt"

PREV_ORIG_DIR = BASE_DIR / "outputs/same_tactic_orig_satdgformer"
PREV_ORIG_GLOBAL_CKPT = PREV_ORIG_DIR / "checkpoints/orig_global_noblitz_ssl.pt"

STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
ORIG_CKPT_DIR = STUDIO_DIR / "checkpoints"
ORIG_MODELS_DIR = STUDIO_DIR / "models"
SEM_CKPT_DIR = STUDIO_DIR / "checkpoints_semantic"
SEM_MODELS_DIR = STUDIO_DIR / "models_semantic"
FIG_DIR = STUDIO_DIR / "figures"

PROCESS_CH_NAMES = {"spatial_pressure", "nearest_opp_cushion", "opp_closing_speed", "pass_lane_occlusion"}
DEF_SHELL_TACTIC_IDS = ["def_1High_Press", "def_1High_Off", "def_2High_Press", "def_2High_Off"]

METRIC_CATALOG = [
    {"key": "roc_auc", "axis": "Axis I: ランキング識別", "name": "5-Fold ROC-AUC", "symbol": "AUC_ROC", "formula": "P(s_+ > s_-)", "range": "[0, 1]", "higher_is_better": True, "is_new": False, "desc": "クラス不均衡に不変な全閾値平均の順位識別力。ランダム=0.50。"},
    {"key": "pr_auc", "axis": "Axis I: ランキング識別", "name": "5-Fold PR-AUC (AP)", "symbol": "AP", "formula": "Σ (R_n - R_{n-1}) P_n", "range": "[0, 1]", "higher_is_better": True, "is_new": False, "desc": "希少な守備崩壊(14〜19%)に対する適合率重視の識別力。ランダム=正例率π。"},
    {"key": "lift_top10", "axis": "Axis I: ランキング識別", "name": "Lift@Top-10%", "symbol": "Lift@10%", "formula": "Precision@10% / π", "range": "[0, 1/π]", "higher_is_better": True, "is_new": True, "desc": "AIスコア上位10%だけスカウティングした際、ランダム視聴の何倍の崩壊を発見できるか。"},
    {"key": "prec_top10", "axis": "Axis I: ランキング識別", "name": "Precision@Top-10%", "symbol": "P@10%", "formula": "TP@10% / K_{10%}", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "AIスコア上位10%プレーのうち実際に守備崩壊である割合。"},
    {"key": "lift_top20", "axis": "Axis I: ランキング識別", "name": "Lift@Top-20%", "symbol": "Lift@20%", "formula": "Precision@20% / π", "range": "[0, 1/π]", "higher_is_better": True, "is_new": True, "desc": "上位20%プレーでの崩壊発見倍率。コーチの映像確認効率に直結。"},
    {"key": "mcc", "axis": "Axis II: 不均衡決定性能", "name": "Matthews相関係数", "symbol": "MCC", "formula": "(TP·TN - FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))", "range": "[-1, 1]", "higher_is_better": True, "is_new": True, "desc": "混同行列4要素すべてを考慮する不均衡データ最強の単一指標。ランダム=0。"},
    {"key": "youden_j", "axis": "Axis II: 不均衡決定性能", "name": "Youden's J統計量", "symbol": "J", "formula": "TPR + TNR - 1", "range": "[-1, 1]", "higher_is_better": True, "is_new": True, "desc": "感度(崩壊検出率)と特異度(通常阻止率)のバランス。train側最適閾値でリークゼロ算出。"},
    {"key": "balanced_acc", "axis": "Axis II: 不均衡決定性能", "name": "均衡正解率", "symbol": "BAcc", "formula": "(TPR + TNR) / 2", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "クラス頻度で偏らない正解率。ランダム=0.50。"},
    {"key": "brier_skill_score", "axis": "Axis III: 確率較正", "name": "Brier Skill Score", "symbol": "BSS", "formula": "1 - BS / (π(1-π))", "range": "(-∞, 1]", "higher_is_better": True, "is_new": True, "desc": "予測確率の正確性（基準=常に事前確率πを予測）。正値なら確率予測として有用。"},
    {"key": "ece_10bin", "axis": "Axis III: 確率較正", "name": "期待較正誤差 (10-bin)", "symbol": "ECE", "formula": "Σ (|B_m|/N) |acc(B_m) - conf(B_m)|", "range": "[0, 1]", "higher_is_better": False, "is_new": True, "desc": "予測確率と実測崩壊率のズレ（小さいほど確率を額面通り信用可能）。"},
    {"key": "unseen_2d_fisher", "axis": "Axis IV: 潜在幾何・忠実度", "name": "未知2D Fisher比", "symbol": "F_2D", "formula": "||μ_1 - μ_0||² / (tr(Σ_1) + tr(Σ_0))", "range": "[0, ∞)", "higher_is_better": True, "is_new": False, "desc": "TULCAコアPCA上位2次元における未知テストデータのクラス分離度。"},
    {"key": "unseen_core_mahalanobis", "axis": "Axis IV: 潜在幾何・忠実度", "name": "未知コア Mahalanobis距離", "symbol": "D_M", "formula": "√(δ_te^T Σ_reg^{-1} δ_te)", "range": "[0, ∞)", "higher_is_better": True, "is_new": True, "desc": "相関構造を考慮したTULCAコア全体での未知クラス間距離（2D射影の歪みに不変）。"},
    {"key": "umap_trustworthiness_k15", "axis": "Axis IV: 潜在幾何・忠実度", "name": "UMAP局所忠実度 (k=15)", "symbol": "T_15(UMAP)", "formula": "1 - (2/(Nk(2N-3k-1))) Σ (r(i,j) - k)", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "2D可視化の近傍関係が元のTULCAコア構造をどれだけ偽りなく保存しているか。"},
    {"key": "pca_trustworthiness_k15", "axis": "Axis IV: 潜在幾何・忠実度", "name": "PCA局所忠実度 (k=15)", "symbol": "T_15(PCA)", "formula": "1 - (2/(Nk(2N-3k-1))) Σ (r(i,j) - k)", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "PCA 2D可視化の局所近傍保存度。"},
    {"key": "shift_only_roc", "axis": "Axis V: 頑健性・戦術純度", "name": "並進シフト耐性 ROC (±3yd)", "symbol": "AUC_shift", "formula": "ROC on global ±3yd shift", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "フィールド全体の位置ズレ(±3yd)下でのROC。Semanticは数理的に完全不変。"},
    {"key": "shift_jitter_roc", "axis": "Axis V: 頑健性・戦術純度", "name": "ジッター耐性 ROC (±3+1yd)", "symbol": "AUC_jit", "formula": "ROC on ±3yd shift + ±1yd/frame jitter", "range": "[0, 1]", "higher_is_better": True, "is_new": False, "desc": "センサ高周波ノイズ(±1yd/frame)混入時のROC。平滑化能力を測る。"},
    {"key": "bfpar", "axis": "Axis V: 頑健性・戦術純度", "name": "ボール非依存選手注意比率", "symbol": "BFPAR", "formula": "1 - E_pos[Ball]", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "TULCA空間注意のうちボール座標ショートカット以外（選手13名）に割かれた比率。"},
    {"key": "process_max_abs_r", "axis": "Axis V: 頑健性・戦術純度", "name": "戦術過程最大相関 |r|", "symbol": "max|r_proc|", "formula": "max_{c∈Process} |r(axis1, c)|", "range": "[0, 1]", "higher_is_better": True, "is_new": True, "desc": "空間圧力・クッション・詰め速度・遮蔽度といった解釈可能な戦術指標との最大相関。"},
]

MODEL_ORDER = ["raw", "rule", "sem_global", "sem_scratch", "sem_warmstart", "orig_global", "orig_scratch", "orig_warmstart"]
MODEL_LABELS = {
    "raw": "Raw (x,y,s)",
    "rule": "Rule (8ch)",
    "sem_global": "Sem Global",
    "sem_scratch": "Sem Scratch",
    "sem_warmstart": "Sem WarmStart",
    "orig_global": "Orig Global (D512)",
    "orig_scratch": "Orig Scratch (D512)",
    "orig_warmstart": "Orig WarmStart (D512)",
}


def find_youden_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    qs = np.linspace(0.05, 0.95, 91)
    ths = np.unique(np.quantile(prob, qs))
    best_j = -2.0
    best_t = 0.5
    y_pos = y_true == 1
    y_neg = ~y_pos
    n_pos = max(1, int(y_pos.sum()))
    n_neg = max(1, int(y_neg.sum()))
    for th in ths:
        pr = prob >= th
        tpr = float((pr & y_pos).sum()) / n_pos
        tnr = float((~pr & y_neg).sum()) / n_neg
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            best_t = float(th)
    return best_t


def compute_ece(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    N = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (prob >= lo) & (prob <= hi if i == n_bins - 1 else prob < hi)
        if not np.any(m):
            continue
        acc = float(y_true[m].mean())
        conf = float(prob[m].mean())
        ece += (float(m.sum()) / N) * abs(acc - conf)
    return float(ece)


def compute_lift_at_frac(y_true: np.ndarray, score: np.ndarray, frac: float) -> Tuple[float, float]:
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    top_idx = np.argsort(-score)[:k]
    prec = float(y_true[top_idx].mean())
    base = float(y_true.mean()) + 1e-12
    return prec, prec / base


def compute_core_mahalanobis(F_tr: np.ndarray, y_tr: np.ndarray, F_te: np.ndarray, y_te: np.ndarray, shrink: float = 0.15) -> float:
    p0_tr, p1_tr = F_tr[y_tr == 0], F_tr[y_tr == 1]
    p0_te, p1_te = F_te[y_te == 0], F_te[y_te == 1]
    if len(p0_tr) < 3 or len(p1_tr) < 3 or len(p0_te) < 2 or len(p1_te) < 2:
        return 0.0
    d = F_tr.shape[1]
    c0 = np.cov(p0_tr, rowvar=False) if d > 1 else np.array([[np.var(p0_tr, ddof=1)]])
    c1 = np.cov(p1_tr, rowvar=False) if d > 1 else np.array([[np.var(p1_tr, ddof=1)]])
    c0 = np.atleast_2d(c0)
    c1 = np.atleast_2d(c1)
    n0, n1 = len(p0_tr), len(p1_tr)
    sw = ((n0 - 1) * c0 + (n1 - 1) * c1) / max(1, n0 + n1 - 2)
    avg_var = float(np.trace(sw)) / max(1, d)
    if avg_var <= 1e-12:
        return 0.0
    s_reg = (1.0 - shrink) * sw + shrink * avg_var * np.eye(d)
    delta = (p1_te.mean(axis=0) - p0_te.mean(axis=0)).astype(np.float64)
    try:
        sol = np.linalg.solve(s_reg, delta)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(s_reg) @ delta
    return float(np.sqrt(max(0.0, float(delta @ sol))))


def bootstrap_roc_ci_and_pval(
    y_true: np.ndarray,
    prob: np.ndarray,
    raw_prob: Optional[np.ndarray],
    n_boot: int = 800,
    seed: int = 42,
) -> Tuple[float, float, Optional[float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    aucs = []
    diffs = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        bi = np.concatenate([bp, bn])
        a = roc_auc_score(y_true[bi], prob[bi])
        aucs.append(a)
        if raw_prob is not None:
            ar = roc_auc_score(y_true[bi], raw_prob[bi])
            diffs.append(a - ar)
    lo, hi = float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))
    pval = None
    if raw_prob is not None:
        da = np.array(diffs)
        # Two-sided paired bootstrap p-value
        p_pos = float(np.mean(da <= 0.0))
        p_neg = float(np.mean(da >= 0.0))
        pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return lo, hi, pval


def eval_5axis_cv5(
    X_clean: np.ndarray,
    X_shift: np.ndarray,
    X_sj: np.ndarray,
    y: np.ndarray,
    raw_oof_prob: Optional[np.ndarray] = None,
    summary_ref: Optional[Dict] = None,
    core_max: int = 4,
    seed: int = 42,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    Leak-free 5-Fold Stratified CV returning:
      (metrics_dict, oof_prob, oof_cal_prob)
    """
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    Xf = np.asarray(X_clean, dtype=np.float32)
    Xsh = np.asarray(X_shift, dtype=np.float32)
    Xsj = np.asarray(X_sj, dtype=np.float32)

    oof_prob = np.zeros(N, dtype=np.float64)
    oof_cal = np.zeros(N, dtype=np.float64)
    oof_pred = np.zeros(N, dtype=np.int64)
    oof_sh = np.zeros(N, dtype=np.float64)
    oof_sj = np.zeros(N, dtype=np.float64)

    fold_rocs, fold_prs, fold_fishers, fold_mahs = [], [], [], []
    fold_sh_rocs, fold_sj_rocs = [], []

    for tr, te in skf.split(np.zeros(N), y):
        Xtr_s, Xte_s, mu, sd = standardize_mode0_stats(Xf[tr], Xf[te])
        Xsh_s = (Xsh[te] - mu) / sd
        Xsj_s = (Xsj[te] - mu) / sd

        tm = fit_tulca_weighted(Xtr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
        F_tr = tl.unfold(tm.transform(Xtr_s.astype(np.float64)), 0)
        F_te = tl.unfold(tm.transform(Xte_s.astype(np.float64)), 0)
        F_sh = tl.unfold(tm.transform(Xsh_s.astype(np.float64)), 0)
        F_sj = tl.unfold(tm.transform(Xsj_s.astype(np.float64)), 0)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y[tr])
        prob_tr = clf.predict_proba(F_tr)[:, 1]
        prob_te = clf.predict_proba(F_te)[:, 1]
        prob_sh = clf.predict_proba(F_sh)[:, 1]
        prob_sj = clf.predict_proba(F_sj)[:, 1]

        th = find_youden_threshold(y[tr], prob_tr)
        pred_te = (prob_te >= th).astype(np.int64)

        # Leak-free 1D Platt calibration strictly on train fold
        dec_tr = clf.decision_function(F_tr).reshape(-1, 1)
        dec_te = clf.decision_function(F_te).reshape(-1, 1)
        cal = LogisticRegression(max_iter=500, class_weight=None).fit(dec_tr, y[tr])
        cal_te = cal.predict_proba(dec_te)[:, 1]

        oof_prob[te] = prob_te
        oof_cal[te] = cal_te
        oof_pred[te] = pred_te
        oof_sh[te] = prob_sh
        oof_sj[te] = prob_sj

        fold_rocs.append(float(roc_auc_score(y[te], prob_te)))
        fold_prs.append(float(average_precision_score(y[te], prob_te)))
        fold_sh_rocs.append(float(roc_auc_score(y[te], prob_sh)))
        fold_sj_rocs.append(float(roc_auc_score(y[te], prob_sj)))

        pts_te = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)
        fold_fishers.append(float(compute_fisher_ratio_2d(pts_te, y[te])))
        fold_mahs.append(compute_core_mahalanobis(F_tr, y[tr], F_te, y[te], shrink=0.15))

    # Axis I: Ranking
    roc_mean = float(np.mean(fold_rocs))
    oof_roc = float(roc_auc_score(y, oof_prob))
    ci_lo, ci_hi, pval = bootstrap_roc_ci_and_pval(y, oof_prob, raw_oof_prob, n_boot=800, seed=seed)
    p10, l10 = compute_lift_at_frac(y, oof_prob, 0.10)
    p20, l20 = compute_lift_at_frac(y, oof_prob, 0.20)

    # Axis II: Imbalanced Decision
    y_pos = y == 1
    y_neg = ~y_pos
    sens = float((oof_pred[y_pos] == 1).mean()) if y_pos.any() else 0.0
    spec = float((oof_pred[y_neg] == 0).mean()) if y_neg.any() else 0.0
    mcc = float(matthews_corrcoef(y, oof_pred))
    yj = sens + spec - 1.0
    bacc = 0.5 * (sens + spec)
    mf1 = float(f1_score(y, oof_pred, average="macro"))

    # Axis III: Calibration
    pi = float(y.mean())
    brier_ref = pi * (1.0 - pi)
    brier = float(brier_score_loss(y, oof_cal))
    bss = 1.0 - brier / max(brier_ref, 1e-12)
    ece = compute_ece(y, oof_cal, n_bins=10)

    # Axis V: Robustness
    sh_roc = float(np.mean(fold_sh_rocs))
    sj_roc = float(np.mean(fold_sj_rocs))

    # Extract BFPAR, process_max_abs_r, ball_dist_abs_r from full-cohort summary_ref if supplied
    bfpar = None
    proc_max_r = None
    ball_dist_r = None
    pca_trust = None
    umap_trust = None
    if summary_ref is not None:
        bfpar = round(float(1.0 - summary_ref["e_pos"][0]), 4)
        pcs = summary_ref["physical_correlations"]
        proc_max_r = round(float(max(abs(c["r"]) for c in pcs if c["name"] in PROCESS_CH_NAMES)), 4)
        bd_hits = [abs(c["r"]) for c in pcs if c["name"] == "dist_from_ball"]
        ball_dist_r = round(float(bd_hits[0]), 4) if bd_hits else 0.0
        pca_trust = summary_ref.get("pca_trustworthiness_k15")
        umap_trust = summary_ref.get("umap_trustworthiness_k15")

    metrics = {
        "roc_auc": round(roc_mean, 4),
        "roc_std": round(float(np.std(fold_rocs)), 4),
        "oof_roc_auc": round(oof_roc, 4),
        "roc_ci95_low": round(ci_lo, 4),
        "roc_ci95_high": round(ci_hi, 4),
        "pval_vs_raw": round(pval, 4) if pval is not None else None,
        "pr_auc": round(float(np.mean(fold_prs)), 4),
        "prec_top10": round(p10, 4),
        "lift_top10": round(l10, 3),
        "prec_top20": round(p20, 4),
        "lift_top20": round(l20, 3),
        "mcc": round(mcc, 4),
        "youden_j": round(yj, 4),
        "balanced_acc": round(bacc, 4),
        "macro_f1": round(mf1, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "brier_score": round(brier, 4),
        "brier_skill_score": round(bss, 4),
        "ece_10bin": round(ece, 4),
        "unseen_2d_fisher": round(float(np.mean(fold_fishers)), 4),
        "unseen_core_mahalanobis": round(float(np.mean(fold_mahs)), 4),
        "pca_trustworthiness_k15": pca_trust,
        "umap_trustworthiness_k15": umap_trust,
        "shift_only_roc": round(sh_roc, 4),
        "shift_roc_drop": round(roc_mean - sh_roc, 4),
        "shift_jitter_roc": round(sj_roc, 4),
        "jitter_roc_drop": round(roc_mean - sj_roc, 4),
        "bfpar": bfpar,
        "process_max_abs_r": proc_max_r,
        "ball_dist_abs_r": ball_dist_r,
    }
    return metrics, oof_prob, oof_cal


def attach_trustworthiness(bundle_npz_path: Path, summary_dict: Dict, X_dict: Dict[str, np.ndarray], y: np.ndarray) -> None:
    """Compute k=15 manifold trustworthiness for PCA & UMAP 2D projections against full-cohort TULCA core."""
    bz = np.load(bundle_npz_path)
    for mk, X_m in X_dict.items():
        if mk not in summary_dict["models"]:
            continue
        ms = summary_dict["models"][mk]
        if "pca_trustworthiness_k15" in ms and "umap_trustworthiness_k15" in ms:
            continue
        X_s, _, _, _ = standardize_mode0_stats(np.asarray(X_m, dtype=np.float32))
        tm = fit_tulca_weighted(X_s, y, (0.0, 0.0), (1.0, 1.0), core_max=4)
        F_core = tl.unfold(tm.transform(X_s.astype(np.float64)), 0)
        p_pca = bz[f"{mk}_disc_pca"]
        p_umap = bz[f"{mk}_disc_umap"]
        k = min(15, max(5, len(y) // 20))
        ms["pca_trustworthiness_k15"] = round(float(trustworthiness(F_core, p_pca, n_neighbors=k)), 4)
        ms["umap_trustworthiness_k15"] = round(float(trustworthiness(F_core, p_umap, n_neighbors=k)), 4)


def pick_best_per_arch(t_metrics: Dict, candidates: List[str]) -> str:
    return max(candidates, key=lambda k: t_metrics[k]["roc_auc"])


def generate_figures(report: Dict, pooled_oof: Dict) -> List[Dict]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    tactics = report["tactics_order"]
    short_labels = [report["tactic_labels"][t] for t in tactics]
    per_t = report["per_tactic"]
    macro = report["macro_averages"]["all_11"]

    # ---------------- FIG 1: 11-Tactic ROC + 5-Axis Macro Profile ----------------
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 6.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        "All 11 No-Blitz Tactics: Proposed Semantic SA-TDGFormer (32d) vs Original SA-TDGFormer (Direct D=512)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    ax = axes[0]
    x = np.arange(len(tactics))
    w = 0.20
    vals_raw = [per_t[t]["raw"]["roc_auc"] for t in tactics]
    vals_rule = [per_t[t]["rule"]["roc_auc"] for t in tactics]
    vals_sem = [max(per_t[t][m]["roc_auc"] for m in ("sem_global", "sem_scratch", "sem_warmstart")) for t in tactics]
    vals_orig = [max(per_t[t][m]["roc_auc"] for m in ("orig_global", "orig_scratch", "orig_warmstart")) for t in tactics]

    ax.bar(x - 1.5 * w, vals_raw, width=w, color="#94a3b8", label="Raw (x,y,s)", edgecolor="white", lw=0.4)
    ax.bar(x - 0.5 * w, vals_rule, width=w, color="#64748b", label="Rule Tactical (8ch)", edgecolor="white", lw=0.4)
    b_sem = ax.bar(x + 0.5 * w, vals_sem, width=w, color="#0284c7", label="Semantic Best (32d)", edgecolor="white", lw=0.4)
    b_ori = ax.bar(x + 1.5 * w, vals_orig, width=w, color="#10b981", label="Original Best (D=512)", edgecolor="white", lw=0.4)
    for bars, col in [(b_sem, "#0369a1"), (b_ori, "#047857")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90, fontweight="bold", color=col)
    ax.axhline(0.5, color="#1f2937", ls="--", lw=1.0, alpha=0.5)
    ax.axvline(2.5, color="#334155", ls=":", lw=1.1, alpha=0.6)
    ax.axvline(6.5, color="#334155", ls=":", lw=1.1, alpha=0.6)
    ax.text(1.0, 0.825, "Offense (3)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax.text(4.5, 0.825, "Defense (4)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax.text(8.5, 0.825, "Exact Matchup (4)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.6)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("5-Fold Out-of-Sample ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_title("(A) 11-Tactic Unsupervised SSL + 4D TULCA Comparison", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.6, loc="lower left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Normalized 8-metric macro profile (All 11 tactics mean)
    ax = axes[1]
    prof_specs = [
        ("roc_auc", "ROC-AUC", 0.5, 0.80),
        ("lift_top10", "Lift@10%", 1.0, 3.0),
        ("mcc", "MCC", 0.0, 0.35),
        ("brier_skill_score", "BSS", -0.02, 0.14),
        ("unseen_core_mahalanobis", "Core D_M", 0.0, 1.8),
        ("shift_only_roc", "Shift ROC", 0.5, 0.78),
        ("shift_jitter_roc", "Jitter ROC", 0.5, 0.72),
        ("bfpar", "BFPAR\n(No Ball)", 0.70, 0.95),
    ]
    px = np.arange(len(prof_specs))
    pw = 0.21
    def _norm(val, lo, hi):
        return float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))

    for oi, (mk, ml, col) in enumerate([
        ("raw", "Raw (x,y,s)", "#94a3b8"),
        ("sem_global", "Sem Global", "#38bdf8"),
        ("sem_best_avg", "Sem Best/Tactic", "#0284c7"),
        ("orig_best_avg", "Orig Best/Tactic", "#10b981"),
    ]):
        if mk == "sem_best_avg":
            vals = [float(np.mean([per_t[t][pick_best_per_arch(per_t[t], ["sem_global", "sem_scratch", "sem_warmstart"])][sk] for t in tactics])) for sk, _, _, _ in prof_specs]
        elif mk == "orig_best_avg":
            vals = [float(np.mean([per_t[t][pick_best_per_arch(per_t[t], ["orig_global", "orig_scratch", "orig_warmstart"])][sk] for t in tactics])) for sk, _, _, _ in prof_specs]
        else:
            vals = [macro[mk][sk] for sk, _, _, _ in prof_specs]
        nvals = [_norm(v, lo, hi) for v, (_, _, lo, hi) in zip(vals, prof_specs)]
        ax.bar(px + (oi - 1.5) * pw, nvals, width=pw, color=col, label=ml, edgecolor="white", lw=0.4)
        for xi, nv, rv in zip(px + (oi - 1.5) * pw, nvals, vals):
            if mk in ("sem_best_avg", "orig_best_avg"):
                ax.text(xi, nv + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90, fontweight="bold")

    ax.set_xticks(px)
    ax.set_xticklabels([l for _, l, _, _ in prof_specs], rotation=22, ha="right", fontsize=8.4)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Scaled Score (0 = Weak, 1 = Strong)", fontsize=9.8, fontweight="bold")
    ax.set_title("(B) 11-Tactic Macro-Average Profile (New Metrics)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    p1 = FIG_DIR / "fig1_11tactics_head_to_head_and_5axis.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)

    # ---------------- FIG 2: Multi-Metric Delta & Robustness Heatmaps ----------------
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 7.6), gridspec_kw={"width_ratios": [1.2, 1.05]})
    fig.suptitle(
        "New 5-Axis Evaluation Metrics Across All 11 Tactics: Semantic (32d) vs Original (Direct D=512)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    m_cols = [
        ("roc_auc", "ROC-AUC"),
        ("lift_top10", "Lift@10%"),
        ("mcc", "MCC"),
        ("brier_skill_score", "BSS"),
        ("unseen_core_mahalanobis", "Core D_M"),
        ("bfpar", "BFPAR"),
        ("umap_trustworthiness_k15", "UMAP T_15"),
    ]
    diff_mat = np.zeros((len(tactics), len(m_cols)))
    annot_mat = np.empty((len(tactics), len(m_cols)), dtype=object)
    for r, t in enumerate(tactics):
        bs_k = pick_best_per_arch(per_t[t], ["sem_global", "sem_scratch", "sem_warmstart"])
        bo_k = pick_best_per_arch(per_t[t], ["orig_global", "orig_scratch", "orig_warmstart"])
        for c, (mk, _) in enumerate(m_cols):
            vs = per_t[t][bs_k][mk]
            vo = per_t[t][bo_k][mk]
            # Normalize sign/color scale per metric
            scale = {"roc_auc": 0.06, "lift_top10": 0.6, "mcc": 0.12, "brier_skill_score": 0.05, "unseen_core_mahalanobis": 0.5, "bfpar": 0.10, "umap_trustworthiness_k15": 0.08}[mk]
            diff_mat[r, c] = np.clip((vs - vo) / scale, -1.5, 1.5)
            annot_mat[r, c] = f"S:{vs:.2f}\nO:{vo:.2f}"

    sns.heatmap(
        diff_mat, annot=annot_mat, fmt="", cmap="RdBu_r", center=0.0, vmin=-1.5, vmax=1.5,
        xticklabels=[l for _, l in m_cols], yticklabels=short_labels, ax=axes[0],
        linewidths=0.6, linecolor="white", annot_kws={"fontsize": 6.8, "fontweight": "bold"},
        cbar_kws={"label": "Red = Semantic Higher | Blue = Original D512 Higher"},
    )
    axes[0].set_title("(A) Best-of-Arch Metric Comparison (S=Semantic, O=Original D512)", fontsize=10.8, fontweight="bold", pad=8)

    # Panel B: Geometric Robustness Heatmap (Clean, Shift-Only, Shift+Jitter)
    rob_cols = [
        ("Raw Clean", lambda t: per_t[t]["raw"]["roc_auc"]),
        ("Raw Shift", lambda t: per_t[t]["raw"]["shift_only_roc"]),
        ("Raw Jitter", lambda t: per_t[t]["raw"]["shift_jitter_roc"]),
        ("Sem Clean", lambda t: per_t[t]["sem_global"]["roc_auc"]),
        ("Sem Shift*", lambda t: per_t[t]["sem_global"]["shift_only_roc"]),
        ("Sem Jitter", lambda t: per_t[t]["sem_global"]["shift_jitter_roc"]),
        ("Orig Clean", lambda t: per_t[t]["orig_global"]["roc_auc"]),
        ("Orig Shift", lambda t: per_t[t]["orig_global"]["shift_only_roc"]),
        ("Orig Jitter", lambda t: per_t[t]["orig_global"]["shift_jitter_roc"]),
    ]
    rmat = np.array([[fn(t) for _, fn in rob_cols] for t in tactics])
    sns.heatmap(
        rmat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.48, vmax=0.77,
        xticklabels=[l for l, _ in rob_cols], yticklabels=short_labels, ax=axes[1],
        linewidths=0.5, linecolor="white", annot_kws={"fontsize": 7.4, "fontweight": "bold"},
        cbar_kws={"label": "5-Fold CV ROC-AUC"},
    )
    axes[1].set_title("(B) Translation (±3yd) & Jitter (±3+1yd) Robustness (*=Invariant)", fontsize=10.8, fontweight="bold", pad=8)
    axes[1].tick_params(axis="x", rotation=28)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    p2 = FIG_DIR / "fig2_11tactics_new_metrics_heatmaps.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)

    # ---------------- FIG 3: Calibration, Capture Curve & Purity ----------------
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.8))
    fig.suptitle(
        "New Metrics Diagnostics: Probability Calibration, Top-K Scouting Lift & Tactical Purity (Pooled N=2,492)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    y_pool = pooled_oof["y"]
    curve_specs = [
        ("raw", "Raw (x,y,s)", "#64748b", "--"),
        ("sem_global", "Semantic Global (32d)", "#0284c7", "-"),
        ("orig_global", "Original Global (D=512)", "#10b981", "-"),
    ]

    # Panel A: Reliability Diagram (8 quantile/fixed bins)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ":", color="#111827", lw=1.2, label="Perfect Calibration")
    bins = np.linspace(0.0, 0.70, 8)
    for mk, ml, col, ls in curve_specs:
        cp = pooled_oof["cal"][mk]
        ece = compute_ece(y_pool, cp, n_bins=10)
        brier = brier_score_loss(y_pool, cp)
        pi = float(y_pool.mean())
        bss = 1.0 - brier / (pi * (1.0 - pi))
        xs_b, ys_b = [], []
        for i in range(len(bins) - 1):
            m = (cp >= bins[i]) & (cp < bins[i + 1])
            if m.sum() >= 15:
                xs_b.append(float(cp[m].mean()))
                ys_b.append(float(y_pool[m].mean()))
        ax.plot(xs_b, ys_b, ls=ls, marker="o", ms=6.0, lw=2.2, color=col, label=f"{ml}\n(ECE={ece:.3f}, BSS={bss:+.3f})")
    ax.set_xlim(0.0, 0.65)
    ax.set_ylim(0.0, 0.65)
    ax.set_xlabel("Mean Calibrated Predicted Prob (Platt OOF)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Empirical Breakdown Rate", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) Pooled OOF Reliability Diagram (4 Def Shells)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax.grid(alpha=0.3)

    # Panel B: Cumulative Breakdown Capture Curve
    ax = axes[1]
    fracs = np.linspace(0.0, 1.0, 101)
    ax.plot(fracs * 100, fracs * 100, ":", color="#111827", lw=1.2, label="Random Scouting (Lift=1.0x)")
    for mk, ml, col, ls in curve_specs:
        sc = pooled_oof["prob"][mk]
        order = np.argsort(-sc)
        ys_s = y_pool[order]
        cum = np.concatenate([[0.0], np.cumsum(ys_s) / max(1, ys_s.sum())])
        xs_c = np.linspace(0, 100, len(cum))
        _, l10 = compute_lift_at_frac(y_pool, sc, 0.10)
        ax.plot(xs_c, cum * 100, ls=ls, lw=2.3, color=col, label=f"{ml} (Lift@10%={l10:.2f}x)")
    ax.axvline(10.0, color="#dc2626", ls="--", lw=0.9, alpha=0.6)
    ax.axvline(20.0, color="#f59e0b", ls="--", lw=0.9, alpha=0.6)
    ax.text(11.0, 8.0, "Top 10%", fontsize=7.6, color="#dc2626", fontweight="bold")
    ax.text(21.0, 8.0, "Top 20%", fontsize=7.6, color="#b45309", fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("% Plays Scouted (Ranked by AI Score)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("% Breakdowns Captured", fontsize=9.8, fontweight="bold")
    ax.set_title("(B) Cumulative Scouting Capture Curve", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.grid(alpha=0.3)

    # Panel C: Tactical Purity Scatter (BFPAR vs Process-Max |r|)
    ax = axes[2]
    for mk, ml, col, mkr in [
        ("sem_global", "Semantic Global", "#38bdf8", "o"),
        ("sem_scratch", "Semantic Scratch", "#0284c7", "^"),
        ("orig_global", "Original Global (D512)", "#34d399", "s"),
        ("orig_scratch", "Original Scratch (D512)", "#047857", "D"),
    ]:
        xs_p = [per_t[t][mk]["bfpar"] for t in tactics]
        ys_p = [per_t[t][mk]["process_max_abs_r"] for t in tactics]
        ax.scatter(xs_p, ys_p, c=col, marker=mkr, s=62, alpha=0.88, edgecolors="white", lw=0.6, label=ml)
        ax.scatter([np.mean(xs_p)], [np.mean(ys_p)], c=col, marker=mkr, s=170, edgecolors="black", lw=1.2, zorder=6)
    ax.set_xlabel("BFPAR = 1 − E_pos[Ball] (Higher = Less Ball Shortcut)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Process-Max |r| (Pressure/Cushion/Close/Occl)", fontsize=9.5, fontweight="bold")
    ax.set_title("(C) Tactical Purity Space (Large Marker = 11-Tactic Mean)", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    p3 = FIG_DIR / "fig3_calibration_lift_and_purity.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)

    return [
        {"key": "pm_fig1", "title": "全11戦術 Semantic vs Original 直接対決 & 5軸平均プロファイル", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "pm_fig2", "title": "新指標ヒートマップ & 並進/ジッター頑健性比較 (11戦術)", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "pm_fig3", "title": "確率較正曲線・Top-K スカウティング獲得率・戦術純度マップ", "file": str(p3.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    for d in (SEM_CKPT_DIR, SEM_MODELS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Semantic SA-TDGFormer 11-Tactic Training + 5-Axis / 14-Metric Suite | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    y_bd = z["is_breakdown"].astype(np.int64)
    x_clean = z["data"].astype(np.float32)
    x_shift = np.load(SHIFT_NPZ)["data"].astype(np.float32)
    x_sj = np.load(SJ_NPZ)["data"].astype(np.float32)
    tactics = define_tactics(z)

    print("[Step 1] Building graph bundles (Clean, Shift-Only ±3yd, Shift+Jitter ±3+1yd)...")
    b_clean = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    b_shift = prepare_graph_tensors(SHIFT_NPZ, "full_14")
    b_sj = prepare_graph_tensors(SJ_NPZ, "full_14")

    X_raw_c = np.transpose(b_clean["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sh = np.transpose(b_shift["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sj = np.transpose(b_sj["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)

    X_rule_c = np.transpose(b_clean["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sh = np.transpose(b_shift["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sj = np.transpose(b_sj["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    tac_names = list(b_clean["feature_names"])

    # Global Semantic Base checkpoint & 3-condition embeddings
    print("[Step 2] Extracting Global Semantic SA-TDGFormer embeddings (clean/shift/sj)...")
    global_sem_state = torch.load(PREV_SEM_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_sg = make_sem_model(b_clean, device)
    m_sg.load_state_dict({k: v.to(device) for k, v in global_sem_state.items()})
    Xs_g_c = extract_4d(m_sg, b_clean["x_rel"], b_clean["e_sem"], device, use_online_gnet=False)
    Xs_g_sh = extract_4d(m_sg, b_shift["x_rel"], b_shift["e_sem"], device, use_online_gnet=False)
    Xs_g_sj = extract_4d(m_sg, b_sj["x_rel"], b_sj["e_sem"], device, use_online_gnet=False)
    del m_sg
    torch.cuda.empty_cache()

    # Global Original SA-TDGFormer checkpoint & 3-condition embeddings
    print("[Step 3] Extracting Global Original SA-TDGFormer embeddings (clean/shift/sj)...")
    global_orig_state = torch.load(PREV_ORIG_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_og = make_orig_model(device)
    m_og.load_state_dict({k: v.to(device) for k, v in global_orig_state.items()})
    Xo_g_c, _ = extract_orig_4d_and_flat(m_og, x_clean, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sh, _ = extract_orig_4d_and_flat(m_og, x_shift, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sj, _ = extract_orig_4d_and_flat(m_og, x_sj, device, use_online_gnet=False, as_fp16=True)
    del m_og
    torch.cuda.empty_cache()

    master_sem: Dict = {
        "meta": {
            "num_tactics": len(tactics),
            "dataset": str(LABELED_NPZ),
            "model_architecture": "Proposed Semantic SA-TDGFormer (8ch Tactical + 4ch Dynamic Edges + Future Delta, 32d)",
            "tactical_feature_names": tac_names,
            "node_names": list(b_clean["node_names"]),
        },
        "tactics": [],
    }

    multi_metrics: Dict = {
        "metric_catalog": METRIC_CATALOG,
        "model_order": MODEL_ORDER,
        "model_labels": MODEL_LABELS,
        "tactics_order": [t["id"] for t in tactics],
        "tactic_labels": {t["id"]: t["short_label"] for t in tactics},
        "tactic_groups": {t["id"]: t["group"] for t in tactics},
        "tactic_counts": {t["id"]: {"n": int(len(t["idxs"])), "bd": int(y_bd[t["idxs"]].sum())} for t in tactics},
        "per_tactic": {},
        "macro_averages": {},
        "figures": [],
    }

    pooled_oof: Dict = {"y": [], "prob": {m: [] for m in ("raw", "sem_global", "orig_global")}, "cal": {m: [] for m in ("raw", "sem_global", "orig_global")}}

    for ti, td in enumerate(tactics):
        tid = td["id"]
        idxs = td["idxs"]
        y_c = y_bd[idxs]
        reuse_key = td["reuse_key"]
        bs = 128 if len(idxs) >= 450 else 64
        t0 = time.time()
        print(f"\n[{ti+1:2d}/11] {tid} | N={len(idxs)}, BD={int(y_c.sum())} ({100.0*y_c.mean():.1f}%) | reuse={reuse_key}")

        # ---- A. Semantic Scratch & Warm-Start SSL ----
        scr_ck = SEM_CKPT_DIR / f"{tid}_scratch.pt"
        wm_ck = SEM_CKPT_DIR / f"{tid}_warmstart.pt"

        if not scr_ck.exists() and reuse_key and (PREV_SEM_DIR / f"checkpoints/scratch_{reuse_key}.pt").exists():
            shutil.copy2(PREV_SEM_DIR / f"checkpoints/scratch_{reuse_key}.pt", scr_ck)
        if not wm_ck.exists() and reuse_key and (PREV_SEM_DIR / f"checkpoints/warmstart_{reuse_key}.pt").exists():
            shutil.copy2(PREV_SEM_DIR / f"checkpoints/warmstart_{reuse_key}.pt", wm_ck)

        if scr_ck.exists():
            m_ss = make_sem_model(b_clean, device)
            m_ss.load_state_dict({k: v.to(device) for k, v in torch.load(scr_ck, map_location="cpu", weights_only=False).items()})
            scr_loss, scr_sec = 0.0, 0.0
            print("    loaded Semantic Scratch ckpt")
        else:
            m_ss, scr_loss, scr_sec = train_sem_ssl(
                f"SemScr_{tid}", b_clean, idxs,
                epochs=50, lr=1.2e-3, batch_size=bs,
                init_state=None, ema_momentum=0.992, min_best_epoch=10, seed=42 + ti, warmup_epochs=4,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m_ss.state_dict().items()}, scr_ck)

        Xs_s_c = extract_4d(m_ss, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        Xs_s_sh = extract_4d(m_ss, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False)
        Xs_s_sj = extract_4d(m_ss, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False)
        del m_ss
        torch.cuda.empty_cache()

        if wm_ck.exists():
            m_sw = make_sem_model(b_clean, device)
            m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(wm_ck, map_location="cpu", weights_only=False).items()})
            wm_loss, wm_sec = 0.0, 0.0
            print("    loaded Semantic Warm-Start ckpt")
        else:
            m_sw, wm_loss, wm_sec = train_sem_ssl(
                f"SemWarm_{tid}", b_clean, idxs,
                epochs=30, lr=3.0e-4, batch_size=bs,
                init_state=global_sem_state, ema_momentum=0.990, min_best_epoch=5, seed=142 + ti, warmup_epochs=3,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m_sw.state_dict().items()}, wm_ck)

        Xs_w_c = extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        Xs_w_sh = extract_4d(m_sw, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False)
        Xs_w_sj = extract_4d(m_sw, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False)
        del m_sw
        torch.cuda.empty_cache()

        # Build / save Semantic studio bundle (lossless 32d X_live!)
        sem_t_dir = SEM_MODELS_DIR / tid
        sem_t_dir.mkdir(parents=True, exist_ok=True)
        sem_sum_path = sem_t_dir / "summary.json"
        sem_npz_path = sem_t_dir / "tulca_bundle.npz"
        if sem_sum_path.exists() and sem_npz_path.exists():
            sem_summary = json.loads(sem_sum_path.read_text(encoding="utf-8"))
        else:
            X_tac_c = X_rule_c[idxs]
            s_scr, a_scr = process_model_variant(Xs_s_c, Xs_s_c.mean(axis=(1, 2)), X_tac_c, tac_names, y_c, build_live=True)
            s_wm, a_wm = process_model_variant(Xs_w_c, Xs_w_c.mean(axis=(1, 2)), X_tac_c, tac_names, y_c, build_live=True)
            s_glob, a_glob = process_model_variant(Xs_g_c[idxs], Xs_g_c[idxs].mean(axis=(1, 2)), X_tac_c, tac_names, y_c, build_live=True)
            s_raw, a_raw = process_model_variant(X_raw_c[idxs], None, X_tac_c, tac_names, y_c, build_live=False)
            s_scr["train_sec"] = round(scr_sec, 1)
            s_scr["best_loss"] = round(scr_loss, 4)
            s_wm["train_sec"] = round(wm_sec, 1)
            s_wm["best_loss"] = round(wm_loss, 4)
            sd = {"row_idx": idxs.astype(np.int64), "y_bd": y_c.astype(np.int64)}
            for pref, arrs in [("scratch", a_scr), ("warmstart", a_wm), ("global", a_glob), ("raw", a_raw)]:
                for k, v in arrs.items():
                    sd[f"{pref}_{k}"] = v
            np.savez_compressed(sem_npz_path, **sd)
            sem_summary = {
                "id": tid,
                "group": td["group"],
                "short_label": td["short_label"],
                "title": td["title"],
                "n_plays": int(len(idxs)),
                "n_breakdowns": int(y_c.sum()),
                "bd_rate": round(float(y_c.mean()), 4),
                "reused_from_prev": bool(reuse_key),
                "batch_size": int(bs),
                "elapsed_sec": round(time.time() - t0, 1),
                "models": {"scratch": s_scr, "warmstart": s_wm, "global": s_glob, "raw": s_raw},
            }

        attach_trustworthiness(
            sem_npz_path, sem_summary,
            {"scratch": Xs_s_c, "warmstart": Xs_w_c, "global": Xs_g_c[idxs], "raw": X_raw_c[idxs]}, y_c
        )
        sem_sum_path.write_text(json.dumps(sem_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        master_sem["tactics"].append(sem_summary)

        # ---- B. Original SA-TDGFormer 3-condition extraction from saved .pt checkpoints ----
        m_os = make_orig_model(device)
        m_os.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_scratch.pt", map_location="cpu", weights_only=False).items()})
        Xo_s_c, _ = extract_orig_4d_and_flat(m_os, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_s_sh, _ = extract_orig_4d_and_flat(m_os, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_s_sj, _ = extract_orig_4d_and_flat(m_os, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_os
        torch.cuda.empty_cache()

        m_ow = make_orig_model(device)
        m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(ORIG_CKPT_DIR / f"{tid}_warmstart.pt", map_location="cpu", weights_only=False).items()})
        Xo_w_c, _ = extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_w_sh, _ = extract_orig_4d_and_flat(m_ow, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)
        Xo_w_sj, _ = extract_orig_4d_and_flat(m_ow, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_ow
        torch.cuda.empty_cache()

        orig_sum_path = ORIG_MODELS_DIR / tid / "summary.json"
        orig_npz_path = ORIG_MODELS_DIR / tid / "tulca_bundle.npz"
        orig_summary = json.loads(orig_sum_path.read_text(encoding="utf-8"))
        attach_trustworthiness(
            orig_npz_path, orig_summary,
            {"scratch": Xo_s_c, "warmstart": Xo_w_c, "global": Xo_g_c[idxs]}, y_c
        )
        orig_sum_path.write_text(json.dumps(orig_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # ---- C. Full 5-Axis / 14-Metric Leak-Free Evaluation Across All 8 Models ----
        print(f"    running 5-Axis / 14-Metric leak-free CV across 8 models...")
        t_met: Dict[str, Dict] = {}

        # Raw first (reference for paired bootstrap p-value)
        m_raw, oof_raw, cal_raw = eval_5axis_cv5(
            X_raw_c[idxs], X_raw_sh[idxs], X_raw_sj[idxs], y_c,
            raw_oof_prob=None, summary_ref=sem_summary["models"]["raw"],
        )
        t_met["raw"] = m_raw

        eval_specs = [
            ("rule", X_rule_c[idxs], X_rule_sh[idxs], X_rule_sj[idxs], None),
            ("sem_global", Xs_g_c[idxs], Xs_g_sh[idxs], Xs_g_sj[idxs], sem_summary["models"]["global"]),
            ("sem_scratch", Xs_s_c, Xs_s_sh, Xs_s_sj, sem_summary["models"]["scratch"]),
            ("sem_warmstart", Xs_w_c, Xs_w_sh, Xs_w_sj, sem_summary["models"]["warmstart"]),
            ("orig_global", Xo_g_c[idxs], Xo_g_sh[idxs], Xo_g_sj[idxs], orig_summary["models"]["global"]),
            ("orig_scratch", Xo_s_c, Xo_s_sh, Xo_s_sj, orig_summary["models"]["scratch"]),
            ("orig_warmstart", Xo_w_c, Xo_w_sh, Xo_w_sj, orig_summary["models"]["warmstart"]),
        ]
        oof_store = {"raw": (oof_raw, cal_raw)}
        for mk, Xc, Xsh, Xsj, sref in eval_specs:
            mm, oo_p, oo_c = eval_5axis_cv5(Xc, Xsh, Xsj, y_c, raw_oof_prob=oof_raw, summary_ref=sref)
            t_met[mk] = mm
            oof_store[mk] = (oo_p, oo_c)

        multi_metrics["per_tactic"][tid] = t_met

        if tid in DEF_SHELL_TACTIC_IDS:
            pooled_oof["y"].append(y_c)
            for pk in ("raw", "sem_global", "orig_global"):
                pooled_oof["prob"][pk].append(oof_store[pk][0])
                pooled_oof["cal"][pk].append(oof_store[pk][1])

        bs_k = pick_best_per_arch(t_met, ["sem_global", "sem_scratch", "sem_warmstart"])
        bo_k = pick_best_per_arch(t_met, ["orig_global", "orig_scratch", "orig_warmstart"])
        print(
            f"  => {tid} | Raw={m_raw['roc_auc']:.3f} | Rule={t_met['rule']['roc_auc']:.3f} | "
            f"SemBest({bs_k[4:]})={t_met[bs_k]['roc_auc']:.3f} (L10={t_met[bs_k]['lift_top10']:.2f}x, MCC={t_met[bs_k]['mcc']:.3f}) | "
            f"OrigBest({bo_k[5:]})={t_met[bo_k]['roc_auc']:.3f} (L10={t_met[bo_k]['lift_top10']:.2f}x, MCC={t_met[bo_k]['mcc']:.3f}) | "
            f"{time.time() - t0:.1f}s"
        )

        # Save partial progress safely after every tactic
        (STUDIO_DIR / "master_semantic_studio_report.json").write_text(json.dumps(master_sem, indent=2, ensure_ascii=False), encoding="utf-8")
        (STUDIO_DIR / "multi_metrics_11tactics.json").write_text(json.dumps(multi_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Macro averages (all_11, offense_3, defense_4, matchup_4)
    avg_keys = [
        "roc_auc", "pr_auc", "prec_top10", "lift_top10", "lift_top20",
        "mcc", "youden_j", "balanced_acc", "macro_f1",
        "brier_score", "brier_skill_score", "ece_10bin",
        "unseen_2d_fisher", "unseen_core_mahalanobis",
        "pca_trustworthiness_k15", "umap_trustworthiness_k15",
        "shift_only_roc", "shift_roc_drop", "shift_jitter_roc", "jitter_roc_drop",
        "bfpar", "process_max_abs_r", "ball_dist_abs_r",
    ]
    groups_map = {
        "all_11": [t["id"] for t in tactics],
        "offense_3": [t["id"] for t in tactics if t["group"] == "offense"],
        "defense_4": [t["id"] for t in tactics if t["group"] == "defense"],
        "matchup_4": [t["id"] for t in tactics if t["group"] == "matchup"],
    }
    for gname, gids in groups_map.items():
        multi_metrics["macro_averages"][gname] = {}
        for mk in MODEL_ORDER:
            md = {}
            for ak in avg_keys:
                vals = [multi_metrics["per_tactic"][tid][mk][ak] for tid in gids if multi_metrics["per_tactic"][tid][mk][ak] is not None]
                md[ak] = round(float(np.mean(vals)), 4) if vals else None
            multi_metrics["macro_averages"][gname][mk] = md

    pooled_final = {
        "y": np.concatenate(pooled_oof["y"]),
        "prob": {k: np.concatenate(v) for k, v in pooled_oof["prob"].items()},
        "cal": {k: np.concatenate(v) for k, v in pooled_oof["cal"].items()},
    }
    # Save pooled global calibration/lift summary
    multi_metrics["pooled_defense_4_n2492"] = {}
    pi_p = float(pooled_final["y"].mean())
    for pk in ("raw", "sem_global", "orig_global"):
        pr_p = pooled_final["prob"][pk]
        ca_p = pooled_final["cal"][pk]
        p10, l10 = compute_lift_at_frac(pooled_final["y"], pr_p, 0.10)
        p20, l20 = compute_lift_at_frac(pooled_final["y"], pr_p, 0.20)
        bs_p = float(brier_score_loss(pooled_final["y"], ca_p))
        multi_metrics["pooled_defense_4_n2492"][pk] = {
            "roc_auc": round(float(roc_auc_score(pooled_final["y"], pr_p)), 4),
            "pr_auc": round(float(average_precision_score(pooled_final["y"], pr_p)), 4),
            "prec_top10": round(p10, 4),
            "lift_top10": round(l10, 3),
            "lift_top20": round(l20, 3),
            "brier_score": round(bs_p, 4),
            "brier_skill_score": round(1.0 - bs_p / (pi_p * (1.0 - pi_p)), 4),
            "ece_10bin": round(compute_ece(pooled_final["y"], ca_p, n_bins=10), 4),
        }

    figs = generate_figures(multi_metrics, pooled_final)
    multi_metrics["figures"] = figs

    (STUDIO_DIR / "master_semantic_studio_report.json").write_text(json.dumps(master_sem, indent=2, ensure_ascii=False), encoding="utf-8")
    (STUDIO_DIR / "multi_metrics_11tactics.json").write_text(json.dumps(multi_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL 11 SEMANTIC TACTICS + 14 METRICS + 3 FIGURES COMPLETE in {time.time() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()
