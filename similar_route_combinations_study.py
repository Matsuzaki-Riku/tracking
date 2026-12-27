"""
Similar Offensive Route-Combination Comparison Study (`similar_route_combinations_study.py`).

Uses `/home/riku/data/nfl/tracking.csv` official NFL NGS per-receiver `route` tags
aligned at the exact `ball_snap` frame (`snap_frames[row_idx]`) to compare plays running
the SAME or NEAR-IDENTICAL 5-receiver offensive route combinations across 3 levels:

  Level A — 6 Official NFL Route-Combination Concept Families (`RC1..RC6`, 2,482/2,492 plays):
    - RC1_CurlFlat_Hitch   (N=372)
    - RC2_FourVerts_PostGo (N=253)
    - RC3_Mesh_Cross       (N=591)
    - RC4_Flood_Sail_Out   (N=478)
    - RC5_Dagger_Dig_In    (N=263)
    - RC6_Slant_Flat_Quick (N=525)
  Level B — 4 Exact `Formation x Route Combination` Play-Calls (`FC1..FC4`, N >= 182):
    - FC1_3x1_x_MeshCross  (N=279)
    - FC2_3x1_x_SlantQuick (N=240)
    - FC3_2x2_x_SlantQuick (N=200)
    - FC4_3x1_x_FloodOut   (N=182)
  Level C — Matched "Twin Route" Pair Analysis (same formation + same route concept +
            closest 12d official route vector + mirrored 5-receiver stem trajectories t=0..24).

Trains Route-Concept Warm-Start SSL checkpoints (`6 x 2 = 12 .pt`, cached on disk),
evaluates 10 cohorts x 6 models x 4 targets (`breakdown`, `productive_comp`, `complete`,
`safety_rotation`) strictly leak-free with 5-Fold Stratified CV (preserving Direct D=512!),
runs Out-of-Sample UMAP on RC1..RC6, generates 4 publication-grade figures (`route_fig1..4.png`),
and saves compact NPZ bundles for Tab 8 of `tactic_tulca_app.py` (port 8520).
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import concurrent.futures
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde, wilcoxon, mannwhitneyu
import seaborn as sns
import tensorly as tl
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from noblitz_comprehensive_experiments import prepare_graph_tensors
from per_tactic_umap_study import prep_pre_tulca_features, safe_umap_fit, safe_umap_transform
from same_tactic_deep_retrain_study import (
    extract_4d,
    get_device,
    make_model as make_sem_model,
    train_ssl_model as train_sem_ssl,
)
from same_tactic_orig_satdgformer_study import (
    extract_orig_4d_and_flat,
    make_orig_model,
    train_orig_ssl,
)
from train_per_tactic_tulca_studio import (
    compute_weighted_phys_corrs,
    fit_tulca_weighted,
    orient_and_norm_2d,
    standardize_mode0_stats,
)
from train_semantic_and_metrics_11tactics import (
    PROCESS_CH_NAMES,
    compute_lift_at_frac,
    find_youden_threshold,
)
from tulca_analysis import compute_fisher_ratio_2d
from umap_cluster_characteristics_study import PHYS_COLS, cohens_d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
TRACKING_CSV = Path("/home/riku/data/nfl/tracking.csv")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
SHIFT_NPZ = BASE_DIR / "outputs/same_tactic_orig_satdgformer/cache/noblitz_shift_only_3yd.npz"
SJ_NPZ = BASE_DIR / "outputs/same_tactic_deep_retrain/cache/noblitz_noisy_shift_jitter.npz"
PHYS_CSV = BASE_DIR / "outputs/per_tactic_studio/cluster_study/noblitz2492_physical_and_cluster_profiles.csv"
ROUTE_CSV = BASE_DIR / "data/tactic_labeled/noblitz2492_official_route_combinations.csv"

PREV_SEM_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_deep_retrain/checkpoints/global_noblitz_ssl.pt"
PREV_ORIG_GLOBAL_CKPT = BASE_DIR / "outputs/same_tactic_orig_satdgformer/checkpoints/orig_global_noblitz_ssl.pt"

STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
MULTI_METRICS_PATH = STUDIO_DIR / "multi_metrics_11tactics.json"
OUT_DIR = STUDIO_DIR / "route_combo_study"
CKPT_DIR = OUT_DIR / "checkpoints"
BUNDLES_ORIG = OUT_DIR / "bundles_orig"
BUNDLES_SEM = OUT_DIR / "bundles_sem"

ROUTES = ["GO", "HITCH", "FLAT", "OUT", "IN", "POST", "CROSS", "ANGLE", "SLANT", "CORNER", "SCREEN", "WHEEL"]
DEF_SHELL_ORDER = ["1High_Press (Cov1/P3)", "1High_Off (Cov3)", "2High_Press (Cov2)", "2High_Off (Cov4/T2)"]
MODEL_ORDER = ["raw", "rule", "sem_global", "sem_route_warm", "orig_global", "orig_route_warm"]

RC_DEFS = [
    ("RC1_CurlFlat_Hitch", "Curl-Flat / Hitch", "カール・フラット／ヒッチ系"),
    ("RC2_FourVerts_PostGo", "Four Verts / Post-Go", "フォーバーティカル／ディープ系"),
    ("RC3_Mesh_Cross", "Mesh / Cross Drive", "メッシュ／シャロークロス系"),
    ("RC4_Flood_Sail_Out", "Flood / Sail Out", "フラッド／セイル3階層アウト系"),
    ("RC5_Dagger_Dig_In", "Dagger / Dig-In", "ダガー／インカット高低系"),
    ("RC6_Slant_Flat_Quick", "Slant-Flat / Quick", "スラント・フラット／クイック系"),
]
RC_SHORT = {k: s for k, s, _ in RC_DEFS}
RC_JA = {k: j for k, _, j in RC_DEFS}


def extract_and_align_official_routes(z: np.lib.npyio.NpzFile) -> pd.DataFrame:
    if ROUTE_CSV.exists():
        print(f"  [Cache] Loading existing aligned route CSV: {ROUTE_CSV}")
        return pd.read_csv(ROUTE_CSV)

    print("  [Extract] Reading official NFL route tags at exact snap frame from tracking.csv...")
    gids = z["game_ids"].astype(np.int64)
    pids = z["play_ids"].astype(np.int64)
    snap_f = z["snap_frames"].astype(np.int64)
    N = len(gids)
    keys = pd.DataFrame({"gameId": gids, "playId": pids, "row_idx": np.arange(N), "snap_frame": snap_f})
    xy0 = z["data"][:, :2, 0, :].astype(np.float32) * float(z["xy_rms"])  # (N, 2, 14)

    chunks = []
    for ch in pd.read_csv(
        TRACKING_CSV,
        usecols=["gameId", "playId", "frameId", "nflId", "position", "x", "y", "playDirection", "team", "route"],
        chunksize=500000,
    ):
        m = ch.merge(keys, on=["gameId", "playId"], how="inner")
        if len(m):
            m = m[m["frameId"] == m["snap_frame"]]
            if len(m):
                chunks.append(m)
    tr_snap = pd.concat(chunks, ignore_index=True)

    # Vectorized alignment per play using Hungarian matching against Off_1..Off_5 snap (x, y)
    off_routes = np.full((N, 5), "NONE", dtype=object)
    route_counts = np.zeros((N, len(ROUTES)), dtype=np.int64)
    r_idx_map = {r: i for i, r in enumerate(ROUTES)}
    match_errs = []

    by_ri = {ri: g for ri, g in tr_snap.groupby("row_idx")}
    for ri in range(N):
        g = by_ri.get(ri)
        if g is None:
            continue
        ball_rows = g[g["team"] == "football"]
        if len(ball_rows) == 0:
            continue
        ball = ball_rows.iloc[0]
        pdir = str(ball["playDirection"])
        recs = g[g["route"].notna() & (g["route"].astype(str) != "undefined") & (g["route"].astype(str) != "None")]
        if len(recs) == 0:
            continue

        # Update 12d official route counts
        for rv in recs["route"].astype(str):
            if rv in r_idx_map:
                route_counts[ri, r_idx_map[rv]] += 1

        # Match exact route to Off_1(L)..Off_5(R) via normalized snap coords
        dx = recs["x"].to_numpy(dtype=np.float32) - float(ball["x"])
        dy = recs["y"].to_numpy(dtype=np.float32) - float(ball["y"])
        if pdir == "left":
            pts_csv = np.stack([-dx, -dy], axis=1)
        else:
            pts_csv = np.stack([dx, dy], axis=1)
        pts_npz = xy0[ri, :, 2:7].T  # (5, 2)
        dmat = np.linalg.norm(pts_csv[:, None, :] - pts_npz[None, :, :], axis=2)
        ri_m, ci_m = linear_sum_assignment(dmat)
        r_vals = recs["route"].astype(str).to_numpy()
        for rr, cc in zip(ri_m, ci_m):
            off_routes[ri, cc] = r_vals[rr]
            match_errs.append(float(dmat[rr, cc]))

    print(f"  [Verify] Per-node snap alignment error: median={np.median(match_errs):.4f} yd, 95th={np.quantile(match_errs, 0.95):.4f} yd (n={len(match_errs)})")

    # Build canonical 6-family partition
    ct = pd.DataFrame(route_counts, columns=ROUTES)
    n_vert = ct["GO"] + ct["POST"] + ct["CORNER"] + ct["WHEEL"]
    fam = np.full(N, "Other", dtype=object)
    fam[(ct["SCREEN"] >= 1) | (ct["SLANT"] >= 1)] = "RC6_Slant_Flat_Quick"
    fam[(fam == "Other") & (ct["CROSS"] >= 1)] = "RC3_Mesh_Cross"
    fam[(fam == "Other") & (n_vert >= 3)] = "RC2_FourVerts_PostGo"
    fam[(fam == "Other") & ((ct["CORNER"] >= 1) | ((ct["OUT"] >= 1) & (ct["FLAT"] >= 1) & (n_vert >= 1)) | (ct["OUT"] >= 2))] = "RC4_Flood_Sail_Out"
    fam[(fam == "Other") & (ct["IN"] >= 1)] = "RC5_Dagger_Dig_In"
    fam[(fam == "Other") & (ct["HITCH"] >= 1)] = "RC1_CurlFlat_Hitch"

    n_left0 = z["n_left0"].astype(np.int64)
    n_right0 = z["n_right0"].astype(np.int64)
    sorted_combos = ["+".join(sorted([r for r in off_routes[i] if r != "NONE"])) for i in range(N)]
    s2w_combos = [
        "+".join(list(off_routes[i])[::-1] if n_left0[i] >= n_right0[i] else list(off_routes[i]))
        for i in range(N)
    ]

    out = pd.DataFrame({
        "row_idx": np.arange(N),
        "gameId": gids,
        "playId": pids,
        "route_family_id": fam,
        "route_combo_sorted": sorted_combos,
        "route_combo_strong2weak": s2w_combos,
        "off1_route": off_routes[:, 0],
        "off2_route": off_routes[:, 1],
        "off3_route": off_routes[:, 2],
        "off4_route": off_routes[:, 3],
        "off5_route": off_routes[:, 4],
    })
    for r in ROUTES:
        out[f"cnt_{r}"] = ct[r].to_numpy()
    ROUTE_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(ROUTE_CSV, index=False)
    print(f"  [Saved] {ROUTE_CSV} ({(fam != 'Other').sum()}/{N} in 6 canonical families)")
    return out


def eval_cv5_tulca(X_clean: np.ndarray, X_shift: np.ndarray, X_sj: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict:
    N = len(y)
    min_c = int(min(y.sum(), (1 - y).sum()))
    n_sp = 5 if min_c >= 10 else max(3, min_c)
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed)
    Xf = np.asarray(X_clean, dtype=np.float32)
    Xsh = np.asarray(X_shift, dtype=np.float32)
    Xsj = np.asarray(X_sj, dtype=np.float32)

    oof_p = np.zeros(N, dtype=np.float64)
    oof_sh = np.zeros(N, dtype=np.float64)
    oof_sj = np.zeros(N, dtype=np.float64)
    oof_pred = np.zeros(N, dtype=np.int64)
    rocs, pca_f = [], []
    for tr, te in skf.split(np.zeros(N), y):
        Xtr, Xte, mu, sd = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(Xtr, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=4)
        Ftr = tl.unfold(tm.transform(Xtr.astype(np.float64)), 0).astype(np.float32)
        Fte = tl.unfold(tm.transform(Xte.astype(np.float64)), 0).astype(np.float32)
        Fsh = tl.unfold(tm.transform(((Xsh[te] - mu) / sd).astype(np.float64)), 0).astype(np.float32)
        Fsj = tl.unfold(tm.transform(((Xsj[te] - mu) / sd).astype(np.float64)), 0).astype(np.float32)
        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0).fit(Ftr, y[tr])
        ptr = clf.predict_proba(Ftr)[:, 1]
        pte = clf.predict_proba(Fte)[:, 1]
        oof_p[te] = pte
        oof_sh[te] = clf.predict_proba(Fsh)[:, 1]
        oof_sj[te] = clf.predict_proba(Fsj)[:, 1]
        rocs.append(float(roc_auc_score(y[te], pte)))
        oof_pred[te] = (pte >= find_youden_threshold(y[tr], ptr)).astype(np.int64)
        pca_f.append(float(compute_fisher_ratio_2d(PCA(n_components=2, random_state=seed).fit(Ftr).transform(Fte), y[te])))

    prev = float(y.mean())
    _, min_l10 = compute_lift_at_frac(y if prev <= 0.5 else 1 - y, oof_p if prev <= 0.5 else 1 - oof_p, 0.10)
    return {
        "roc_auc": round(float(np.mean(rocs)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_p)), 4),
        "minority_lift_top10": round(float(min_l10), 3),
        "mcc": round(float(matthews_corrcoef(y, oof_pred)), 4),
        "unseen_2d_fisher": round(float(np.mean(pca_f)), 4),
        "shift_only_roc": round(float(roc_auc_score(y, oof_sh)), 4),
        "shift_jitter_roc": round(float(roc_auc_score(y, oof_sj)), 4),
    }


def eval_oof_umap_euc(X_4d: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict:
    N = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_rbf = np.zeros(N, dtype=np.float64)
    fishers, lifts = [], []
    Xf = np.asarray(X_4d, dtype=np.float32)
    for fi, (tr, te) in enumerate(skf.split(np.zeros(N), y)):
        Xtr, Xte, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(Xtr, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=4)
        Ftr = tl.unfold(tm.transform(Xtr.astype(np.float64)), 0).astype(np.float32)
        Fte = tl.unfold(tm.transform(Xte.astype(np.float64)), 0).astype(np.float32)
        um = safe_umap_fit(Ftr, min(18, max(6, len(tr) // 10)), 0.20, "euclidean", seed=seed + fi)
        ptr, pte = um.embedding_.astype(np.float32), safe_umap_transform(um, Fte)
        mu2, sd2 = ptr.mean(0, keepdims=True), ptr.std(0, keepdims=True) + 1e-8
        ptr_n, pte_n = (ptr - mu2) / sd2, (pte - mu2) / sd2
        fishers.append(float(compute_fisher_ratio_2d(pte_n, y[te])))
        try:
            oof_rbf[te] = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed + fi).fit(ptr_n, y[tr]).predict_proba(pte_n)[:, 1]
        except Exception:
            oof_rbf[te] = LogisticRegression(class_weight="balanced").fit(ptr_n, y[tr]).predict_proba(pte_n)[:, 1]
        nn = NearestNeighbors(n_neighbors=min(15, max(5, len(tr) // 15))).fit(ptr_n)
        pos_te = y[te] == 1
        if pos_te.any():
            _, nb = nn.kneighbors(pte_n[pos_te])
            lifts.append(float(y[tr][nb].mean()) / (float(y[tr].mean()) + 1e-9))
    return {
        "oof_umap_rbf_roc": round(float(roc_auc_score(y, oof_rbf)), 4),
        "unseen_umap_fisher": round(float(np.mean(fishers)), 4),
        "unseen_bd_knn15_lift": round(float(np.mean(lifts)) if lifts else 1.0, 3),
    }


def fit_full_bd_bundle(X_4d: np.ndarray, X_tac: np.ndarray, tac_names: List[str], y: np.ndarray, seed: int = 42) -> Tuple[Dict, Dict[str, np.ndarray]]:
    N = len(y)
    n_nb = min(20, max(8, N // 8))
    X_f = np.asarray(X_4d, dtype=np.float32)

    F_pre, _ = prep_pre_tulca_features(X_f, None, max_pca=64, seed=seed)
    pts_pre = orient_and_norm_2d(safe_umap_fit(F_pre, n_nb, 0.25, "cosine", seed).embedding_, y)

    X_std, _, _, _ = standardize_mode0_stats(X_f)
    tm = fit_tulca_weighted(X_std, y, (0.0, 0.0), (1.0, 1.0), core_max=4)
    F_core = tl.unfold(tm.transform(X_std.astype(np.float64)), 0).astype(np.float32)

    pts_pca = orient_and_norm_2d(PCA(n_components=2, random_state=seed).fit_transform(F_core), y)
    pts_cos = orient_and_norm_2d(safe_umap_fit(F_core, n_nb, 0.25, "cosine", seed).embedding_, y)
    pts_euc = orient_and_norm_2d(safe_umap_fit(F_core, n_nb, 0.20, "euclidean", seed).embedding_, y)

    def _m2d(pts, F_ref=None):
        f = float(compute_fisher_ratio_2d(pts, y))
        r = float(roc_auc_score(y, LogisticRegression(max_iter=500, class_weight="balanced").fit(pts, y).predict_proba(pts)[:, 1]))
        k = min(15, max(5, N // 15))
        _, nb = NearestNeighbors(n_neighbors=k + 1).fit(pts).kneighbors(pts)
        pur = float(y[nb[y == 1, 1:]].mean())
        d = {"fisher_2d": round(f, 4), "roc_2d": round(r, 4), "knn15_lift": round(pur / (float(y.mean()) + 1e-9), 3)}
        if F_ref is not None:
            try:
                d["trustworthiness_k15"] = round(float(trustworthiness(F_ref.astype(np.float64), pts.astype(np.float64), n_neighbors=min(15, max(5, N // 10)))), 4)
            except Exception:
                d["trustworthiness_k15"] = 0.0
        return d

    M_pos, M_time = tm.Ms_[0].astype(np.float32), tm.Ms_[1].astype(np.float32)
    ep, et = np.sum(M_pos ** 2, axis=1), np.sum(M_time ** 2, axis=1)
    e_pos = (ep / max(ep.sum(), 1e-12)).astype(np.float32)
    e_time = (et / max(et.sum(), 1e-12)).astype(np.float32)
    corrs = compute_weighted_phys_corrs(X_tac, tac_names, pts_euc[:, 0], M_pos, M_time)
    summary = {
        "pre_umap": _m2d(pts_pre, F_pre),
        "pca": _m2d(pts_pca, F_core),
        "umap": _m2d(pts_cos, F_core),
        "umap_euc": _m2d(pts_euc, F_core),
        "e_pos": [round(float(v), 5) for v in e_pos],
        "e_time": [round(float(v), 5) for v in e_time],
        "bfpar": round(float(1.0 - e_pos[0]), 4),
        "physical_correlations": corrs,
    }
    arrs = {"pre_umap": pts_pre, "disc_pca": pts_pca, "disc_umap": pts_cos, "disc_umap_euc": pts_euc, "e_pos": e_pos, "e_time": e_time}
    return summary, arrs


def run_twin_route_analysis(z: np.lib.npyio.NpzFile, df_phys: pd.DataFrame, df_rc: pd.DataFrame) -> Dict:
    xy = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])  # (N, 2, 64, 14)
    sign = np.where(z["n_left0"] >= z["n_right0"], 1.0, -1.0)[:, None]
    rc_mat = df_rc[[f"cnt_{r}" for r in ROUTES]].to_numpy(dtype=np.float32)
    rc_std = StandardScaler().fit_transform(rc_mat)

    stem_list = []
    for t in (0, 8, 16, 24):
        stem_list.append(xy[:, 0, t, 2:7])
        stem_list.append(xy[:, 1, t, 2:7] * sign)
    st_std = StandardScaler().fit_transform(np.concatenate(stem_list, axis=1))
    feat = np.concatenate([2.0 * rc_std, 1.0 * st_std], axis=1)
    feat_n = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9)

    pairs = []
    off_form = z["off_form"].astype(str)
    fam = df_rc["route_family_id"].to_numpy()
    bd = z["is_breakdown"].astype(np.int64)

    for i in np.flatnonzero(bd == 1):
        if fam[i] == "Other":
            continue
        cands = np.flatnonzero((bd == 0) & (fam == fam[i]) & (off_form == off_form[i]))
        if len(cands) == 0:
            cands = np.flatnonzero((bd == 0) & (fam == fam[i]))
        sims = feat_n[cands] @ feat_n[i]
        bi = int(np.argmax(sims))
        sim_v = float(sims[bi])
        j = int(cands[bi])
        if sim_v >= 0.70:
            pairs.append({
                "bd_idx": int(i), "stop_idx": j,
                "route_family": str(fam[i]), "off_form": str(off_form[i]),
                "sim": round(sim_v, 4),
                "exact_combo_match": bool(df_rc.loc[i, "route_combo_sorted"] == df_rc.loc[j, "route_combo_sorted"]),
                "bd_combo": str(df_rc.loc[i, "route_combo_sorted"]),
                "stop_combo": str(df_rc.loc[j, "route_combo_sorted"]),
                "bd_shell": str(df_phys.loc[i, "def_shell"]),
                "stop_shell": str(df_phys.loc[j, "def_shell"]),
                "bd_teams": f"W{int(df_phys.loc[i,'week'])} {df_phys.loc[i,'off_team']} vs {df_phys.loc[i,'def_team']}",
                "stop_teams": f"W{int(df_phys.loc[j,'week'])} {df_phys.loc[j,'off_team']} vs {df_phys.loc[j,'def_team']}",
                "bd_res": f"{df_phys.loc[i,'pass_result']} {df_phys.loc[i,'yards']:.1f}yd (EPA {df_phys.loc[i,'epa']:+.2f})",
                "stop_res": f"{df_phys.loc[j,'pass_result']} {df_phys.loc[j,'yards']:.1f}yd (EPA {df_phys.loc[j,'epa']:+.2f})",
                "bd_sep": f"{df_phys.loc[i,'sep_throw_yd']:.1f}->{df_phys.loc[i,'sep_arrival_yd']:.1f}",
                "stop_sep": f"{df_phys.loc[j,'sep_throw_yd']:.1f}->{df_phys.loc[j,'sep_arrival_yd']:.1f}",
                "bd_vlev": round(float(df_phys.loc[i, "vlev_throw_yd"]), 2),
                "stop_vlev": round(float(df_phys.loc[j, "vlev_throw_yd"]), 2),
            })

    bd_idxs = np.array([p["bd_idx"] for p in pairs])
    st_idxs = np.array([p["stop_idx"] for p in pairs])
    paired_stats = []
    for k, lbl, grp in PHYS_COLS:
        va = df_phys.loc[bd_idxs, k].to_numpy(float)
        vb = df_phys.loc[st_idxs, k].to_numpy(float)
        diff = va - vb
        pd_val = float(diff.mean() / (diff.std(ddof=1) + 1e-9))
        try:
            pv = float(wilcoxon(diff).pvalue)
        except Exception:
            pv = 1.0
        paired_stats.append({
            "key": k, "label": lbl, "group": grp,
            "bd_mean": round(float(va.mean()), 3), "stop_mean": round(float(vb.mean()), 3),
            "mean_diff": round(float(diff.mean()), 3),
            "paired_d": round(pd_val, 3), "p_val": round(pv, 5),
        })

    # Per-concept BD vs Stop Cohen's d
    concept_d = {}
    for rc_id, _, _ in RC_DEFS:
        sub = df_phys[df_rc["route_family_id"] == rc_id]
        concept_d[rc_id] = {k: round(cohens_d(sub.loc[sub["is_breakdown"] == 1, k].to_numpy(float), sub.loc[sub["is_breakdown"] == 0, k].to_numpy(float)), 3) for k, _, _ in PHYS_COLS}

    # Top showcases preferring exact 5-route match!
    top_pairs = sorted(pairs, key=lambda p: (int(p["exact_combo_match"]), p["sim"]), reverse=True)
    by_fam_top = {}
    for rc_id, _, _ in RC_DEFS:
        by_fam_top[rc_id] = [p for p in top_pairs if p["route_family"] == rc_id][:4]

    return {
        "n_pairs": len(pairs),
        "n_exact_5route_matches": int(sum(p["exact_combo_match"] for p in pairs)),
        "mean_similarity": round(float(np.mean([p["sim"] for p in pairs])), 4),
        "paired_stats": paired_stats,
        "concept_drivers_d": concept_d,
        "top_pairs_global": top_pairs[:16],
        "top_pairs_by_family": by_fam_top,
    }


def draw_route_tagged_field(ax: plt.Axes, ri: int, row: pd.Series, rc_row: pd.Series, xy_arr: np.ndarray, t_thr: int, oy0: float, title: str, subtitle: str) -> None:
    ax.set_facecolor("#0b2f1f")
    xa, ya = xy_arr[ri, 0], xy_arr[ri, 1]
    ytg = float(row["yards_to_go"])
    min_x, max_x = min(-9.0, float(xa.min()) - 2.0), max(ytg + 5.0, float(xa.max()) + 4.0)
    bot_y, top_y = -oy0, 53.3 - oy0
    min_y, max_y = max(bot_y - 1.5, float(ya.min()) - 3.5), min(top_y + 1.5, float(ya.max()) + 3.5)
    for yd in range(int(np.ceil(min_x / 5.0) * 5), int(max_x) + 1, 5):
        ax.axvline(yd, color="white", alpha=0.14, lw=0.7)
    ax.axvline(0.0, color="#38bdf8", ls="--", lw=1.2)
    ax.axvline(ytg, color="#facc15", ls="--", lw=1.2)
    ax.axhline(bot_y, color="white", alpha=0.45, lw=0.9)
    ax.axhline(top_y, color="white", alpha=0.45, lw=0.9)

    tn, dn = int(row["targ_node"]), int(row["nn_def_thr"])
    # Defenders
    for v in range(7, 14):
        is_d = v == dn
        ax.plot(xa[: t_thr + 1, v], ya[: t_thr + 1, v], color="#3b82f6", lw=2.2 if is_d else 1.0, alpha=0.95 if is_d else 0.45)
        ax.plot(xa[t_thr:, v], ya[t_thr:, v], color="#93c5fd", lw=1.6 if is_d else 0.8, alpha=0.9 if is_d else 0.35)
        ax.scatter(xa[-1, v], ya[-1, v], color="#1d4ed8" if is_d else "#60a5fa", edgecolor="white" if is_d else "none", s=58 if is_d else 24, zorder=6)

    # Offense 5 receivers with OFFICIAL NFL ROUTE TAGS!
    for idx_o, v in enumerate(range(2, 7)):
        is_t = v == tn
        rt = str(rc_row[f"off{idx_o+1}_route"])
        ax.plot(xa[: t_thr + 1, v], ya[: t_thr + 1, v], color="#ef4444" if is_t else "#f87171", lw=2.5 if is_t else 1.4, alpha=0.98 if is_t else 0.65)
        ax.plot(xa[t_thr:, v], ya[t_thr:, v], color="#fca5a5", lw=1.8 if is_t else 1.0, alpha=0.92 if is_t else 0.55)
        ax.scatter(xa[-1, v], ya[-1, v], color="#dc2626" if is_t else "#f87171", marker="^" if is_t else "o", edgecolor="white", lw=0.6, s=74 if is_t else 34, zorder=8)
        ax.text(xa[-1, v] + 0.7, ya[-1, v], rt, color="#fef08a" if is_t else "#e2e8f0", fontsize=6.4 if is_t else 5.4, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="#0f172a", alpha=0.72, edgecolor="none"))

    # QB & Ball
    ax.plot([xa[t_thr, 1], xa[-1, 0]], [ya[t_thr, 1], ya[-1, 0]], color="#f59e0b", ls=":", lw=1.8)
    ax.scatter(xa[t_thr, 1], ya[t_thr, 1], color="#fef08a", edgecolor="black", s=58, zorder=7)
    ax.scatter(xa[-1, 0], ya[-1, 0], color="#f59e0b", marker="*", edgecolor="black", s=110, zorder=10)
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.1, fontweight="bold", pad=4)
    ax.tick_params(labelsize=6.4)


def generate_route_figures(rep: Dict, fig2_cache: Dict, df_phys: pd.DataFrame, df_rc: pd.DataFrame, xy_arr: np.ndarray, oy0: np.ndarray) -> List[Dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    cids = [c["id"] for c in rep["cohorts"]]
    clbls = [c["short"] for c in rep["cohorts"]]

    # ---------------- FIG 1: 10 Route Cohorts Benchmark + 4-Target Matrix + 6x4 Coaching Matchup ----------------
    fig = plt.figure(figsize=(22.0, 13.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.05, 1.1], wspace=0.28, hspace=0.36)
    fig.suptitle(
        "Similar Offensive Route-Combination Comparison (Official NFL NGS 5-Receiver Route Tags, 2,482 / 2,492 Plays)",
        fontsize=13.8, fontweight="bold", y=0.975,
    )
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(cids))
    bw = 0.20
    r_raw = [rep["per_cohort"][c]["targets"]["breakdown"]["raw"]["roc_auc"] for c in cids]
    r_rul = [rep["per_cohort"][c]["targets"]["breakdown"]["rule"]["roc_auc"] for c in cids]
    r_sem = [max(rep["per_cohort"][c]["targets"]["breakdown"][k]["roc_auc"] for k in ("sem_global", "sem_route_warm")) for c in cids]
    r_ori = [max(rep["per_cohort"][c]["targets"]["breakdown"][k]["roc_auc"] for k in ("orig_global", "orig_route_warm")) for c in cids]
    ax.bar(x - 1.5 * bw, r_raw, bw, color="#94a3b8", label=f"Raw (x,y,s) (μ={np.mean(r_raw):.3f})")
    ax.bar(x - 0.5 * bw, r_rul, bw, color="#475569", label=f"Rule (8ch) (μ={np.mean(r_rul):.3f})")
    ax.bar(x + 0.5 * bw, r_sem, bw, color="#0284c7", label=f"Semantic (32d Best) (μ={np.mean(r_sem):.3f})")
    ax.bar(x + 1.5 * bw, r_ori, bw, color="#10b981", label=f"Original (D=512 Best) (μ={np.mean(r_ori):.3f})")
    ax.axvline(5.5, color="#0f172a", ls="--", lw=1.2)
    ax.text(2.5, 0.805, "Level A: 6 Official Route-Concept Families (RC1–RC6)", ha="center", fontsize=9.2, fontweight="bold")
    ax.text(7.5, 0.805, "Level B: Formation × Route Exact Calls (FC1–FC4)", ha="center", fontsize=9.2, fontweight="bold")
    ax.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, rotation=22, ha="right", fontsize=8.6, fontweight="bold")
    ax.set_ylim(0.45, 0.84)
    ax.set_ylabel("5-Fold CV ROC-AUC (Breakdown)", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) Defensive Breakdown Separation Inside Similar Offensive Route Combinations", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", ncol=4, fontsize=8.4, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # (B) 10 Route Cohorts x 4 Targets Best Winner Heatmap
    ax = fig.add_subplot(gs[1, 0])
    tgts = [("breakdown", "Breakdown"), ("productive_comp", "Prod vs Trap"), ("complete", "Pass Comp"), ("safety_rotation", "Shell Rot")]
    hm = np.zeros((len(cids), len(tgts)))
    an = np.empty_like(hm, dtype=object)
    for r, cid in enumerate(cids):
        for c, (tk, _) in enumerate(tgts):
            td = rep["per_cohort"][cid]["targets"][tk]
            cs = {"R": max(td["raw"]["roc_auc"], td["rule"]["roc_auc"]), "S": max(td["sem_global"]["roc_auc"], td["sem_route_warm"]["roc_auc"]), "O": max(td["orig_global"]["roc_auc"], td["orig_route_warm"]["roc_auc"])}
            wk = max(cs, key=cs.get)
            hm[r, c] = cs[wk]
            an[r, c] = f"{wk}: {cs[wk]:.3f}"
    sns.heatmap(hm, annot=an, fmt="", cmap="YlGnBu", vmin=0.55, vmax=0.88,
                xticklabels=[l for _, l in tgts], yticklabels=clbls, ax=ax, linewidths=0.5, linecolor="white",
                annot_kws={"fontsize": 7.7, "fontweight": "bold"}, cbar_kws={"label": "Best 5-Fold ROC-AUC"})
    ax.set_title("(B) 10 Route Cohorts × 4 Targets (O=Orig, S=Sem, R=Raw/Rule)", fontsize=10.6, fontweight="bold")

    # (C) 6 Route Concepts x 4 Defense Shells Empirical Matchup Matrix
    ax = fig.add_subplot(gs[1, 1])
    mm = rep["matchup_matrix_6x4"]
    rc_ids = [k for k, _, _ in RC_DEFS]
    bm = np.zeros((len(rc_ids), len(DEF_SHELL_ORDER)))
    ba = np.empty_like(bm, dtype=object)
    for r, rc in enumerate(rc_ids):
        for c, ds in enumerate(DEF_SHELL_ORDER):
            cell = mm[rc][ds]
            bm[r, c] = cell["bd_rate"] * 100
            ba[r, c] = f"{cell['bd_rate']*100:.1f}%\nEPA {cell['mean_epa']:+.2f}\n(n={cell['n']})"
    sns.heatmap(bm, annot=ba, fmt="", cmap="YlOrRd", vmin=6, vmax=28,
                xticklabels=["1H-Press", "1H-Off", "2H-Press", "2H-Off"],
                yticklabels=[RC_SHORT[r] for r in rc_ids], ax=ax, linewidths=0.6, linecolor="white",
                annot_kws={"fontsize": 7.6, "fontweight": "bold"}, cbar_kws={"label": "Empirical Breakdown Rate (%)"})
    ax.set_title("(C) NFL Coaching Matchup Matrix: 6 Route Concepts × 4 Defense Shells", fontsize=10.6, fontweight="bold")

    fig.subplots_adjust(left=0.09, right=0.985, top=0.915, bottom=0.08)
    p1 = OUT_DIR / "route_fig1_10cohorts_benchmark_and_matchup_matrix.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)

    # ---------------- FIG 2: 6 Route Concepts UMAP Atlas ----------------
    fig, axes = plt.subplots(6, 4, figsize=(20.5, 22.0))
    fig.suptitle(
        "UMAP Separation Atlas Inside Each of the 6 Official NFL Route-Combination Concepts (Breakdown vs Stop)\n"
        "Sky-Blue Circles = Normal Stop | Crimson Triangles = Breakdown | Contours = Breakdown KDE Density",
        fontsize=13.8, fontweight="bold", y=0.985,
    )
    chdrs = ["1. Raw Direct UMAP\n(No TULCA)", "2. Raw + 4D TULCA\n+ Euclidean UMAP", "3. Semantic (32d)\n+ 4D TULCA + UMAP", "4. Original (D=512)\n+ 4D TULCA + UMAP"]
    for r, (rc_id, rc_sh, _) in enumerate(RC_DEFS):
        ent = fig2_cache[rc_id]
        y = ent["y"]
        pans = [
            (ent["raw_pre"], f"F={ent['raw_pre_f']:.2f} | No TULCA", "Raw Pre"),
            (ent["raw_euc"], f"F={ent['raw_f']:.2f} | Lift={ent['raw_l']:.2f}x | OOF={ent['raw_oof']:.3f}", "Raw+TULCA"),
            (ent["sem_euc"], f"F={ent['sem_f']:.2f} | Lift={ent['sem_l']:.2f}x | OOF={ent['sem_oof']:.3f}", f"Sem {ent['sem_vk']}"),
            (ent["ori_euc"], f"F={ent['ori_f']:.2f} | Lift={ent['ori_l']:.2f}x | OOF={ent['ori_oof']:.3f}", f"Orig {ent['ori_vk']}"),
        ]
        for c, (pts, sub, tag) in enumerate(pans):
            ax = axes[r, c]
            p0, p1_b = pts[y == 0], pts[y == 1]
            if len(p1_b) >= 12:
                try:
                    xx, yy = np.mgrid[pts[:, 0].min() - 0.5:pts[:, 0].max() + 0.5:55j, pts[:, 1].min() - 0.5:pts[:, 1].max() + 0.5:55j]
                    zz = np.reshape(gaussian_kde(p1_b.T, bw_method=0.65)(np.vstack([xx.ravel(), yy.ravel()])).T, xx.shape)
                    lv = np.quantile(zz[zz > zz.max() * 0.15], [0.3, 0.6, 0.85])
                    ax.contourf(xx, yy, zz, levels=np.unique(lv), cmap="Reds", alpha=0.16, zorder=1)
                except Exception:
                    pass
            ax.scatter(p0[:, 0], p0[:, 1], c="#38bdf8", s=14, alpha=0.44, lw=0, zorder=2)
            ax.scatter(p1_b[:, 0], p1_b[:, 1], c="#e11d48", s=28, alpha=0.86, marker="^", edgecolor="white", lw=0.3, zorder=3)
            c0, c1 = p0.mean(0), p1_b.mean(0)
            ax.plot([c0[0], c1[0]], [c0[1], c1[1]], ls="--", lw=1.1, color="#111827", zorder=4)
            ax.scatter([c0[0]], [c0[1]], c="#0284c7", s=74, edgecolor="white", lw=1.1, zorder=5)
            ax.scatter([c1[0]], [c1[1]], c="#9f1239", s=100, marker="*", edgecolor="white", lw=0.8, zorder=6)
            ax.set_title(f"{tag}\n{sub}", fontsize=8.3, fontweight="bold", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{rc_sh}\n(N={len(y)}, BD={int(y.sum())})", fontsize=9.0, fontweight="bold", labelpad=8)
            if r == 0:
                ax.text(0.5, 1.24, chdrs[c], transform=ax.transAxes, ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.905, bottom=0.025, wspace=0.14, hspace=0.30)
    p2 = OUT_DIR / "route_fig2_6route_concepts_umap_atlas.png"
    fig.savefig(p2, dpi=210)
    plt.close(fig)

    # ---------------- FIG 3: Twin-Route Matched Pairs & Concept-Specific Drivers ----------------
    fig, axes = plt.subplots(1, 2, figsize=(21.0, 9.6))
    tw = rep["twin_route_analysis"]
    fig.suptitle(
        f"Twin-Route Matched-Pair Analysis (N={tw['n_pairs']} Pairs, Mean Route Sim={tw['mean_similarity']:.3f}, Exact 5-Route Matches={tw['n_exact_5route_matches']})\n"
        "Holding Offensive Formation + Route Combination + Early 2.0s Stems Nearly Identical: What Flips Breakdown vs Stop?",
        fontsize=13.0, fontweight="bold", y=0.975,
    )
    ax = axes[0]
    ps = sorted(tw["paired_stats"], key=lambda r: abs(r["paired_d"]), reverse=True)[:13]
    yp = np.arange(len(ps))
    ax.barh(yp, [d["paired_d"] for d in ps], color=["#e11d48" if d["paired_d"] > 0 else "#0284c7" for d in ps])
    ax.axvline(0.0, color="#111827", lw=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels([d["label"] for d in ps], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    xmax_d = max(abs(d["paired_d"]) for d in ps) + 0.20
    ax.set_xlim(-xmax_d, xmax_d)
    for i, d in enumerate(ps):
        st = "**" if d["p_val"] < 0.01 else ("*" if d["p_val"] < 0.05 else "")
        ax.text(d["paired_d"] + (0.02 if d["paired_d"] >= 0 else -0.02), i, f"{d['paired_d']:+.2f}{st}",
                va="center", ha="left" if d["paired_d"] >= 0 else "right", fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Paired Cohen's d (Breakdown Twin − Stopped Twin, Wilcoxon Test)", fontsize=9.8, fontweight="bold")
    ax.set_title("(A) Twin-Route Paired Differences (*p<0.05, **p<0.01)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    d_keys = ["air_yards", "air_minus_ytg_yd", "time_to_throw_s", "ball_flight_s", "vlev_throw_yd", "is_stacked_throw", "sep_throw_yd", "sep_arrival_yd", "db_closing_yd", "lane_clear_throw_yd", "rec_speed_arrival_yd_s", "safety_depth_throw_yd"]
    k2l = {k: l for k, l, _ in PHYS_COLS}
    cmat = np.array([[tw["concept_drivers_d"][rc][k] for rc in rc_ids] for k in d_keys])
    sns.heatmap(cmat, annot=True, fmt="+.2f", cmap="RdBu_r", center=0.0, vmin=-0.9, vmax=0.9,
                xticklabels=[RC_SHORT[rc] for rc in rc_ids], yticklabels=[k2l[k] for k in d_keys],
                ax=ax, linewidths=0.5, linecolor="white", annot_kws={"fontsize": 7.6, "fontweight": "bold"},
                cbar_kws={"label": "Cohen's d (Breakdown − Stop)"})
    ax.tick_params(axis="x", rotation=22, labelsize=8.4)
    ax.set_title("(B) Route-Concept-Specific Breakdown Drivers (RC1–RC6)", fontsize=11.0, fontweight="bold")

    fig.tight_layout(rect=[0, 0.02, 1, 0.91])
    p3 = OUT_DIR / "route_fig3_twin_route_pairs_and_concept_drivers.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)

    # ---------------- FIG 4: 3x2 Exact Twin-Route 1:1 Field Comparisons ----------------
    fig, axes = plt.subplots(3, 2, figsize=(20.0, 14.5))
    fig.suptitle(
        "Twin-Route 1:1 NFL Field Comparisons: Exact/Near-Identical 5-Receiver Route Combinations with Opposite Outcomes\n"
        "Left = Breakdown Twin | Right = Defensive Stop Twin | Yellow/White Labels = Official NFL Route Tags (O1..O5)",
        fontsize=13.0, fontweight="bold", y=0.980,
    )
    t_thr_all = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)
    for r, rc_id in enumerate(["RC3_Mesh_Cross", "RC2_FourVerts_PostGo", "RC4_Flood_Sail_Out"]):
        tp = tw["top_pairs_by_family"][rc_id][0]
        for c, (idx_k, tag) in enumerate([("bd_idx", "BREAKDOWN TWIN"), ("stop_idx", "STOP TWIN")]):
            ri = tp[idx_k]
            row = df_phys.iloc[ri]
            rc_row = df_rc.iloc[ri]
            t1 = f"{RC_SHORT[rc_id]} [{tag}] ({tp['off_form']}, Sim={tp['sim']:.3f}{' EXACT!' if tp['exact_combo_match'] else ''}) — {tp['bd_teams' if c==0 else 'stop_teams']}"
            t2 = f"{tp['bd_res' if c==0 else 'stop_res']} | {row['def_shell']} | Sep {row['sep_throw_yd']:.1f}->{row['sep_arrival_yd']:.1f} | VLev {row['vlev_throw_yd']:+.1f}yd"
            draw_route_tagged_field(axes[r, c], ri, row, rc_row, xy_arr, int(t_thr_all[ri]), float(oy0[ri]), t1, t2)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.915, bottom=0.035, wspace=0.14, hspace=0.28)
    p4 = OUT_DIR / "route_fig4_twin_route_field_comparisons.png"
    fig.savefig(p4, dpi=210)
    plt.close(fig)

    return [
        {"key": "route_fig1", "title": "[ルート組合せ] 10コホート比較・4指標行列・6×4戦術相性マトリクス", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "route_fig2", "title": "[ルート組合せ] 公式6ルート概念 UMAP 分離アトラス", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "route_fig3", "title": "[ルート組合せ] 同一5ルート双子ペア要因 & 概念別ドライバ", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "route_fig4", "title": "[ルート組合せ] 同一5ルート双子 1:1 NFL フィールド比較図", "file": str(p4.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    for d in (OUT_DIR, CKPT_DIR, BUNDLES_ORIG, BUNDLES_SEM):
        d.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Similar Offensive Route-Combination Comparison Study | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    df_phys = pd.read_csv(PHYS_CSV)
    print("[1/5] Extracting & aligning official NFL NGS route tags at exact snap frame...")
    df_rc = extract_and_align_official_routes(z)

    x_clean = z["data"].astype(np.float32)
    x_shift = np.load(SHIFT_NPZ)["data"].astype(np.float32)
    x_sj = np.load(SJ_NPZ)["data"].astype(np.float32)
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)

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

    # Load Global checkpoints & extract embeddings
    global_sem_state = torch.load(PREV_SEM_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_sg = make_sem_model(b_clean, device)
    m_sg.load_state_dict({k: v.to(device) for k, v in global_sem_state.items()})
    Xs_g_c = extract_4d(m_sg, b_clean["x_rel"], b_clean["e_sem"], device, use_online_gnet=False)
    Xs_g_sh = extract_4d(m_sg, b_shift["x_rel"], b_shift["e_sem"], device, use_online_gnet=False)
    Xs_g_sj = extract_4d(m_sg, b_sj["x_rel"], b_sj["e_sem"], device, use_online_gnet=False)
    del m_sg
    torch.cuda.empty_cache()

    global_orig_state = torch.load(PREV_ORIG_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_og = make_orig_model(device)
    m_og.load_state_dict({k: v.to(device) for k, v in global_orig_state.items()})
    Xo_g_c, _ = extract_orig_4d_and_flat(m_og, x_clean, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sh, _ = extract_orig_4d_and_flat(m_og, x_shift, device, use_online_gnet=False, as_fp16=True)
    Xo_g_sj, _ = extract_orig_4d_and_flat(m_og, x_sj, device, use_online_gnet=False, as_fp16=True)
    del m_og
    torch.cuda.empty_cache()

    # Step 2: Train/load 12 Route-Concept Warm-Start SSL checkpoints (6 concepts x 2 archs)
    print("[2/5] Training/loading 12 Route-Concept Warm-Start SSL checkpoints (RC1..RC6)...")
    fam = df_rc["route_family_id"].to_numpy()
    warm_tensors = {"sem": {}, "orig": {}}
    for ri, (rc_id, rc_sh, _) in enumerate(RC_DEFS):
        idxs = np.flatnonzero(fam == rc_id)
        sc_p = CKPT_DIR / f"{rc_id}_sem_warm.pt"
        oc_p = CKPT_DIR / f"{rc_id}_orig_warm.pt"

        if sc_p.exists():
            m_sw = make_sem_model(b_clean, device)
            m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(sc_p, map_location="cpu", weights_only=False).items()})
        else:
            m_sw, _, _ = train_sem_ssl(f"RC_{rc_id}_Sem", b_clean, idxs, epochs=25, lr=3.0e-4, batch_size=64, init_state=global_sem_state, ema_momentum=0.990, min_best_epoch=4, seed=242 + ri, warmup_epochs=3)
            torch.save({k: v.detach().cpu().clone() for k, v in m_sw.state_dict().items()}, sc_p)
        warm_tensors["sem"][rc_id] = (
            extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False),
            extract_4d(m_sw, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False),
            extract_4d(m_sw, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False),
            idxs,
        )
        del m_sw
        torch.cuda.empty_cache()

        if oc_p.exists():
            m_ow = make_orig_model(device)
            m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(oc_p, map_location="cpu", weights_only=False).items()})
        else:
            m_ow, _, _ = train_orig_ssl(f"RC_{rc_id}_Orig", x_clean, idxs, epochs=25, lr=3.0e-4, batch_size=64, init_state=global_orig_state, mask_ratio=0.80, ema_momentum=0.990, warmup_epochs=3, warmup_distill=8.0, min_best_epoch=4, seed=342 + ri)
            torch.save({k: v.detach().cpu().clone() for k, v in m_ow.state_dict().items()}, oc_p)
        warm_tensors["orig"][rc_id] = (
            extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)[0],
            extract_orig_4d_and_flat(m_ow, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)[0],
            extract_orig_4d_and_flat(m_ow, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)[0],
            idxs,
        )
        del m_ow
        torch.cuda.empty_cache()
        print(f"  [{ri+1}/6] {rc_id} (N={len(idxs)}) warm-start ready!", flush=True)

    # Targets
    xa_all = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    t_thr = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)
    n_d0 = (xa_all[:, 0, 0, 7:14] >= 10.0).sum(axis=1)
    n_dt = (xa_all[np.arange(len(df_phys)), 0, t_thr, 7:14] >= 12.0).sum(axis=1)
    y_targets = {
        "breakdown": (z["is_breakdown"].astype(np.int64), np.ones(len(df_phys), bool)),
        "productive_comp": ((df_phys["epa"].to_numpy() > 0).astype(np.int64), df_phys["is_complete"].to_numpy() == 1),
        "complete": (df_phys["is_complete"].to_numpy(np.int64), np.ones(len(df_phys), bool)),
        "safety_rotation": ((n_d0 != np.clip(n_dt, 1, 2)).astype(np.int64), np.ones(len(df_phys), bool)),
    }

    # Define 10 cohorts (6 RC + 4 FC)
    off_form = z["off_form"].astype(str)
    cohorts = [
        {"id": rc_id, "group": "concept", "parent_rc": rc_id, "short": rc_sh, "title_ja": rc_ja, "idxs": np.flatnonzero(fam == rc_id)}
        for rc_id, rc_sh, rc_ja in RC_DEFS
    ] + [
        {"id": "FC1_3x1_x_MeshCross", "group": "exact", "parent_rc": "RC3_Mesh_Cross", "short": "3x1 × Mesh/Cross", "title_ja": "3x1_Trips × メッシュ/クロス", "idxs": np.flatnonzero((off_form == "3x1_Trips") & (fam == "RC3_Mesh_Cross"))},
        {"id": "FC2_3x1_x_SlantQuick", "group": "exact", "parent_rc": "RC6_Slant_Flat_Quick", "short": "3x1 × Slant/Quick", "title_ja": "3x1_Trips × スラント/クイック", "idxs": np.flatnonzero((off_form == "3x1_Trips") & (fam == "RC6_Slant_Flat_Quick"))},
        {"id": "FC3_2x2_x_SlantQuick", "group": "exact", "parent_rc": "RC6_Slant_Flat_Quick", "short": "2x2 × Slant/Quick", "title_ja": "2x2_Balanced × スラント/クイック", "idxs": np.flatnonzero((off_form == "2x2_Balanced") & (fam == "RC6_Slant_Flat_Quick"))},
        {"id": "FC4_3x1_x_FloodOut", "group": "exact", "parent_rc": "RC4_Flood_Sail_Out", "short": "3x1 × Flood/Out", "title_ja": "3x1_Trips × フラッド/アウト", "idxs": np.flatnonzero((off_form == "3x1_Trips") & (fam == "RC4_Flood_Sail_Out"))},
    ]

    rep: Dict = {
        "meta": {"num_cohorts": len(cohorts), "route_coverage": f"{int((fam!='Other').sum())}/{len(fam)}"},
        "cohorts": [{k: c[k] for k in ("id", "group", "parent_rc", "short", "title_ja")} | {"n": int(len(c["idxs"])), "bd": int(z["is_breakdown"][c["idxs"]].sum())} for c in cohorts],
        "per_cohort": {},
        "matchup_matrix_6x4": {},
        "twin_route_analysis": {},
        "figures": [],
    }
    fig2_cache: Dict = {}

    print("[3/5] Evaluating 10 Route Cohorts x 6 Models x 4 Targets + UMAP + Bundles...")
    for ci, co in enumerate(cohorts):
        t0 = time.time()
        cid, idxs, prc = co["id"], co["idxs"], co["parent_rc"]
        # Map idxs into parent RC warm-start tensor positions
        p_idxs = warm_tensors["sem"][prc][3]
        pos_map = {int(v): k for k, v in enumerate(p_idxs)}
        w_loc = np.array([pos_map[int(v)] for v in idxs], dtype=np.int64)

        m_tensors = {
            "raw": (X_raw_c[idxs], X_raw_sh[idxs], X_raw_sj[idxs]),
            "rule": (X_rule_c[idxs], X_rule_sh[idxs], X_rule_sj[idxs]),
            "sem_global": (Xs_g_c[idxs], Xs_g_sh[idxs], Xs_g_sj[idxs]),
            "sem_route_warm": (warm_tensors["sem"][prc][0][w_loc], warm_tensors["sem"][prc][1][w_loc], warm_tensors["sem"][prc][2][w_loc]),
            "orig_global": (Xo_g_c[idxs], Xo_g_sh[idxs], Xo_g_sj[idxs]),
            "orig_route_warm": (warm_tensors["orig"][prc][0][w_loc], warm_tensors["orig"][prc][1][w_loc], warm_tensors["orig"][prc][2][w_loc]),
        }

        tgt_res = {}
        for tk, (y_all, m_all) in y_targets.items():
            lm = m_all[idxs]
            lidx = np.flatnonzero(lm)
            yc = y_all[idxs][lidx]
            def _eval(mk: str):
                xc, xsh, xsj = m_tensors[mk]
                return mk, eval_cv5_tulca(xc[lidx], xsh[lidx], xsj[lidx], yc, seed=42)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                tgt_res[tk] = dict(ex.map(_eval, MODEL_ORDER))

        # Full-cohort BD UMAP bundles & OOF UMAP for RC1..RC6
        y_bd_c = z["is_breakdown"][idxs].astype(np.int64)
        X_tac_c = X_rule_c[idxs]
        save_o = {"row_idx": idxs.astype(np.int64), "y_bd": y_bd_c}
        save_s = {"row_idx": idxs.astype(np.int64), "y_bd": y_bd_c}
        fsum_o, fsum_s = {}, {}
        for mk, sdict, fsum in [
            ("raw", None, None),
            ("sem_global", save_s, fsum_s), ("sem_route_warm", save_s, fsum_s),
            ("orig_global", save_o, fsum_o), ("orig_route_warm", save_o, fsum_o),
        ]:
            fs, arrs = fit_full_bd_bundle(m_tensors[mk][0], X_tac_c, tac_names, y_bd_c)
            if mk == "raw":
                for ak, av in arrs.items():
                    save_o[f"raw_{ak}"] = av
                    save_s[f"raw_{ak}"] = av
                fsum_o["raw"] = fs
                fsum_s["raw"] = fs
            else:
                pref = "global" if mk.endswith("global") else "warmstart"
                for ak, av in arrs.items():
                    sdict[f"{pref}_{ak}"] = av
                fsum[pref] = fs

        save_o["summary_json"] = np.array([json.dumps({"models": fsum_o}, ensure_ascii=False)])
        save_s["summary_json"] = np.array([json.dumps({"models": fsum_s}, ensure_ascii=False)])
        np.savez_compressed(BUNDLES_ORIG / f"{cid}.npz", **save_o)
        np.savez_compressed(BUNDLES_SEM / f"{cid}.npz", **save_s)

        oof_um = {}
        if co["group"] == "concept":
            sb_k = max(("sem_global", "sem_route_warm"), key=lambda k: tgt_res["breakdown"][k]["roc_auc"])
            ob_k = max(("orig_global", "orig_route_warm"), key=lambda k: tgt_res["breakdown"][k]["roc_auc"])
            oof_um = {
                "raw": eval_oof_umap_euc(m_tensors["raw"][0], y_bd_c),
                sb_k: eval_oof_umap_euc(m_tensors[sb_k][0], y_bd_c),
                ob_k: eval_oof_umap_euc(m_tensors[ob_k][0], y_bd_c),
            }
            sp = "global" if sb_k.endswith("global") else "warmstart"
            op = "global" if ob_k.endswith("global") else "warmstart"
            fig2_cache[cid] = {
                "y": y_bd_c,
                "raw_pre": save_o["raw_pre_umap"], "raw_pre_f": fsum_o["raw"]["pre_umap"]["fisher_2d"],
                "raw_euc": save_o["raw_disc_umap_euc"], "raw_f": fsum_o["raw"]["umap_euc"]["fisher_2d"], "raw_l": fsum_o["raw"]["umap_euc"]["knn15_lift"], "raw_oof": oof_um["raw"]["oof_umap_rbf_roc"],
                "sem_euc": save_s[f"{sp}_disc_umap_euc"], "sem_f": fsum_s[sp]["umap_euc"]["fisher_2d"], "sem_l": fsum_s[sp]["umap_euc"]["knn15_lift"], "sem_oof": oof_um[sb_k]["oof_umap_rbf_roc"], "sem_vk": sp[:4],
                "ori_euc": save_o[f"{op}_disc_umap_euc"], "ori_f": fsum_o[op]["umap_euc"]["fisher_2d"], "ori_l": fsum_o[op]["umap_euc"]["knn15_lift"], "ori_oof": oof_um[ob_k]["oof_umap_rbf_roc"], "ori_vk": op[:4],
            }

        rep["per_cohort"][cid] = {"targets": tgt_res, "full_bd_2d": {"orig": fsum_o, "sem": fsum_s}, "oof_umap_bd": oof_um}
        bd = tgt_res["breakdown"]
        print(f"  [{ci+1:2d}/10] {cid:22s} | BD ROC: Raw={bd['raw']['roc_auc']:.3f} Rule={bd['rule']['roc_auc']:.3f} Sem={max(bd['sem_global']['roc_auc'], bd['sem_route_warm']['roc_auc']):.3f} Orig={max(bd['orig_global']['roc_auc'], bd['orig_route_warm']['roc_auc']):.3f} ({time.time()-t0:.1f}s)", flush=True)

    # 6x4 Empirical Route Concept x Defense Shell Matrix
    for rc_id, _, _ in RC_DEFS:
        rep["matchup_matrix_6x4"][rc_id] = {}
        for ds in DEF_SHELL_ORDER:
            sub = df_phys[(df_rc["route_family_id"] == rc_id) & (df_phys["def_shell"] == ds)]
            rep["matchup_matrix_6x4"][rc_id][ds] = {
                "n": int(len(sub)),
                "bd_rate": round(float(sub["is_breakdown"].mean()) if len(sub) else 0.0, 4),
                "comp_rate": round(float(sub["is_complete"].mean()) if len(sub) else 0.0, 4),
                "trap_comp_rate": round(float((sub["outcome_4way"] == 1).mean()) if len(sub) else 0.0, 4),
                "mean_epa": round(float(sub["epa"].mean()) if len(sub) else 0.0, 3),
                "mean_yards": round(float(sub["yards"].mean()) if len(sub) else 0.0, 2),
            }

    print("[4/5] Running Twin-Route matched-pair analysis...")
    rep["twin_route_analysis"] = run_twin_route_analysis(z, df_phys, df_rc)
    print(f"  Twin pairs: {rep['twin_route_analysis']['n_pairs']} (exact 5-route matches={rep['twin_route_analysis']['n_exact_5route_matches']}, mean sim={rep['twin_route_analysis']['mean_similarity']:.3f})")

    print("[5/5] Generating 4 publication-grade figures & saving report...")
    figs = generate_route_figures(rep, fig2_cache, df_phys, df_rc, xy_arr, oy0)
    rep["figures"] = figs

    rep_path = OUT_DIR / "route_combo_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    mm_full = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm_full["figures"] if not fg["key"].startswith("route_fig")]
    mm_full["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm_full, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== ROUTE COMBINATION STUDY COMPLETE in {time.time() - t_all:.1f}s -> {rep_path} ===")


if __name__ == "__main__":
    main()
