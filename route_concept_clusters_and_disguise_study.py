"""
Within-Route-Concept C1-C4 Cluster Deep Dive & Defensive Coverage Disguise Cross-Analysis
(`route_concept_clusters_and_disguise_study.py`).

Uses the 12 cached Route-Concept Warm-Start SSL checkpoints (`RC1..RC6 x {sem, orig}`),
the 2 global SSL checkpoints, exact 100% left->right canonical tracking coordinates
(`nfl_plays_T64_noblitz_arrived_tactic_labeled.npz` sliced at `t_throw_idx`),
and official NFL NGS per-receiver route tags (`noblitz2492_official_route_combinations.csv`)
to execute two deep analyses:

  Part 1 — Within-Route-Concept `C1..C4` Sub-Cluster Deep Dive (`RC1..RC6` + `FC1..FC4`,
           both `Original SA-TDGFormer Direct D=512` and `Semantic SA-TDGFormer 32d`):
    - Ward K=4 clustering on each cohort's best Post-TULCA Euclidean UMAP (`disc_umap_euc`).
    - Canonical ordering C1 (lowest BD / shallow trap) -> C4 (highest BD / vertical stack).
    - Targeted official NFL route tag distribution (`off{targ_node-1}_route`) & 4 read tiers
      inside each (Route Concept, Cluster Ck).
    - 23 real-unit physical & safety-rotation feature fingerprints + Kruskal-Wallis H, p.
    - Within-(Route Concept, Cluster Ck) Success (EPA>0) vs Failure (EPA<=0) Cohen's d & MWU p.
    - Representative plays (Success/Breakdown & Failure/Trap) for 1-click NFL field playback.
    - Non-destructively patches `cluster_c4_euc`, `disguise_4way`, `is_disguised`, and
      `target_route` back into all 20 NPZ bundles (`bundles_orig/*.npz`, `bundles_sem/*.npz`).

  Part 2 — Cross-Analysis: 6 Route Concepts x 4 Defensive Coverage Disguise Modes:
    - Rigorous 4-way Pre-Snap (t=0) -> Post-Snap Throw (t=t_thr) Safety Shell Disguise Taxonomy:
        0: Static_1H        (Honest 1-High Show -> 1-High Shell)
        1: Static_2H        (Honest 2-High Show -> 2-High Shell)
        2: Disguise_2H_to_1H (2-High Pre-Snap -> 1-High Spin / Buzz / Robber)
        3: Disguise_1H_to_2H (1-High Pre-Snap -> 2-High Invert / Tampa-2 Drop)
    - 24-cell empirical interaction matrix (BD%, Comp%, Trap%, INT%, EPA, Yards, TTT, VLev,
      Sep, LaneClear, Safety Rotation Disp, C1-C4 occupancy, Target Read Tier shift).
    - Hypothesis tests: `2H->1H Robber vs Static 2H` and `1H->2H Invert vs Static 1H`
      impact (delta EPA, delta BD%, delta Trap%, MWU p) per Route Concept.
    - Leak-free 5-Fold Stratified CV 4D TULCA benchmarks (preserving exact Direct D=512!):
        D1: Disguise Detection (`is_disguised`: Disguised vs Honest Static) inside RC1..RC6
        D2: Shell Inversion Direction (`2H->1H vs Static 2H`, `1H->2H vs Static 1H`)
        D3: Outcome Prediction (`Breakdown` & `EPA>0`) stratified on Disguised vs Static plays!

Outputs in `/home/riku/SA_TDGFormer/outputs/per_tactic_studio/route_disguise_cluster_study/`:
  - `route_clusters_and_disguise_report.json`
  - `noblitz2482_route_cluster_disguise.csv`
  - `rdisg_fig1_6concepts_c1_to_c4_atlas_and_target_selection.png`
  - `rdisg_fig2_physical_and_within_cluster_drivers_by_concept.png`
  - `rdisg_fig3_route_x_coverage_disguise_interaction.png`
  - `rdisg_fig4_disguise_vs_route_field_archetypes.png`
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
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kruskal, mannwhitneyu
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import tensorly as tl
import torch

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
from similar_route_combinations_study import (
    BASE_DIR,
    BUNDLES_ORIG,
    BUNDLES_SEM,
    CKPT_DIR,
    LABELED_NPZ,
    MODEL_ORDER,
    MULTI_METRICS_PATH,
    PHYS_CSV,
    PREV_ORIG_GLOBAL_CKPT,
    PREV_SEM_GLOBAL_CKPT,
    RAW_NB_NPZ,
    RC_DEFS,
    RC_JA,
    RC_SHORT,
    ROUTE_CSV,
    SHIFT_NPZ,
    SJ_NPZ,
    STUDIO_DIR,
    eval_cv5_tulca,
)
from train_per_tactic_tulca_studio import fit_tulca_weighted, standardize_mode0_stats
from train_semantic_and_metrics_11tactics import find_youden_threshold
from umap_cluster_characteristics_study import PHYS_COLS, cohens_d


OUT_DIR = STUDIO_DIR / "route_disguise_cluster_study"
ROUTE_REP_PATH = STUDIO_DIR / "route_combo_study" / "route_combo_report.json"

DISGUISE_KEYS = ["Static_1H", "Static_2H", "Disguise_2H_to_1H", "Disguise_1H_to_2H"]
DISGUISE_SHORT = {
    "Static_1H": "Static 1H",
    "Static_2H": "Static 2H",
    "Disguise_2H_to_1H": "2H->1H Robber",
    "Disguise_1H_to_2H": "1H->2H Invert",
}
DISGUISE_JA = {
    "Static_1H": "正直1-High維持 [Cov1/3]",
    "Static_2H": "正直2-High維持 [Cov2/4]",
    "Disguise_2H_to_1H": "2H偽装→1H回転・ロバー [Buzz/Robber]",
    "Disguise_1H_to_2H": "1H偽装→2H後退・タンパ2 [Invert/T2]",
}
DISGUISE_COLORS = {
    "Static_1H": "#64748b",
    "Static_2H": "#0284c7",
    "Disguise_2H_to_1H": "#dc2626",
    "Disguise_1H_to_2H": "#7c3aed",
}

CLUSTER_COLORS = ["#1d4ed8", "#0891b2", "#d97706", "#dc2626"]
READ_TIER_ORDER = [
    "Checkdown_Flat",
    "Quick_Stop",
    "Intermediate_Break",
    "Deep_Vertical",
]
READ_TIER_SHORT = {
    "Checkdown_Flat": "Checkdown/Flat",
    "Quick_Stop": "Quick (Hitch/Slant)",
    "Intermediate_Break": "Interm (Cross/Out/In)",
    "Deep_Vertical": "Deep (Go/Post/Cor)",
}
READ_TIER_COLORS = ["#0ea5e9", "#22c55e", "#f59e0b", "#dc2626"]

ROUTE_TO_TIER = {
    "FLAT": "Checkdown_Flat",
    "ANGLE": "Checkdown_Flat",
    "SCREEN": "Checkdown_Flat",
    "WHEEL": "Checkdown_Flat",
    "HITCH": "Quick_Stop",
    "SLANT": "Quick_Stop",
    "CROSS": "Intermediate_Break",
    "OUT": "Intermediate_Break",
    "IN": "Intermediate_Break",
    "GO": "Deep_Vertical",
    "POST": "Deep_Vertical",
    "CORNER": "Deep_Vertical",
    "NONE": "Checkdown_Flat",
}

EXTRA_PHYS_COLS = [
    ("safety_rot_disp_yd", "Safety Rot Disp (yd)", "Coverage Disguise"),
    ("safety_asym_shift_yd", "Safety Asym Shift (yd)", "Coverage Disguise"),
    ("d2_xt", "2nd Safety Depth Thr (yd)", "Coverage Disguise"),
    ("s2_x0", "2nd Safety Depth Snap (yd)", "Coverage Disguise"),
]
ALL_PHYS_COLS = list(PHYS_COLS) + EXTRA_PHYS_COLS


def compute_disguise_and_target_routes(
    z: np.lib.npyio.NpzFile,
    df_phys: pd.DataFrame,
    df_rc: pd.DataFrame,
) -> pd.DataFrame:
    """Compute rigorous 4-way Pre-Snap -> Post-Snap Coverage Disguise & Targeted Route Tag."""
    xy = z["data"][:, :2, :, :].astype(np.float32) * float(z["xy_rms"])  # (N, 2, 64, 14)
    N = len(df_phys)
    t_thr = df_phys["t_throw_idx"].to_numpy(dtype=np.int64)
    rows = np.arange(N)

    # Strict 7 defensive coverage nodes: indices 7..13 (slice 7:14)
    def_x0 = xy[:, 0, 0, 7:14]
    def_y0 = xy[:, 1, 0, 7:14]
    def_xt = xy[rows, 0, t_thr, 7:14]
    def_yt = xy[rows, 1, t_thr, 7:14]

    # Top-2 deepest defenders at ball snap (t = 0)
    idx0 = np.argsort(-def_x0, axis=1)
    s1_loc = idx0[:, 0]
    s2_loc = idx0[:, 1]
    s1_x0 = def_x0[rows, s1_loc]
    s2_x0 = def_x0[rows, s2_loc]
    s1_y0 = def_y0[rows, s1_loc]
    s2_y0 = def_y0[rows, s2_loc]

    # Same two defenders tracked to throw frame (t = t_thr)
    s1_xt_same = def_xt[rows, s1_loc]
    s2_xt_same = def_xt[rows, s2_loc]
    s1_yt_same = def_yt[rows, s1_loc]
    s2_yt_same = def_yt[rows, s2_loc]

    s1_disp = np.hypot(s1_xt_same - s1_x0, s1_yt_same - s1_y0)
    s2_disp = np.hypot(s2_xt_same - s2_x0, s2_yt_same - s2_y0)
    safety_rot_disp_yd = np.maximum(s1_disp, s2_disp)
    safety_asym_shift_yd = np.abs((s1_xt_same - s2_xt_same) - (s1_x0 - s2_x0))

    # Top-2 deepest defenders at throw (t = t_thr)
    idxt = np.argsort(-def_xt, axis=1)
    d1_xt = def_xt[rows, idxt[:, 0]]
    d2_xt = def_xt[rows, idxt[:, 1]]

    # Rigorous 4-Way Coverage Disguise Taxonomy (verified counts: 1197 / 531 / 440 / 324)
    pre_2h = (s2_x0 >= 9.5) & ((s1_x0 - s2_x0) <= 3.5)
    post_2h_from_2h = (np.minimum(s1_xt_same, s2_xt_same) >= 11.5) & (
        np.abs(s1_xt_same - s2_xt_same) <= 4.0
    )
    post_2h_from_1h = (d2_xt >= 12.5) & ((d1_xt - d2_xt) <= 4.0)

    disg_id = np.where(
        pre_2h & post_2h_from_2h,
        1,
        np.where(
            pre_2h & (~post_2h_from_2h),
            2,
            np.where((~pre_2h) & post_2h_from_1h, 3, 0),
        ),
    ).astype(np.int64)
    disg_key = np.array([DISGUISE_KEYS[k] for k in disg_id], dtype=object)
    is_disguised = ((disg_id == 2) | (disg_id == 3)).astype(np.int64)

    # Targeted Official NFL Route Tag (`targ_node` in {2..6} -> `off{targ_node-1}_route`)
    tn = df_phys["targ_node"].to_numpy(dtype=np.int64)
    target_route = np.array(
        [str(df_rc.iloc[i][f"off{int(tn[i]) - 1}_route"]) for i in range(N)],
        dtype=object,
    )
    target_read_tier = np.array(
        [ROUTE_TO_TIER.get(r, "Checkdown_Flat") for r in target_route],
        dtype=object,
    )

    out = df_phys.copy()
    out["route_family_id"] = df_rc["route_family_id"].astype(str).to_numpy()
    out["route_combo_sorted"] = df_rc["route_combo_sorted"].astype(str).to_numpy()
    out["route_combo_strong2weak"] = df_rc["route_combo_strong2weak"].astype(str).to_numpy()
    for o in range(1, 6):
        out[f"off{o}_route"] = df_rc[f"off{o}_route"].astype(str).to_numpy()

    out["pre_2high_show"] = pre_2h.astype(np.int64)
    out["disguise_id"] = disg_id
    out["disguise_key"] = disg_key
    out["is_disguised"] = is_disguised
    out["s1_node0"] = (7 + s1_loc).astype(np.int64)
    out["s2_node0"] = (7 + s2_loc).astype(np.int64)
    out["s1_x0"] = s1_x0
    out["s2_x0"] = s2_x0
    out["s1_xt_same"] = s1_xt_same
    out["s2_xt_same"] = s2_xt_same
    out["d1_xt"] = d1_xt
    out["d2_xt"] = d2_xt
    out["safety_rot_disp_yd"] = safety_rot_disp_yd
    out["safety_asym_shift_yd"] = safety_asym_shift_yd
    out["delta_s1_x_yd"] = s1_xt_same - s1_x0
    out["delta_s2_x_yd"] = s2_xt_same - s2_x0
    out["target_route"] = target_route
    out["target_read_tier"] = target_read_tier
    return out


def make_cluster_label_ja(top_rt: str, bd_rate: float, trap_rate: float, mean_epa: float, rank_idx: int) -> Tuple[str, str]:
    rt_lbl = top_rt if top_rt != "NONE" else "SHORT"
    if rank_idx == 0:
        if trap_rate >= 0.24:
            return f"{rt_lbl}逃げ・罠捕球型", f"{rt_lbl} Rally-Trap"
        return f"{rt_lbl}封じ・停滞型", f"{rt_lbl} Suppressed"
    if rank_idx == 1:
        if trap_rate >= 0.20:
            return f"{rt_lbl}圧縮・短利得型", f"{rt_lbl} Compressed"
        return f"{rt_lbl}競り合い・中立型", f"{rt_lbl} Contested"
    if rank_idx == 2:
        if mean_epa >= 0.25:
            return f"{rt_lbl}貫通・効率ゲイン型", f"{rt_lbl} Efficient Gain"
        return f"{rt_lbl}中層展開・境界型", f"{rt_lbl} Intermediate Zone"
    # rank_idx == 3
    if bd_rate >= 0.30:
        return f"{rt_lbl}爆発崩壊ホットスポット", f"{rt_lbl} BD Hotspot"
    return f"{rt_lbl}高EPA・優位突破型", f"{rt_lbl} High-EPA Edge"


def safe_mwu_p(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return 1.0
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def profile_cohort_clusters(
    cid: str,
    arch: str,
    best_vk: str,
    df_all: pd.DataFrame,
    ridx: np.ndarray,
    pts_euc: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict]:
    """Ward K=4 clustering on standardized Euclidean UMAP + deep profiling."""
    sub = df_all.iloc[ridx].copy().reset_index(drop=True)
    Z = StandardScaler().fit_transform(pts_euc.astype(np.float64))
    raw_lbl = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Z)

    # Canonical ordering C1 -> C4: lowest BD/EPA/air -> highest BD/EPA/air
    air_all = sub["air_yards"].to_numpy(float)
    air_std = (air_all - air_all.mean()) / (air_all.std() + 1e-9)
    scores = []
    for k in range(4):
        m = raw_lbl == k
        sc = float(sub.loc[m, "is_breakdown"].mean()) * 2.0 + float(sub.loc[m, "epa"].mean()) * 0.35 + float(air_std[m].mean()) * 0.20
        scores.append((sc, k))
    scores.sort(key=lambda x: x[0])
    remap = {old_k: new_k for new_k, (_, old_k) in enumerate(scores)}
    c4 = np.array([remap[int(v)] for v in raw_lbl], dtype=np.int64)
    sub["c4"] = c4

    # Kruskal-Wallis across C1..C4 for all 23 features
    kw_results = {}
    for fk, flbl, fgrp in ALL_PHYS_COLS:
        groups = [sub.loc[sub["c4"] == k, fk].to_numpy(float) for k in range(4)]
        if all(len(g) >= 2 for g in groups):
            try:
                H, pv = kruskal(*groups)
                kw_results[fk] = {"label": flbl, "group": fgrp, "H": round(float(H), 2), "p_val": float(pv)}
            except Exception:
                kw_results[fk] = {"label": flbl, "group": fgrp, "H": 0.0, "p_val": 1.0}

    clusters_out = []
    for k in range(4):
        ck = sub[sub["c4"] == k]
        n = int(len(ck))
        bd_rate = float(ck["is_breakdown"].mean())
        comp_m = ck["is_complete"].to_numpy() == 1
        comp_rate = float(comp_m.mean())
        trap_m = ck["outcome_4way"].to_numpy() == 1
        trap_rate = float(trap_m.mean())
        trap_of_comp = float(trap_m.sum() / max(1, comp_m.sum()))
        eff_rate = float((ck["outcome_4way"].to_numpy() == 2).mean())
        inc_int_rate = float((ck["outcome_4way"].to_numpy() == 0).mean())
        int_rate = float((ck["pass_result"].astype(str) == "IN").mean())
        mean_epa = float(ck["epa"].mean())
        med_epa = float(ck["epa"].median())
        mean_yd = float(ck["yards"].mean())

        # Targeted Route Tag distribution
        rt_vc = ck["target_route"].value_counts()
        top_rts = [{"route": str(rt), "n": int(cnt), "pct": round(float(cnt / max(1, n)), 4)} for rt, cnt in rt_vc.head(4).items()]
        tier_mix = {tk: round(float((ck["target_read_tier"] == tk).mean()), 4) for tk in READ_TIER_ORDER}
        dom_rt = top_rts[0]["route"] if top_rts else "NONE"

        # Disguise exposure mix inside cluster
        disg_mix = {dk: round(float((ck["disguise_key"] == dk).mean()), 4) for dk in DISGUISE_KEYS}
        disg_rate = float(ck["is_disguised"].mean())

        # Means of all 23 physical features
        means = {fk: round(float(ck[fk].mean()), 3) for fk, _, _ in ALL_PHYS_COLS}
        medians = {fk: round(float(ck[fk].median()), 3) for fk, _, _ in ALL_PHYS_COLS}

        # Within-cluster Success (EPA > 0) vs Failure (EPA <= 0)
        succ = ck[ck["epa"] > 0]
        fail = ck[ck["epa"] <= 0]
        within_svf = []
        for fk, flbl, fgrp in ALL_PHYS_COLS:
            va = succ[fk].to_numpy(float)
            vb = fail[fk].to_numpy(float)
            d_val = float(cohens_d(va, vb)) if (len(va) >= 3 and len(vb) >= 3) else 0.0
            pv = safe_mwu_p(va, vb)
            within_svf.append({
                "key": fk, "label": flbl, "group": fgrp,
                "succ_mean": round(float(va.mean()) if len(va) else 0.0, 3),
                "fail_mean": round(float(vb.mean()) if len(vb) else 0.0, 3),
                "diff": round(float((va.mean() - vb.mean()) if (len(va) and len(vb)) else 0.0), 3),
                "cohens_d": round(d_val, 3),
                "p_val": round(pv, 5),
            })
        within_svf.sort(key=lambda x: abs(x["cohens_d"]), reverse=True)

        # Representative plays (closest to cluster centroid among top BD/Success vs Trap/Fail)
        loc_idxs = np.flatnonzero(c4 == k)
        cent = Z[loc_idxs].mean(axis=0)
        dists = np.linalg.norm(Z[loc_idxs] - cent, axis=1)
        order_s = np.argsort(dists)

        def _pick_reps(cond_series: np.ndarray, limit: int = 3) -> List[Dict]:
            picked = []
            for li in order_s:
                if cond_series[loc_idxs[li]]:
                    rr = sub.iloc[loc_idxs[li]]
                    picked.append({
                        "row_idx": int(rr["row_idx"]),
                        "teams": f"W{int(rr['week'])} {rr['off_team']} vs {rr['def_team']}",
                        "pass_result": str(rr["pass_result"]),
                        "yards": round(float(rr["yards"]), 1),
                        "epa": round(float(rr["epa"]), 2),
                        "route_combo": str(rr["route_combo_sorted"]),
                        "target_route": str(rr["target_route"]),
                        "disguise_key": str(rr["disguise_key"]),
                        "disguise_short": DISGUISE_SHORT[str(rr["disguise_key"])],
                        "desc": str(rr["description"])[:120],
                    })
                    if len(picked) >= limit:
                        break
            return picked

        reps_succ = _pick_reps((sub["is_breakdown"].to_numpy() == 1) | (sub["epa"].to_numpy() > 0.8), 3)
        if not reps_succ:
            reps_succ = _pick_reps(sub["epa"].to_numpy() > 0, 3)
        reps_fail = _pick_reps(sub["outcome_4way"].to_numpy() == 1, 3)  # prefer Trap completions
        if len(reps_fail) < 2:
            reps_fail = _pick_reps(sub["epa"].to_numpy() <= 0, 3)

        name_ja, name_en = make_cluster_label_ja(dom_rt, bd_rate, trap_rate, mean_epa, k)
        clusters_out.append({
            "cid": k,
            "code": f"C{k+1}",
            "color": CLUSTER_COLORS[k],
            "name_ja": name_ja,
            "name_en": name_en,
            "stats": {
                "n": n,
                "share": round(float(n / max(1, len(sub))), 4),
                "bd_rate": round(bd_rate, 4),
                "comp_rate": round(comp_rate, 4),
                "trap_comp_rate": round(trap_rate, 4),
                "trap_share_of_comp": round(trap_of_comp, 4),
                "prod_comp_rate": round(eff_rate + bd_rate, 4),
                "eff_gain_rate": round(eff_rate, 4),
                "inc_int_rate": round(inc_int_rate, 4),
                "int_rate": round(int_rate, 4),
                "mean_epa": round(mean_epa, 3),
                "median_epa": round(med_epa, 3),
                "mean_yards": round(mean_yd, 2),
                "n_succ_epa": int(len(succ)),
                "n_fail_epa": int(len(fail)),
                "disguised_rate": round(disg_rate, 4),
                "disguise_mix": disg_mix,
                "top_target_routes": top_rts,
                "read_tier_mix": tier_mix,
                "means": means,
                "medians": medians,
            },
            "within_svf": within_svf,
            "representative_plays": {
                "success": reps_succ,
                "failure": reps_fail,
            },
        })

    return c4, {
        "cohort_id": cid,
        "arch": arch,
        "best_variant": best_vk,
        "n_total": int(len(sub)),
        "kruskal_wallis": kw_results,
        "clusters": clusters_out,
    }


def patch_bundle_npz(path: Path, extra_arrays: Dict[str, np.ndarray]) -> None:
    """Atomically patch new arrays into an existing NPZ bundle without altering existing keys."""
    with np.load(path, allow_pickle=False) as bz:
        data = {k: bz[k] for k in bz.files}
    data.update(extra_arrays)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **data)
    os.replace(tmp_path, path)


def eval_stratified_outcome_cv(
    X_4d: np.ndarray,
    y_out: np.ndarray,
    is_disg: np.ndarray,
    seed: int = 42,
) -> Dict:
    """5-Fold OOF 4D TULCA probabilities evaluated separately on Disguised vs Static plays."""
    N = len(y_out)
    Xf = np.asarray(X_4d, dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_p = np.zeros(N, dtype=np.float64)
    for tr, te in skf.split(np.zeros(N), y_out):
        Xtr, Xte, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(Xtr, y_out[tr], (0.0, 0.0), (1.0, 1.0), core_max=4)
        Ftr = tl.unfold(tm.transform(Xtr.astype(np.float64)), 0).astype(np.float32)
        Fte = tl.unfold(tm.transform(Xte.astype(np.float64)), 0).astype(np.float32)
        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0).fit(Ftr, y_out[tr])
        oof_p[te] = clf.predict_proba(Fte)[:, 1]

    def _safe_auc(mask: np.ndarray) -> float:
        ym = y_out[mask]
        if len(ym) < 10 or ym.sum() < 3 or (len(ym) - ym.sum()) < 3:
            return float("nan")
        return round(float(roc_auc_score(ym, oof_p[mask])), 4)

    m_disg = is_disg == 1
    m_stat = is_disg == 0
    return {
        "all_roc": _safe_auc(np.ones(N, dtype=bool)),
        "disguised_roc": _safe_auc(m_disg),
        "static_roc": _safe_auc(m_stat),
        "n_disguised": int(m_disg.sum()),
        "n_static": int(m_stat.sum()),
    }


def draw_disguise_route_field(
    ax: plt.Axes,
    ri: int,
    row: pd.Series,
    xy_arr: np.ndarray,
    oy0: float,
    title: str,
    subtitle: str,
) -> None:
    ax.set_facecolor("#08291a")
    xa, ya = xy_arr[ri, 0], xy_arr[ri, 1]
    t_thr = int(row["t_throw_idx"])
    ytg = float(row["yards_to_go"])
    bot_y, top_y = -oy0, 53.3 - oy0
    min_x = min(-9.0, float(xa.min()) - 2.0)
    max_x = max(ytg + 6.0, float(xa.max()) + 4.0)
    min_y = max(bot_y - 1.5, float(ya.min()) - 3.5)
    max_y = min(top_y + 1.5, float(ya.max()) + 3.5)

    for yd in range(int(np.ceil(min_x / 5.0) * 5), int(max_x) + 1, 5):
        ax.axvline(yd, color="white", alpha=0.14, lw=0.7)
    ax.axvline(0.0, color="#38bdf8", ls="--", lw=1.2)
    ax.axvline(ytg, color="#facc15", ls="--", lw=1.2)
    ax.axhline(bot_y, color="white", alpha=0.45, lw=0.9)
    ax.axhline(top_y, color="white", alpha=0.45, lw=0.9)

    s1_n, s2_n = int(row["s1_node0"]), int(row["s2_node0"])
    tn, dn = int(row["targ_node"]), int(row["nn_def_thr"])

    # Other defenders
    for v in range(7, 14):
        if v in (s1_n, s2_n):
            continue
        is_d = v == dn
        ax.plot(xa[: t_thr + 1, v], ya[: t_thr + 1, v], color="#3b82f6", lw=2.0 if is_d else 0.9, alpha=0.9 if is_d else 0.42)
        ax.plot(xa[t_thr:, v], ya[t_thr:, v], color="#93c5fd", lw=1.4 if is_d else 0.7, alpha=0.85 if is_d else 0.30)
        ax.scatter(xa[-1, v], ya[-1, v], color="#1d4ed8" if is_d else "#60a5fa", edgecolor="white" if is_d else "none", s=50 if is_d else 22, zorder=6)

    # Pre-snap safeties S1, S2 with bold rotation arrows (t=0 -> t_thr)
    s_cols = [(s1_n, "#e879f9", "S1"), (s2_n, "#22d3ee", "S2")]
    for sn, scol, slbl in s_cols:
        ax.scatter(xa[0, sn], ya[0, sn], facecolors="none", edgecolors=scol, s=110, lw=2.0, marker="o", zorder=7)
        ax.plot(xa[: t_thr + 1, sn], ya[: t_thr + 1, sn], color=scol, lw=2.4, alpha=0.95, zorder=7)
        ax.plot(xa[t_thr:, sn], ya[t_thr:, sn], color=scol, lw=1.2, ls=":", alpha=0.65, zorder=6)
        ax.annotate(
            "",
            xy=(xa[t_thr, sn], ya[t_thr, sn]),
            xytext=(xa[max(0, t_thr - 4), sn], ya[max(0, t_thr - 4), sn]),
            arrowprops=dict(arrowstyle="-|>", color=scol, lw=2.2, mutation_scale=13),
            zorder=8,
        )
        dx = xa[t_thr, sn] - xa[0, sn]
        ax.text(
            xa[0, sn] + 0.6, ya[0, sn] + (1.3 if slbl == "S1" else -1.6),
            f"{slbl} ({dx:+.1f}yd)",
            color=scol, fontsize=6.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#0f172a", alpha=0.78, edgecolor="none"),
            zorder=9,
        )

    # 5 Offensive receivers with official NFL route tags
    for idx_o, v in enumerate(range(2, 7)):
        is_t = v == tn
        rt = str(row[f"off{idx_o+1}_route"])
        ax.plot(xa[: t_thr + 1, v], ya[: t_thr + 1, v], color="#ef4444" if is_t else "#fca5a5", lw=2.6 if is_t else 1.3, alpha=0.98 if is_t else 0.62)
        ax.plot(xa[t_thr:, v], ya[t_thr:, v], color="#fecaca", lw=1.9 if is_t else 0.9, alpha=0.92 if is_t else 0.50)
        ax.scatter(xa[-1, v], ya[-1, v], color="#dc2626" if is_t else "#f87171", marker="^" if is_t else "o", edgecolor="white", lw=0.6, s=78 if is_t else 32, zorder=8)
        ax.text(
            xa[-1, v] + 0.6, ya[-1, v],
            f"★{rt}" if is_t else rt,
            color="#fef08a" if is_t else "#e2e8f0",
            fontsize=6.5 if is_t else 5.3, fontweight="bold", va="center",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#0f172a", alpha=0.74, edgecolor="none"),
            zorder=10,
        )

    # QB & Ball flight
    ax.plot([xa[t_thr, 1], xa[-1, 0]], [ya[t_thr, 1], ya[-1, 0]], color="#f59e0b", ls=":", lw=1.9, zorder=7)
    ax.scatter(xa[t_thr, 1], ya[t_thr, 1], color="#fef08a", edgecolor="black", s=54, zorder=8)
    ax.scatter(xa[-1, 0], ya[-1, 0], color="#f59e0b", marker="*", edgecolor="black", s=115, zorder=11)

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.4, fontweight="bold", pad=5)
    ax.tick_params(labelsize=6.5)


def generate_figures(
    rep: Dict,
    df_all: pd.DataFrame,
    xy_arr: np.ndarray,
    oy0: np.ndarray,
    fig1_pts: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> List[Dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    rc_ids = [k for k, _, _ in RC_DEFS]

    # =================== FIG 1: 6 Route Concepts C1-C4 Atlas + Outcomes + Target Read Shift ===================
    fig = plt.figure(figsize=(22.0, 14.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.25, 0.95], hspace=0.34, wspace=0.22)
    fig.suptitle(
        "Within-Route-Concept C1-C4 Sub-Cluster Atlas (Original SA-TDGFormer Direct D=512 + 4D TULCA + Euclidean UMAP)\n"
        "Even With the 5-Receiver Route Concept Fixed, C1-C4 Separates Checkdown/Trap Outcomes vs Primary/Deep Breakdowns",
        fontsize=13.5, fontweight="bold", y=0.978,
    )
    # Top 2x3 UMAPs (use nested gridspec or 2x3 sub-layout)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, :], hspace=0.30, wspace=0.14)
    for i, rc_id in enumerate(rc_ids):
        ax = fig.add_subplot(gs_top[i // 3, i % 3])
        pts, c4 = fig1_pts[rc_id]
        cprofs = rep["within_route_clusters"]["orig"][rc_id]["clusters"]
        for k in range(4):
            m = c4 == k
            pk = pts[m]
            if len(pk) >= 10:
                try:
                    xx, yy = np.mgrid[pts[:, 0].min() - 0.4:pts[:, 0].max() + 0.4:40j, pts[:, 1].min() - 0.4:pts[:, 1].max() + 0.4:40j]
                    zz = np.reshape(gaussian_kde(pk.T, bw_method=0.65)(np.vstack([xx.ravel(), yy.ravel()])).T, xx.shape)
                    ax.contour(xx, yy, zz, levels=[zz.max() * 0.45], colors=[CLUSTER_COLORS[k]], linewidths=1.0, alpha=0.55, zorder=2)
                except Exception:
                    pass
            ax.scatter(pk[:, 0], pk[:, 1], c=CLUSTER_COLORS[k], s=18, alpha=0.72, lw=0, zorder=3)
            cx, cy = pk.mean(0)
            st = cprofs[k]["stats"]
            top_rt = st["top_target_routes"][0]["route"] if st["top_target_routes"] else "-"
            ax.text(
                cx, cy,
                f"C{k+1}: {st['bd_rate']*100:.0f}%BD\nEPA {st['mean_epa']:+.2f} | {top_rt}",
                fontsize=6.5, fontweight="bold", ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=CLUSTER_COLORS[k], alpha=0.90, edgecolor="white", lw=0.6),
                zorder=5,
            )
        ax.set_title(f"{RC_SHORT[rc_id]} (N={len(c4)})", fontsize=9.8, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-Left (span 1.5 -> use gs[1,0] & gs[1,1..2])
    ax_epa = fig.add_subplot(gs[1, 0])
    x = np.arange(4)
    for i, rc_id in enumerate(rc_ids):
        cp = rep["within_route_clusters"]["orig"][rc_id]["clusters"]
        epas = [c["stats"]["mean_epa"] for c in cp]
        ax_epa.plot(x, epas, marker="o", lw=2.0, markersize=6, label=RC_SHORT[rc_id])
    ax_epa.axhline(0.0, color="#0f172a", ls="--", lw=1.0)
    ax_epa.set_xticks(x)
    ax_epa.set_xticklabels(["C1\n(Trap/Low)", "C2\n(Compressed)", "C3\n(Interm.)", "C4\n(BD Hotspot)"], fontsize=8.8, fontweight="bold")
    ax_epa.set_ylabel("Mean EPA", fontsize=9.8, fontweight="bold")
    ax_epa.set_title("Mean EPA Trajectory C1 -> C4 Across All 6 Concepts", fontsize=10.2, fontweight="bold")
    ax_epa.grid(alpha=0.3)
    ax_epa.legend(fontsize=7.3, loc="upper left", frameon=True)

    # Bottom-Middle: BD% vs Trap Completion% across C1->C4 averaged
    ax_bt = fig.add_subplot(gs[1, 1])
    bd_mat = np.array([[c["stats"]["bd_rate"] * 100 for c in rep["within_route_clusters"]["orig"][rc]["clusters"]] for rc in rc_ids])
    tr_mat = np.array([[c["stats"]["trap_comp_rate"] * 100 for c in rep["within_route_clusters"]["orig"][rc]["clusters"]] for rc in rc_ids])
    w_bar = 0.34
    ax_bt.bar(x - w_bar / 2, bd_mat.mean(0), w_bar, yerr=bd_mat.std(0), capsize=3, color="#dc2626", alpha=0.88, label="Breakdown Rate (%)")
    ax_bt.bar(x + w_bar / 2, tr_mat.mean(0), w_bar, yerr=tr_mat.std(0), capsize=3, color="#f59e0b", alpha=0.88, label="Trap Completion Rate (%)")
    for k in range(4):
        ax_bt.text(k - w_bar / 2, bd_mat.mean(0)[k] + bd_mat.std(0)[k] + 1.0, f"{bd_mat.mean(0)[k]:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#991b1b")
        ax_bt.text(k + w_bar / 2, tr_mat.mean(0)[k] + tr_mat.std(0)[k] + 1.0, f"{tr_mat.mean(0)[k]:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#92400e")
    ax_bt.set_xticks(x)
    ax_bt.set_xticklabels(["C1", "C2", "C3", "C4"], fontsize=9.2, fontweight="bold")
    ax_bt.set_ylabel("Mean % Across RC1-RC6 (± SD)", fontsize=9.6, fontweight="bold")
    ax_bt.set_ylim(0, max(bd_mat.max(), tr_mat.max()) + 10)
    ax_bt.set_title("Breakdown vs Trap-Completion Split (C1 -> C4)", fontsize=10.2, fontweight="bold")
    ax_bt.legend(fontsize=8.2, loc="upper center")
    ax_bt.grid(axis="y", alpha=0.3)

    # Bottom-Right: Targeted Route Read Tier Shift Across C1 -> C4 (stacked averaged + concept mini-note)
    ax_rt = fig.add_subplot(gs[1, 2])
    tier_means = np.zeros((4, 4))
    for k in range(4):
        for ti, tk in enumerate(READ_TIER_ORDER):
            tier_means[k, ti] = np.mean([rep["within_route_clusters"]["orig"][rc]["clusters"][k]["stats"]["read_tier_mix"][tk] * 100 for rc in rc_ids])
    bottom = np.zeros(4)
    for ti, tk in enumerate(READ_TIER_ORDER):
        vals = tier_means[:, ti]
        ax_rt.bar(x, vals, width=0.58, bottom=bottom, color=READ_TIER_COLORS[ti], label=READ_TIER_SHORT[tk])
        for k in range(4):
            if vals[k] >= 11:
                ax_rt.text(k, bottom[k] + vals[k] / 2, f"{vals[k]:.0f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        bottom += vals
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels(["C1", "C2", "C3", "C4"], fontsize=9.2, fontweight="bold")
    ax_rt.set_ylabel("Share of Targeted Reads (%)", fontsize=9.6, fontweight="bold")
    ax_rt.set_ylim(0, 108)
    ax_rt.set_title("Target Read Tier Shift Inside Fixed Concepts", fontsize=10.2, fontweight="bold")
    ax_rt.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)

    fig.subplots_adjust(left=0.05, right=0.985, top=0.905, bottom=0.115)
    p1 = OUT_DIR / "rdisg_fig1_6concepts_c1_to_c4_atlas_and_target_selection.png"
    fig.savefig(p1, dpi=195)
    plt.close(fig)

    # =================== FIG 2: Physical Fingerprints Heatmap + Within-Cluster Cohen's d ===================
    fig = plt.figure(figsize=(22.5, 14.2))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.05], wspace=0.34)
    fig.suptitle(
        "Physical Fingerprints Across 24 (Route Concept × C1-C4) Sub-Clusters & Within-Cluster Success vs Failure Drivers\n"
        "(Original SA-TDGFormer Direct D=512 | Left: Z-Scored Feature Means | Right: Within-Cluster EPA>0 vs EPA<=0 Cohen's d)",
        fontsize=13.2, fontweight="bold", y=0.975,
    )

    fp_cols = [
        ("air_yards", "AirYd"),
        ("time_to_throw_s", "TTT"),
        ("vlev_throw_yd", "VLev"),
        ("sep_throw_yd", "SepThr"),
        ("sep_arrival_yd", "SepArr"),
        ("db_closing_yd", "DBClose"),
        ("lane_clear_throw_yd", "LaneClr"),
        ("safety_depth_throw_yd", "SafDep"),
        ("safety_rot_disp_yd", "SafRot"),
    ]
    rows_hm, row_lbls = [], []
    for rc_id in rc_ids:
        for k in range(4):
            ms = rep["within_route_clusters"]["orig"][rc_id]["clusters"][k]["stats"]["means"]
            rows_hm.append([ms[fk] for fk, _ in fp_cols])
            row_lbls.append(f"{RC_SHORT[rc_id].split('/')[0].strip()[:11]} C{k+1}")
    hm_arr = np.array(rows_hm, dtype=float)
    hm_z = (hm_arr - hm_arr.mean(0, keepdims=True)) / (hm_arr.std(0, keepdims=True) + 1e-9)
    ax_hm = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        hm_z, annot=np.round(hm_arr, 1), fmt="", cmap="RdBu_r", center=0.0, vmin=-2.0, vmax=2.0,
        xticklabels=[l for _, l in fp_cols], yticklabels=row_lbls,
        linewidths=0.4, linecolor="white", ax=ax_hm,
        annot_kws={"fontsize": 6.7}, cbar_kws={"label": "Z-score across 24 sub-clusters"},
    )
    for b in range(1, 6):
        ax_hm.axhline(b * 4, color="#0f172a", lw=1.6)
    ax_hm.set_title("(A) 24 Sub-Cluster Physical & Coverage-Rotation Fingerprints", fontsize=10.8, fontweight="bold")
    ax_hm.tick_params(axis="y", labelsize=7.5)
    ax_hm.tick_params(axis="x", labelsize=8.3, rotation=22)

    # Panel B: 2x2 Within-Cluster Cohen's d inside focal clusters of 4 major concepts
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1], hspace=0.44, wspace=0.68)
    focal = [
        ("RC3_Mesh_Cross", 3, "Mesh/Cross C4 (BD Hotspot)"),
        ("RC2_FourVerts_PostGo", 2, "Four Verts C3 (Interm/Deep)"),
        ("RC4_Flood_Sail_Out", 0, "Flood/Sail C1 (Trap/Short)"),
        ("RC6_Slant_Flat_Quick", 3, "Slant/Quick C4 (BD Hotspot)"),
    ]
    for fi, (rc_id, ck, ftitle) in enumerate(focal):
        ax = fig.add_subplot(gs_b[fi // 2, fi % 2])
        cl_obj = rep["within_route_clusters"]["orig"][rc_id]["clusters"][ck]
        top_svf = sorted(cl_obj["within_svf"], key=lambda it: abs(it["cohens_d"]), reverse=True)[:9][::-1]
        ys = np.arange(len(top_svf))
        ds = [it["cohens_d"] for it in top_svf]
        cols = ["#10b981" if v >= 0 else "#ef4444" for v in ds]
        ax.barh(ys, ds, color=cols, alpha=0.88)
        ax.axvline(0.0, color="#0f172a", lw=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels([it["label"].replace(" (yd)", "").replace(" (s)", "").replace(" (yd/s)", "").replace(" (%)", "") for it in top_svf], fontsize=7.0)
        for yi, it in enumerate(top_svf):
            st = "**" if it["p_val"] < 0.01 else ("*" if it["p_val"] < 0.05 else "")
            xv = it["cohens_d"]
            ax.text(xv + (0.04 if xv >= 0 else -0.04), yi, f"{xv:+.2f}{st}", va="center", ha="left" if xv >= 0 else "right", fontsize=6.6, fontweight="bold")
        lim = max(0.95, max(abs(v) for v in ds) * 1.32)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{ftitle}\n(n={cl_obj['stats']['n']}, S={cl_obj['stats']['n_succ_epa']}/F={cl_obj['stats']['n_fail_epa']})", fontsize=8.8, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    fig.subplots_adjust(left=0.075, right=0.97, top=0.90, bottom=0.07)
    p2 = OUT_DIR / "rdisg_fig2_physical_and_within_cluster_drivers_by_concept.png"
    fig.savefig(p2, dpi=195)
    plt.close(fig)

    # =================== FIG 3: Route Concept x Coverage Disguise Matrix + Impact + 5-Fold CV ===================
    fig = plt.figure(figsize=(22.5, 13.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.05], hspace=0.36, wspace=0.28)
    fig.suptitle(
        "Specific Route Concepts × Defensive Coverage Disguise (Pre-Snap t=0 Shell -> Post-Snap Throw Shell)\n"
        "Total Disguised Plays: 764 / 2,492 (30.7%) | 2H->1H Robber/Buzz: n=440 | 1H->2H Invert/Tampa-2: n=324",
        fontsize=13.5, fontweight="bold", y=0.976,
    )

    # (A) 6x4 Interaction Matrix (color = Mean EPA, text = EPA / BD% / Trap% / n)
    ax_m = fig.add_subplot(gs[0, 0])
    dmat = rep["disguise_matrix_6x4"]
    epa_m = np.zeros((len(rc_ids), 4))
    ann_m = np.empty_like(epa_m, dtype=object)
    for r, rc_id in enumerate(rc_ids):
        for c, dk in enumerate(DISGUISE_KEYS):
            cell = dmat[rc_id][dk]
            epa_m[r, c] = cell["mean_epa"]
            ann_m[r, c] = f"EPA {cell['mean_epa']:+.2f}\nBD {cell['bd_rate']*100:.1f}%\nTrap {cell['trap_comp_rate']*100:.0f}% (n={cell['n']})"
    sns.heatmap(
        epa_m, annot=ann_m, fmt="", cmap="RdYlGn", center=0.0, vmin=-0.35, vmax=0.35,
        xticklabels=[DISGUISE_SHORT[k] for k in DISGUISE_KEYS],
        yticklabels=[RC_SHORT[r] for r in rc_ids],
        linewidths=0.7, linecolor="white", ax=ax_m,
        annot_kws={"fontsize": 7.5, "fontweight": "bold"}, cbar_kws={"label": "Mean EPA"},
    )
    ax_m.set_title("(A) 6 Official Route Concepts × 4 Coverage Disguise Modes", fontsize=10.8, fontweight="bold")

    # (B) Disguise Delta EPA Impact (2H->1H vs Static 2H, 1H->2H vs Static 1H)
    ax_d = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(rc_ids))
    d_21 = [rep["disguise_impact_by_concept"][rc]["robber_2h_to_1h_vs_static_2h"]["delta_epa"] for rc in rc_ids]
    p_21 = [rep["disguise_impact_by_concept"][rc]["robber_2h_to_1h_vs_static_2h"]["p_epa"] for rc in rc_ids]
    d_12 = [rep["disguise_impact_by_concept"][rc]["invert_1h_to_2h_vs_static_1h"]["delta_epa"] for rc in rc_ids]
    p_12 = [rep["disguise_impact_by_concept"][rc]["invert_1h_to_2h_vs_static_1h"]["p_epa"] for rc in rc_ids]
    h_b = 0.36
    ax_d.barh(y_pos - h_b / 2, d_21, h_b, color="#dc2626", alpha=0.88, label="2H->1H Robber vs Static 2H")
    ax_d.barh(y_pos + h_b / 2, d_12, h_b, color="#7c3aed", alpha=0.88, label="1H->2H Invert vs Static 1H")
    ax_d.axvline(0.0, color="#0f172a", lw=1.0)
    for i in range(len(rc_ids)):
        st1 = "*" if p_21[i] < 0.05 else ""
        st2 = "*" if p_12[i] < 0.05 else ""
        ax_d.text(d_21[i] + (0.015 if d_21[i] >= 0 else -0.015), i - h_b / 2, f"{d_21[i]:+.2f}{st1}", va="center", ha="left" if d_21[i] >= 0 else "right", fontsize=7.6, fontweight="bold", color="#991b1b")
        ax_d.text(d_12[i] + (0.015 if d_12[i] >= 0 else -0.015), i + h_b / 2, f"{d_12[i]:+.2f}{st2}", va="center", ha="left" if d_12[i] >= 0 else "right", fontsize=7.6, fontweight="bold", color="#5b21b6")
    lim_d = max(0.50, max(max(abs(v) for v in d_21), max(abs(v) for v in d_12)) * 1.32)
    ax_d.set_xlim(-lim_d, lim_d)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([RC_SHORT[r] for r in rc_ids], fontsize=8.8, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Δ Mean EPA (Disguised − Honest Static Shell)", fontsize=9.6, fontweight="bold")
    ax_d.set_title("(B) Disguise Vulnerability vs Punishment by Route Concept", fontsize=10.8, fontweight="bold")
    ax_d.legend(fontsize=8.0, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=True, framealpha=0.92)
    ax_d.grid(axis="x", alpha=0.3)

    # (C) 5-Fold CV ROC-AUC: Task D1 Disguise Detection inside RC1..RC6
    ax_c1 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(rc_ids))
    bw = 0.20
    d1 = rep["disguise_detection_cv"]["task_d1_is_disguised"]
    r_raw = [d1[rc]["raw"]["roc_auc"] for rc in rc_ids]
    r_rul = [d1[rc]["rule"]["roc_auc"] for rc in rc_ids]
    r_sem = [max(d1[rc]["sem_global"]["roc_auc"], d1[rc]["sem_route_warm"]["roc_auc"]) for rc in rc_ids]
    r_ori = [max(d1[rc]["orig_global"]["roc_auc"], d1[rc]["orig_route_warm"]["roc_auc"]) for rc in rc_ids]
    ax_c1.bar(x - 1.5 * bw, r_raw, bw, color="#94a3b8", label=f"Raw (μ={np.mean(r_raw):.3f})")
    ax_c1.bar(x - 0.5 * bw, r_rul, bw, color="#475569", label=f"Rule 8ch (μ={np.mean(r_rul):.3f})")
    ax_c1.bar(x + 0.5 * bw, r_sem, bw, color="#0284c7", label=f"Sem 32d (μ={np.mean(r_sem):.3f})")
    ax_c1.bar(x + 1.5 * bw, r_ori, bw, color="#10b981", label=f"Orig D512 (μ={np.mean(r_ori):.3f})")
    ax_c1.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax_c1.set_xticks(x)
    ax_c1.set_xticklabels([RC_SHORT[r].split("/")[0].strip() for r in rc_ids], rotation=16, ha="right", fontsize=8.4, fontweight="bold")
    ax_c1.set_ylim(0.45, max(0.88, max(r_ori + r_sem) + 0.08))
    ax_c1.set_ylabel("5-Fold CV ROC-AUC", fontsize=9.6, fontweight="bold")
    ax_c1.set_title("(C) Task D1: Detecting Coverage Disguise Inside RC1-RC6", fontsize=10.6, fontweight="bold")
    ax_c1.legend(fontsize=7.8, ncol=2, loc="upper right")
    ax_c1.grid(axis="y", alpha=0.3)

    # (D) Task D3: Breakdown ROC-AUC Under Disguised vs Static Plays (Macro across RC1..RC6)
    ax_c2 = fig.add_subplot(gs[1, 1])
    d3 = rep["disguise_detection_cv"]["task_d3_breakdown_stratified"]
    m_keys = [("raw", "Raw"), ("rule", "Rule 8ch"), ("sem_route_warm", "Sem Warm"), ("orig_route_warm", "Orig Warm")]
    xm = np.arange(len(m_keys))
    disg_vals = [float(np.nanmean([d3[rc][mk]["disguised_roc"] for rc in rc_ids])) for mk, _ in m_keys]
    stat_vals = [float(np.nanmean([d3[rc][mk]["static_roc"] for rc in rc_ids])) for mk, _ in m_keys]
    disg_sj = [float(np.mean([d1[rc][mk]["shift_jitter_roc"] for rc in rc_ids])) for mk, _ in m_keys]
    bw2 = 0.25
    ax_c2.bar(xm - bw2, stat_vals, bw2, color="#0284c7", alpha=0.88, label="BD ROC (Static Shell Plays)")
    ax_c2.bar(xm, disg_vals, bw2, color="#dc2626", alpha=0.88, label="BD ROC (Disguised Plays Only)")
    ax_c2.bar(xm + bw2, disg_sj, bw2, color="#7c3aed", alpha=0.88, label="Disguise Det. ROC (+3yd+Jitter)")
    for i in range(len(m_keys)):
        ax_c2.text(i - bw2, stat_vals[i] + 0.01, f"{stat_vals[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#0369a1")
        ax_c2.text(i, disg_vals[i] + 0.01, f"{disg_vals[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#991b1b")
        ax_c2.text(i + bw2, disg_sj[i] + 0.01, f"{disg_sj[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#5b21b6")
    ax_c2.axhline(0.50, ls="--", color="#64748b", lw=0.9)
    ax_c2.set_xticks(xm)
    ax_c2.set_xticklabels([lbl for _, lbl in m_keys], fontsize=9.0, fontweight="bold")
    ax_c2.set_ylim(0.42, max(0.86, max(stat_vals + disg_vals + disg_sj) + 0.08))
    ax_c2.set_ylabel("Macro 5-Fold ROC-AUC (RC1-RC6)", fontsize=9.6, fontweight="bold")
    ax_c2.set_title("(D) Outcome Separation Under Disguise & Shift+Jitter Robustness", fontsize=10.6, fontweight="bold")
    ax_c2.legend(fontsize=7.8, loc="upper left")
    ax_c2.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(left=0.075, right=0.98, top=0.90, bottom=0.08)
    p3 = OUT_DIR / "rdisg_fig3_route_x_coverage_disguise_interaction.png"
    fig.savefig(p3, dpi=195)
    plt.close(fig)

    # =================== FIG 4: 2x3 1:1 NFL Field Archetype Diagrams (Route x Disguise) ===================
    fig, axes = plt.subplots(2, 3, figsize=(22.5, 11.4))
    fig.suptitle(
        "1:1 Canonical NFL Field Archetypes: Specific Route Concepts × Defensive Coverage Disguise\n"
        "Hollow Circles = Pre-Snap Safeties (S1, S2 at t=0) | Magenta/Cyan Arrows = Post-Snap Rotation to Throw | ★ = Targeted Route",
        fontsize=13.0, fontweight="bold", y=0.978,
    )

    def _pick_case(rc_id: str, disg_k: str, want_bd: bool) -> int:
        sub = df_all[(df_all["route_family_id"] == rc_id) & (df_all["disguise_key"] == disg_k)]
        if want_bd:
            cand = sub[sub["is_breakdown"] == 1].sort_values("epa", ascending=False)
            if len(cand) == 0:
                cand = sub.sort_values("epa", ascending=False)
        else:
            cand = sub[sub["outcome_4way"] == 1].sort_values("epa", ascending=True)
            if len(cand) == 0:
                cand = sub[sub["epa"] <= 0].sort_values("epa", ascending=True)
        # Prefer clean visible safety rotation
        cand_rot = cand[cand["safety_rot_disp_yd"] >= 4.0]
        if len(cand_rot) > 0:
            return int(cand_rot.iloc[0]["row_idx"])
        return int(cand.iloc[0]["row_idx"])

    cases = [
        ("RC3_Mesh_Cross", "Disguise_2H_to_1H", False, "Mesh/Cross vs 2H->1H Robber [TRAP/STOP]"),
        ("RC3_Mesh_Cross", "Disguise_2H_to_1H", True, "Mesh/Cross vs 2H->1H Robber [BREAKDOWN]"),
        ("RC2_FourVerts_PostGo", "Disguise_1H_to_2H", False, "Four Verts vs 1H->2H Invert [CAPPED/STOP]"),
        ("RC2_FourVerts_PostGo", "Disguise_2H_to_1H", True, "Four Verts vs 2H->1H Robber [SEAM BD]"),
        ("RC6_Slant_Flat_Quick", "Disguise_1H_to_2H", False, "Slant-Flat vs 1H->2H Invert [BAITED/TRAP]"),
        ("RC4_Flood_Sail_Out", "Disguise_2H_to_1H", True, "Flood/Sail vs 2H->1H Robber [PUNISHED BD]"),
    ]
    for i, (rc_id, dk, wbd, lbl) in enumerate(cases):
        ri = _pick_case(rc_id, dk, wbd)
        row = df_all.iloc[ri]
        c4_i = int(row["orig_rc_cluster_c4"]) if pd.notna(row["orig_rc_cluster_c4"]) else -1
        t2 = f"W{int(row['week'])} {row['off_team']} vs {row['def_team']} | {row['pass_result']} {row['yards']:.1f}yd (EPA {row['epa']:+.2f}) | C{c4_i+1} | Tgt={row['target_route']} | Rot={row['safety_rot_disp_yd']:.1f}yd"
        draw_disguise_route_field(axes[i // 3, i % 3], ri, row, xy_arr, float(oy0[ri]), lbl, t2)

    fig.subplots_adjust(left=0.035, right=0.985, top=0.895, bottom=0.045, wspace=0.14, hspace=0.28)
    p4 = OUT_DIR / "rdisg_fig4_disguise_vs_route_field_archetypes.png"
    fig.savefig(p4, dpi=195)
    plt.close(fig)

    return [
        {"key": "rdisg_fig1", "title": "[ルート×偽装] 公式6ルート内 C1〜C4 アトラス & ターゲット経路推移", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "rdisg_fig2", "title": "[ルート×偽装] 24サブクラスタ物理指紋 & クラスタ内成否ドライバ", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "rdisg_fig3", "title": "[ルート×偽装] 6ルート×4カバレッジ偽装 相性・影響度・5-Fold検証", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "rdisg_fig4", "title": "[ルート×偽装] カバレッジ偽装×ルート概念 1:1 NFL フィールド代表例", "file": str(p4.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Route Concept C1-C4 Clusters & Coverage Disguise Study | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    df_phys = pd.read_csv(PHYS_CSV)
    df_rc = pd.read_csv(ROUTE_CSV)
    route_rep = json.loads(ROUTE_REP_PATH.read_text(encoding="utf-8"))

    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)

    print("[1/5] Computing 4-way Coverage Disguise Taxonomy & Targeted Route Tags...")
    df_all = compute_disguise_and_target_routes(z, df_phys, df_rc)
    df_all["orig_rc_cluster_c4"] = -1
    df_all["sem_rc_cluster_c4"] = -1
    vc = df_all["disguise_key"].value_counts().to_dict()
    print("  Disguise counts (N=2492):", vc, f"| Disguised={int(df_all['is_disguised'].sum())} ({df_all['is_disguised'].mean()*100:.1f}%)")

    # ---------------- PART 1: Within-Cohort C1-C4 Cluster Deep Dive ----------------
    print("[2/5] Clustering & profiling C1-C4 inside all 10 cohorts (Orig D512 & Sem 32d)...")
    within_clusters: Dict[str, Dict[str, Dict]] = {"orig": {}, "sem": {}}
    fig1_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    rc_ids = [k for k, _, _ in RC_DEFS]

    for co in route_rep["cohorts"]:
        cid = co["id"]
        bd_res = route_rep["per_cohort"][cid]["targets"]["breakdown"]
        for arch, bdir, col_name in [
            ("orig", BUNDLES_ORIG, "orig_rc_cluster_c4"),
            ("sem", BUNDLES_SEM, "sem_rc_cluster_c4"),
        ]:
            bp = bdir / f"{cid}.npz"
            with np.load(bp, allow_pickle=False) as bz:
                ridx = bz["row_idx"].astype(np.int64)
                best_k = max((f"{arch}_global", f"{arch}_route_warm"), key=lambda k: bd_res[k]["roc_auc"])
                best_vk = "global" if best_k.endswith("global") else "warmstart"
                pts_euc = bz[f"{best_vk}_disc_umap_euc"].astype(np.float32)

            c4, prof = profile_cohort_clusters(cid, arch, best_vk, df_all, ridx, pts_euc)
            within_clusters[arch][cid] = prof

            # Patch NPZ bundle non-destructively!
            patch_bundle_npz(bp, {
                "cluster_c4_euc": c4.astype(np.int32),
                "disguise_4way": df_all["disguise_id"].to_numpy(dtype=np.int32)[ridx],
                "is_disguised": df_all["is_disguised"].to_numpy(dtype=np.int32)[ridx],
                "target_route": df_all["target_route"].to_numpy(dtype="<U12")[ridx],
            })

            if co["group"] == "concept":
                df_all.loc[ridx, col_name] = c4
                if arch == "orig":
                    fig1_pts[cid] = (pts_euc, c4)
                    sizes = [c["stats"]["n"] for c in prof["clusters"]]
                    epas = [c["stats"]["mean_epa"] for c in prof["clusters"]]
                    bds = [round(c["stats"]["bd_rate"] * 100, 1) for c in prof["clusters"]]
                    rts = [c["stats"]["top_target_routes"][0]["route"] for c in prof["clusters"]]
                    print(f"  {cid:22s} [Orig {best_vk[:4]}] n={sizes} | BD%={bds} | EPA={[round(e,2) for e in epas]} | TopTgt={rts}", flush=True)

    # ---------------- PART 2A: 6x4 Route Concept x Disguise Empirical Matrix & Impact Tests ----------------
    print("[3/5] Building 6 Route Concepts x 4 Coverage Disguise matrix & hypothesis tests...")
    disguise_matrix_6x4: Dict[str, Dict[str, Dict]] = {}
    disguise_impact: Dict[str, Dict] = {}

    for rc_id in rc_ids:
        disguise_matrix_6x4[rc_id] = {}
        sub_rc = df_all[df_all["route_family_id"] == rc_id]
        for dk in DISGUISE_KEYS:
            cell = sub_rc[sub_rc["disguise_key"] == dk]
            n = int(len(cell))
            disguise_matrix_6x4[rc_id][dk] = {
                "n": n,
                "bd_rate": round(float(cell["is_breakdown"].mean()) if n else 0.0, 4),
                "success_epa_rate": round(float((cell["epa"] > 0).mean()) if n else 0.0, 4),
                "comp_rate": round(float(cell["is_complete"].mean()) if n else 0.0, 4),
                "trap_comp_rate": round(float((cell["outcome_4way"] == 1).mean()) if n else 0.0, 4),
                "int_rate": round(float((cell["pass_result"].astype(str) == "IN").mean()) if n else 0.0, 4),
                "mean_epa": round(float(cell["epa"].mean()) if n else 0.0, 3),
                "mean_yards": round(float(cell["yards"].mean()) if n else 0.0, 2),
                "mean_ttt": round(float(cell["time_to_throw_s"].mean()) if n else 0.0, 2),
                "mean_air_yards": round(float(cell["air_yards"].mean()) if n else 0.0, 2),
                "mean_vlev": round(float(cell["vlev_throw_yd"].mean()) if n else 0.0, 2),
                "mean_sep_throw": round(float(cell["sep_throw_yd"].mean()) if n else 0.0, 2),
                "mean_sep_arr": round(float(cell["sep_arrival_yd"].mean()) if n else 0.0, 2),
                "mean_lane_clear": round(float(cell["lane_clear_throw_yd"].mean()) if n else 0.0, 2),
                "mean_safety_rot_disp": round(float(cell["safety_rot_disp_yd"].mean()) if n else 0.0, 2),
                "orig_cluster_occ": [round(float((cell["orig_rc_cluster_c4"] == k).mean()) if n else 0.0, 4) for k in range(4)],
                "sem_cluster_occ": [round(float((cell["sem_rc_cluster_c4"] == k).mean()) if n else 0.0, 4) for k in range(4)],
                "read_tier_mix": {tk: round(float((cell["target_read_tier"] == tk).mean()) if n else 0.0, 4) for tk in READ_TIER_ORDER},
            }

        def _cmp(dk_disg: str, dk_stat: str) -> Dict:
            a = sub_rc[sub_rc["disguise_key"] == dk_disg]
            b = sub_rc[sub_rc["disguise_key"] == dk_stat]
            return {
                "n_disg": int(len(a)), "n_stat": int(len(b)),
                "delta_epa": round(float(a["epa"].mean() - b["epa"].mean()), 3),
                "delta_bd_pct": round(float((a["is_breakdown"].mean() - b["is_breakdown"].mean()) * 100), 2),
                "delta_trap_pct": round(float(((a["outcome_4way"] == 1).mean() - (b["outcome_4way"] == 1).mean()) * 100), 2),
                "delta_c1_pct": round(float(((a["orig_rc_cluster_c4"] == 0).mean() - (b["orig_rc_cluster_c4"] == 0).mean()) * 100), 2),
                "delta_c4_pct": round(float(((a["orig_rc_cluster_c4"] == 3).mean() - (b["orig_rc_cluster_c4"] == 3).mean()) * 100), 2),
                "p_epa": round(safe_mwu_p(a["epa"].to_numpy(float), b["epa"].to_numpy(float)), 4),
            }

        disguise_impact[rc_id] = {
            "robber_2h_to_1h_vs_static_2h": _cmp("Disguise_2H_to_1H", "Static_2H"),
            "invert_1h_to_2h_vs_static_1h": _cmp("Disguise_1H_to_2H", "Static_1H"),
        }
        r1 = disguise_impact[rc_id]["robber_2h_to_1h_vs_static_2h"]
        r2 = disguise_impact[rc_id]["invert_1h_to_2h_vs_static_1h"]
        print(f"  {rc_id:22s} | 2H->1H ΔEPA={r1['delta_epa']:+.3f} (p={r1['p_epa']:.3f}, ΔBD={r1['delta_bd_pct']:+.1f}%) | 1H->2H ΔEPA={r2['delta_epa']:+.3f} (p={r2['p_epa']:.3f}, ΔBD={r2['delta_bd_pct']:+.1f}%)", flush=True)

    # Pooled summary across all 2,482 route-classified plays
    sub_2482 = df_all[df_all["route_family_id"] != "Other"]
    pooled_disguise = {}
    for dk in DISGUISE_KEYS:
        cell = sub_2482[sub_2482["disguise_key"] == dk]
        pooled_disguise[dk] = {
            "n": int(len(cell)),
            "bd_rate": round(float(cell["is_breakdown"].mean()), 4),
            "comp_rate": round(float(cell["is_complete"].mean()), 4),
            "trap_comp_rate": round(float((cell["outcome_4way"] == 1).mean()), 4),
            "int_rate": round(float((cell["pass_result"].astype(str) == "IN").mean()), 4),
            "mean_epa": round(float(cell["epa"].mean()), 3),
            "mean_safety_rot_disp": round(float(cell["safety_rot_disp_yd"].mean()), 2),
        }

    # ---------------- PART 2B: 5-Fold Leak-Free TULCA CV Inside RC1..RC6 ----------------
    print("[4/5] Running leak-free 5-Fold TULCA CV (Disguise Detection + Disguised Outcome Separation)...")
    x_clean = z["data"].astype(np.float32)
    x_shift = np.load(SHIFT_NPZ)["data"].astype(np.float32)
    x_sj = np.load(SJ_NPZ)["data"].astype(np.float32)

    b_clean = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    b_shift = prepare_graph_tensors(SHIFT_NPZ, "full_14")
    b_sj = prepare_graph_tensors(SJ_NPZ, "full_14")

    X_raw_c = np.transpose(b_clean["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sh = np.transpose(b_shift["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_raw_sj = np.transpose(b_sj["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_c = np.transpose(b_clean["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sh = np.transpose(b_shift["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_sj = np.transpose(b_sj["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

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

    task_d1, task_d2_2h, task_d2_1h, task_d3_bd, task_d3_epa = {}, {}, {}, {}, {}
    fam = df_all["route_family_id"].to_numpy()
    y_disg_all = df_all["is_disguised"].to_numpy(dtype=np.int64)
    y_bd_all = df_all["is_breakdown"].to_numpy(dtype=np.int64)
    y_epa_all = (df_all["epa"].to_numpy(dtype=float) > 0).astype(np.int64)
    disg_id_all = df_all["disguise_id"].to_numpy(dtype=np.int64)

    for ri, rc_id in enumerate(rc_ids):
        t0 = time.time()
        idxs = np.flatnonzero(fam == rc_id)

        m_sw = make_sem_model(b_clean, device)
        m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(CKPT_DIR / f"{rc_id}_sem_warm.pt", map_location="cpu", weights_only=False).items()})
        Xsw_c = extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        Xsw_sh = extract_4d(m_sw, b_shift["x_rel"][idxs], b_shift["e_sem"][idxs], device, use_online_gnet=False)
        Xsw_sj = extract_4d(m_sw, b_sj["x_rel"][idxs], b_sj["e_sem"][idxs], device, use_online_gnet=False)
        del m_sw
        torch.cuda.empty_cache()

        m_ow = make_orig_model(device)
        m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(CKPT_DIR / f"{rc_id}_orig_warm.pt", map_location="cpu", weights_only=False).items()})
        Xow_c, _ = extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        Xow_sh, _ = extract_orig_4d_and_flat(m_ow, x_shift[idxs], device, use_online_gnet=False, as_fp16=True)
        Xow_sj, _ = extract_orig_4d_and_flat(m_ow, x_sj[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_ow
        torch.cuda.empty_cache()

        m_tensors = {
            "raw": (X_raw_c[idxs], X_raw_sh[idxs], X_raw_sj[idxs]),
            "rule": (X_rule_c[idxs], X_rule_sh[idxs], X_rule_sj[idxs]),
            "sem_global": (Xs_g_c[idxs], Xs_g_sh[idxs], Xs_g_sj[idxs]),
            "sem_route_warm": (Xsw_c, Xsw_sh, Xsw_sj),
            "orig_global": (Xo_g_c[idxs], Xo_g_sh[idxs], Xo_g_sj[idxs]),
            "orig_route_warm": (Xow_c, Xow_sh, Xow_sj),
        }

        yd = y_disg_all[idxs]
        yb = y_bd_all[idxs]
        ye = y_epa_all[idxs]
        did = disg_id_all[idxs]

        # Task D1: Disguised vs Static
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            task_d1[rc_id] = dict(ex.map(lambda mk: (mk, eval_cv5_tulca(*m_tensors[mk], yd, seed=42)), MODEL_ORDER))

        # Task D2a: 2H->1H Robber vs Static 2H (given pre-snap 2H)
        m2h = np.flatnonzero((did == 1) | (did == 2))
        y2h = (did[m2h] == 2).astype(np.int64)
        if y2h.sum() >= 15 and (len(y2h) - y2h.sum()) >= 15:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                task_d2_2h[rc_id] = dict(ex.map(lambda mk: (mk, eval_cv5_tulca(m_tensors[mk][0][m2h], m_tensors[mk][1][m2h], m_tensors[mk][2][m2h], y2h, seed=42)), MODEL_ORDER))

        # Task D2b: 1H->2H Invert vs Static 1H (given pre-snap 1H)
        m1h = np.flatnonzero((did == 0) | (did == 3))
        y1h = (did[m1h] == 3).astype(np.int64)
        if y1h.sum() >= 15 and (len(y1h) - y1h.sum()) >= 15:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                task_d2_1h[rc_id] = dict(ex.map(lambda mk: (mk, eval_cv5_tulca(m_tensors[mk][0][m1h], m_tensors[mk][1][m1h], m_tensors[mk][2][m1h], y1h, seed=42)), MODEL_ORDER))

        # Task D3: Outcome Separation Stratified on Disguised vs Static Plays
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            task_d3_bd[rc_id] = dict(ex.map(lambda mk: (mk, eval_stratified_outcome_cv(m_tensors[mk][0], yb, yd, seed=42)), MODEL_ORDER))
            task_d3_epa[rc_id] = dict(ex.map(lambda mk: (mk, eval_stratified_outcome_cv(m_tensors[mk][0], ye, yd, seed=42)), MODEL_ORDER))

        d1r = task_d1[rc_id]
        print(f"  [{ri+1}/6] {rc_id:22s} | D1 Disg ROC: Raw={d1r['raw']['roc_auc']:.3f} Rule={d1r['rule']['roc_auc']:.3f} Sem={max(d1r['sem_global']['roc_auc'], d1r['sem_route_warm']['roc_auc']):.3f} Orig={max(d1r['orig_global']['roc_auc'], d1r['orig_route_warm']['roc_auc']):.3f} ({time.time()-t0:.1f}s)", flush=True)

    # Pooled Task D2 on all 2,482 route-classified plays (Pre-Snap 2H n=965, Pre-Snap 1H n=1,517)
    m2h_p = np.flatnonzero((fam != "Other") & ((disg_id_all == 1) | (disg_id_all == 2)))
    y2h_p = (disg_id_all[m2h_p] == 2).astype(np.int64)
    m1h_p = np.flatnonzero((fam != "Other") & ((disg_id_all == 0) | (disg_id_all == 3)))
    y1h_p = (disg_id_all[m1h_p] == 3).astype(np.int64)
    pooled_t = {
        "raw": (X_raw_c, X_raw_sh, X_raw_sj),
        "rule": (X_rule_c, X_rule_sh, X_rule_sj),
        "sem_global": (Xs_g_c, Xs_g_sh, Xs_g_sj),
        "orig_global": (Xo_g_c, Xo_g_sh, Xo_g_sj),
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        pooled_d2_2h = dict(ex.map(lambda mk: (mk, eval_cv5_tulca(pooled_t[mk][0][m2h_p], pooled_t[mk][1][m2h_p], pooled_t[mk][2][m2h_p], y2h_p, seed=42)), list(pooled_t.keys())))
        pooled_d2_1h = dict(ex.map(lambda mk: (mk, eval_cv5_tulca(pooled_t[mk][0][m1h_p], pooled_t[mk][1][m1h_p], pooled_t[mk][2][m1h_p], y1h_p, seed=42)), list(pooled_t.keys())))

    # Save enriched CSV (2,482 route-classified plays, keep all 2,492 rows aligned by row_idx for easy indexing!)
    csv_path = OUT_DIR / "noblitz2482_route_cluster_disguise.csv"
    df_all.to_csv(csv_path, index=False)

    rep: Dict = {
        "meta": {
            "n_all": int(len(df_all)),
            "n_route_classified": int((df_all["route_family_id"] != "Other").sum()),
            "disguise_counts": {k: int(v) for k, v in vc.items()},
            "disguise_rate": round(float(df_all["is_disguised"].mean()), 4),
            "thresholds": {
                "pre_2h_s2_x0_min": 9.5,
                "pre_2h_split_max": 3.5,
                "post_2h_maintained_min": 11.5,
                "post_2h_split_max": 4.0,
                "post_2h_inverted_d2_min": 12.5,
            },
        },
        "disguise_labels": {
            "keys": DISGUISE_KEYS,
            "short": DISGUISE_SHORT,
            "ja": DISGUISE_JA,
            "colors": DISGUISE_COLORS,
        },
        "pooled_disguise_stats": pooled_disguise,
        "within_route_clusters": within_clusters,
        "disguise_matrix_6x4": disguise_matrix_6x4,
        "disguise_impact_by_concept": disguise_impact,
        "disguise_detection_cv": {
            "task_d1_is_disguised": task_d1,
            "task_d2_2h_to_1h_vs_static2h": task_d2_2h,
            "task_d2_1h_to_2h_vs_static1h": task_d2_1h,
            "pooled_d2_2h_to_1h": pooled_d2_2h,
            "pooled_d2_1h_to_2h": pooled_d2_1h,
            "task_d3_breakdown_stratified": task_d3_bd,
            "task_d3_epa_pos_stratified": task_d3_epa,
        },
        "figures": [],
    }

    print("[5/5] Generating 4 publication-grade figures & saving report...")
    figs = generate_figures(rep, df_all, xy_arr, oy0, fig1_pts)
    rep["figures"] = figs

    rep_path = OUT_DIR / "route_clusters_and_disguise_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # Register figures in multi_metrics_11tactics.json
    mm_full = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm_full["figures"] if not fg["key"].startswith("rdisg_fig")]
    mm_full["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm_full, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== COMPLETE in {time.time() - t_all:.1f}s -> {rep_path} ===")


def regenerate_figs_only() -> None:
    rep_path = OUT_DIR / "route_clusters_and_disguise_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    z = np.load(LABELED_NPZ, allow_pickle=False)
    df_all = pd.read_csv(OUT_DIR / "noblitz2482_route_cluster_disguise.csv")
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)
    fig1_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rc_id, _, _ in RC_DEFS:
        best_vk = rep["within_route_clusters"]["orig"][rc_id]["best_variant"]
        with np.load(BUNDLES_ORIG / f"{rc_id}.npz", allow_pickle=False) as bz:
            fig1_pts[rc_id] = (bz[f"{best_vk}_disc_umap_euc"].astype(np.float32), bz["cluster_c4_euc"].astype(np.int64))
    generate_figures(rep, df_all, xy_arr, oy0, fig1_pts)
    print("Regenerated rdisg_fig1..4.png cleanly!")


if __name__ == "__main__":
    import sys
    if "--figs-only" in sys.argv:
        regenerate_figs_only()
    else:
        main()
