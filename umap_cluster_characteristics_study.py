"""
Deep UMAP Cluster Characteristics & Success/Failure Drivers Study
(`umap_cluster_characteristics_study.py`).

Investigates across all 11 No-Blitz tactics (N=2,492) and BOTH architectures
(`Original SA-TDGFormer Direct D=512` & `Proposed Semantic SA-TDGFormer 32d`):
  1. Real-unit (yd, yd/s, s) pre-throw & arrival physical profiling of every play
     (targeted receiver, nearest coverage defender at throw/arrival, vertical leverage,
      throwing lane clearance, separation closing, safety depth/width, timing, sticks).
  2. Canonical 4-cluster regime decomposition (`C1..C4`) on Post-TULCA Euclidean UMAP
     plus Cosine 2-island polarity bridge (`C1+C2` vs `C3+C4`).
  3. Between-cluster outcome & physical comparisons (Kruskal-Wallis H, p) and the
     4-way play outcome taxonomy (`Incomplete/INT`, `Trap Completion`, `Efficient Gain`, `Breakdown`).
  4. Within-cluster `Success (EPA>0)` vs `Failure (EPA<=0)` physical driver analysis
     (Cohen's d, Mann-Whitney U p-value) pooled across the 4 non-overlapping Defense Shells
     (N=2,492) and per-tactic across all 11 tactics.
  5. Representative play selection (top-2 Success/BD & top-2 Failure/Trap per cluster)
     for 1-click NFL field diagramming & Port-8520 web app playback.

Outputs in `outputs/per_tactic_studio/cluster_study/`:
  - `umap_cluster_characteristics_report.json`
  - `noblitz2492_physical_and_cluster_profiles.csv`
  - `cluster_fig1_4regime_umap_and_outcomes.png`
  - `cluster_fig2_physical_feature_fingerprints.png`
  - `cluster_fig3_within_cluster_success_vs_failure.png`
  - `cluster_fig4_archetype_field_diagrams.png`
Also patches `cluster_c4_euc` into all 22 `tulca_bundle.npz` files and appends
`cluster_fig1..4` to `multi_metrics_11tactics.json`.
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
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kruskal, mannwhitneyu
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score

from train_per_tactic_tulca_studio import define_tactics


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
PRETHROW_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz"
STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
ORIG_MODELS_DIR = STUDIO_DIR / "models"
SEM_MODELS_DIR = STUDIO_DIR / "models_semantic"
MULTI_METRICS_PATH = STUDIO_DIR / "multi_metrics_11tactics.json"
CLUSTER_DIR = STUDIO_DIR / "cluster_study"

DEF_SHELL_IDS = ["def_1High_Press", "def_1High_Off", "def_2High_Press", "def_2High_Off"]

CLUSTER_META = [
    {
        "cid": 0,
        "code": "C1",
        "name_ja": "浅層ラリー封じ・チェックダウン罠",
        "name_en": "Underneath Rally-Trap",
        "color": "#1d4ed8",
    },
    {
        "cid": 1,
        "code": "C2",
        "name_ja": "遅延アウトレット・短距離フラット",
        "name_en": "Delayed Outlet / Flat",
        "color": "#0891b2",
    },
    {
        "cid": 2,
        "code": "C3",
        "name_ja": "中距離ゾーン空白・シーム攻略",
        "name_en": "Intermediate Void / Seam",
        "color": "#d97706",
    },
    {
        "cid": 3,
        "code": "C4",
        "name_ja": "深層縦スタック・爆発崩壊ホットスポット",
        "name_en": "Deep Vertical Stack Hotspot",
        "color": "#dc2626",
    },
]

OUTCOME_NAMES = [
    "Incomplete/INT",
    "Trap Completion",
    "Efficient Gain",
    "Breakdown",
]
OUTCOME_COLORS = ["#64748b", "#f59e0b", "#0ea5e9", "#dc2626"]

PHYS_COLS = [
    ("time_to_throw_s", "Time to Throw (s)", "Timing / QB"),
    ("ball_flight_s", "Ball Flight (s)", "Timing / QB"),
    ("qb_drop_depth_yd", "QB Drop Depth (yd)", "Timing / QB"),
    ("qb_lat_move_yd", "QB Lateral Move (yd)", "Timing / QB"),
    ("air_yards", "Air Yards (yd)", "Target Geometry"),
    ("air_minus_ytg_yd", "Air Yards - YTG (yd)", "Target Geometry"),
    ("target_lat_ecc_yd", "Target Sideline Ecc (yd)", "Target Geometry"),
    ("target_depth_throw_yd", "Rec Depth at Throw (yd)", "Target Geometry"),
    ("sep_throw_yd", "Sep at Throw (yd)", "Coverage Leverage"),
    ("vlev_throw_yd", "Vert Leverage Thr (yd)", "Coverage Leverage"),
    ("is_stacked_throw", "Stacked at Throw (%)", "Coverage Leverage"),
    ("lane_clear_throw_yd", "Lane Clearance Thr (yd)", "Coverage Leverage"),
    ("sep_arrival_yd", "Sep at Arrival (yd)", "In-Flight Closing"),
    ("db_closing_yd", "DB Closing (yd)", "In-Flight Closing"),
    ("rec_speed_arrival_yd_s", "Rec Speed Arr (yd/s)", "In-Flight Closing"),
    ("safety_depth_throw_yd", "2-Deep Safety Depth (yd)", "Formation Stretch"),
    ("safety_width_throw_yd", "2-Deep Safety Width (yd)", "Formation Stretch"),
    ("off_vstretch_throw_yd", "Off Vert Stretch (yd)", "Formation Stretch"),
    ("off_width_throw_yd", "Off Width at Throw (yd)", "Formation Stretch"),
]
PHYS_KEYS = [k for k, _, _ in PHYS_COLS]


def min_dist_point_to_segment_batch(
    pts: np.ndarray,  # (N, V, 2)
    a: np.ndarray,    # (N, 2)
    b: np.ndarray,    # (N, 2)
) -> np.ndarray:
    """Minimum Euclidean distance from any defender point in pts to line segment a->b."""
    ab = b - a  # (N, 2)
    ab_sq = np.sum(ab * ab, axis=1, keepdims=True) + 1e-8  # (N, 1)
    ap = pts - a[:, None, :]  # (N, V, 2)
    t = np.sum(ap * ab[:, None, :], axis=2) / ab_sq  # (N, V)
    t = np.clip(t, 0.0, 1.0)
    proj = a[:, None, :] + t[:, :, None] * ab[:, None, :]  # (N, V, 2)
    d = np.linalg.norm(pts - proj, axis=2)  # (N, V)
    return d.min(axis=1)


def extract_physical_table() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z_arr = np.load(LABELED_NPZ, allow_pickle=False)
    z_pre = np.load(PRETHROW_NPZ)
    assert np.array_equal(z_arr["game_ids"], z_pre["game_ids"])
    assert np.array_equal(z_arr["play_ids"], z_pre["play_ids"])

    plays_df = pd.read_csv(
        DATA_DIR / "plays.csv",
        usecols=["gameId", "playId", "possessionTeam", "quarter", "down", "yardsToGo", "playDescription"],
    )
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])
    meta = (
        pd.DataFrame({"gameId": z_arr["game_ids"].astype(np.int64), "playId": z_arr["play_ids"].astype(np.int64)})
        .merge(plays_df, on=["gameId", "playId"], how="left")
        .merge(games_df, on="gameId", how="left")
    )

    xy_arr = z_arr["data"][:, :2].astype(np.float32) * float(z_arr["xy_rms"])      # (N, 2, 64, 14)
    sp_arr = z_arr["data"][:, 2].astype(np.float32) * float(z_arr["s_std"]) + float(z_arr["s_mean"])

    N = len(z_arr["game_ids"])
    ni = np.arange(N)

    # IMPORTANT: z_arr is 100% canonically oriented left->right (QB_t0_x < 0, Def_t0_x > 0).
    # z_pre has ~51% plays mirrored 180 deg, so slice the EXACT throw frame `t_thr` inside z_arr!
    pre_len_f = z_pre["orig_lengths"].astype(np.float32)
    arr_len_f = z_arr["orig_lengths"].astype(np.float32)
    t_thr = np.clip(np.round((pre_len_f - 1.0) / np.maximum(1.0, arr_len_f - 1.0) * 63.0), 1, 62).astype(np.int64)

    xy_thr = xy_arr[ni, :, t_thr, :]  # (N, 14, 2) -> transpose below!
    if xy_thr.shape[1] == 14:
        xy_thr = np.transpose(xy_thr, (0, 2, 1))  # (N, 2, 14)
    sp_thr = sp_arr[ni, t_thr, :]  # (N, 14)

    # Identify targeted receiver & closest defender at throw and arrival
    ball_end = xy_arr[:, :, -1, 0]  # (N, 2)
    rec_end = xy_arr[:, :, -1, 2:7]  # (N, 2, 5)
    d_rb = np.linalg.norm(rec_end - ball_end[:, :, None], axis=1)
    targ_node = np.argmin(d_rb, axis=1) + 2

    targ_xy_thr = xy_thr[ni, :, targ_node]
    targ_xy_arr = xy_arr[ni, :, -1, targ_node]
    def_xy_thr = xy_thr[:, :, 7:14]  # (N, 2, 7)
    def_xy_arr = xy_arr[:, :, -1, 7:14]

    d_td_thr = np.linalg.norm(def_xy_thr - targ_xy_thr[:, :, None], axis=1)
    nn_def_thr = np.argmin(d_td_thr, axis=1) + 7
    sep_thr = d_td_thr[ni, nn_def_thr - 7]

    d_td_arr = np.linalg.norm(def_xy_arr - targ_xy_arr[:, :, None], axis=1)
    nn_def_arr = np.argmin(d_td_arr, axis=1) + 7
    sep_arr = d_td_arr[ni, nn_def_arr - 7]

    # Pre-throw vertical leverage (x_def - x_rec; >0 = DB deeper capping, <0 = Rec stacked DB!)
    vlev_thr = xy_thr[ni, 0, nn_def_thr] - targ_xy_thr[:, 0]
    is_stacked = (vlev_thr < 0.0).astype(np.float32)

    # Lane clearance: min perpendicular dist from any defender at throw to QB->Target line
    qb_xy_thr = xy_thr[:, :, 1]
    def_pts_thr = np.transpose(def_xy_thr, (0, 2, 1))  # (N, 7, 2)
    lane_clear = min_dist_point_to_segment_batch(def_pts_thr, qb_xy_thr, targ_xy_thr)

    # 2-deep safety depth & width at throw
    def_x_thr = xy_thr[:, 0, 7:14]  # (N, 7)
    def_y_thr = xy_thr[:, 1, 7:14]
    top2_idx = np.argsort(def_x_thr, axis=1)[:, -2:]  # (N, 2)
    saf_depth = np.mean(np.take_along_axis(def_x_thr, top2_idx, axis=1), axis=1)
    saf_y = np.take_along_axis(def_y_thr, top2_idx, axis=1)
    saf_width = np.abs(saf_y[:, 0] - saf_y[:, 1])

    ttt = pre_len_f * 0.1
    flight = np.maximum(0.1, (arr_len_f - pre_len_f) * 0.1)
    air_yds = ball_end[:, 0] - xy_arr[:, 0, 0, 0]
    ytg = pd.to_numeric(meta["yardsToGo"], errors="coerce").fillna(10.0).to_numpy(dtype=np.float32)
    epa = np.where(np.isnan(z_arr["epa"]), 0.0, z_arr["epa"]).astype(np.float32)
    yds = np.where(np.isnan(z_arr["playResult"]), 0.0, z_arr["playResult"]).astype(np.float32)
    pr = z_arr["passResult"].astype(str)
    is_bd = z_arr["is_breakdown"].astype(np.int64)

    # 4-way outcome: 0=Incomplete/INT, 1=Trap Completion (C & EPA<=0), 2=Efficient Gain (EPA>0 & !BD), 3=Breakdown
    out4 = np.zeros(N, dtype=np.int64)
    out4[(pr == "C") & (epa <= 0.0) & (is_bd == 0)] = 1
    out4[(epa > 0.0) & (is_bd == 0)] = 2
    out4[is_bd == 1] = 3

    off_team = meta["possessionTeam"].fillna("UNK").astype(str).to_numpy()
    def_team = np.where(meta["possessionTeam"] == meta["homeTeamAbbr"], meta["visitorTeamAbbr"], meta["homeTeamAbbr"]).astype(str)

    df = pd.DataFrame(
        {
            "row_idx": ni,
            "gameId": z_arr["game_ids"].astype(np.int64),
            "playId": z_arr["play_ids"].astype(np.int64),
            "week": pd.to_numeric(meta["week"], errors="coerce").fillna(0).astype(int),
            "quarter": pd.to_numeric(meta["quarter"], errors="coerce").fillna(0).astype(int),
            "down": pd.to_numeric(meta["down"], errors="coerce").fillna(0).astype(int),
            "yards_to_go": ytg,
            "off_team": off_team,
            "def_team": def_team,
            "off_form": z_arr["off_form"].astype(str),
            "def_shell": z_arr["def_shell"].astype(str),
            "shell_2": z_arr["shell_2"].astype(str),
            "route_cluster": z_arr["route_cluster"].astype(str),
            "pass_result": pr,
            "yards": yds,
            "epa": epa,
            "is_breakdown": is_bd,
            "is_success": (epa > 0.0).astype(np.int64),
            "is_complete": (pr == "C").astype(np.int64),
            "outcome_4way": out4,
            "targ_node": targ_node,
            "nn_def_thr": nn_def_thr,
            "nn_def_arr": nn_def_arr,
            "t_throw_idx": t_thr,
            "time_to_throw_s": ttt,
            "ball_flight_s": flight,
            "qb_drop_depth_yd": -xy_thr[:, 0, 1],
            "qb_lat_move_yd": np.abs(xy_thr[:, 1, 1] - xy_arr[:, 1, 0, 1]),
            "air_yards": air_yds,
            "air_minus_ytg_yd": air_yds - ytg,
            "target_lat_ecc_yd": np.abs(ball_end[:, 1] - xy_arr[:, 1, 0, 0]),
            "target_depth_throw_yd": targ_xy_thr[:, 0],
            "sep_throw_yd": sep_thr,
            "sep_arrival_yd": sep_arr,
            "db_closing_yd": sep_thr - sep_arr,
            "db_closing_rate_yd_s": (sep_thr - sep_arr) / np.maximum(0.3, flight),
            "vlev_throw_yd": vlev_thr,
            "is_stacked_throw": is_stacked,
            "rec_speed_throw_yd_s": sp_thr[ni, targ_node],
            "rec_speed_arrival_yd_s": sp_arr[ni, -1, targ_node],
            "lane_clear_throw_yd": lane_clear,
            "off_width_throw_yd": xy_thr[:, 1, 2:7].max(axis=1) - xy_thr[:, 1, 2:7].min(axis=1),
            "off_vstretch_throw_yd": xy_thr[:, 0, 2:7].max(axis=1) - xy_thr[:, 0, 2:7].min(axis=1),
            "safety_depth_throw_yd": saf_depth,
            "safety_width_throw_yd": saf_width,
            "off_spread0_yd": z_arr["off_spread0_yd"].astype(np.float32),
            "cb_depth0_yd": z_arr["cb_depth0_yd"].astype(np.float32),
            "description": meta["playDescription"].fillna("").astype(str),
        }
    )
    return df, xy_arr, t_thr, sp_arr, z_arr["origin_y0"].astype(np.float32)


def pick_best_variant_for_arch(summary: Dict) -> str:
    best_vk, best_v = "global", -1.0
    for vk in ("global", "scratch", "warmstart"):
        cv = summary["models"][vk]["cv5_oof_umap"]
        score = max(cv["tulca_cosine"]["oof_umap_rbf_roc"], cv["tulca_euclidean"]["oof_umap_rbf_roc"])
        if score > best_v:
            best_v = score
            best_vk = vk
    return best_vk


def fit_canonical_c4(pts: np.ndarray, y_bd: np.ndarray, air_yds: np.ndarray) -> Tuple[np.ndarray, str]:
    pts_c = np.asarray(pts, dtype=np.float64)
    labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(pts_c)
    method = "ward"
    if min((labels == c).sum() for c in range(4)) < 15:
        labels = KMeans(n_clusters=4, n_init=25, random_state=42).fit_predict(pts_c)
        method = "kmeans_fallback"

    # Sort canonically by (bd_rate, air_yards) -> C1 lowest risk, C4 highest breakdown hotspot
    order = sorted(
        range(4),
        key=lambda c: (float(y_bd[labels == c].mean()), float(air_yds[labels == c].mean())),
    )
    remap = {old: new for new, old in enumerate(order)}
    c4 = np.array([remap[int(v)] for v in labels], dtype=np.int64)
    return c4, method


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-9))


def summarize_group_df(sub: pd.DataFrame) -> Dict:
    out4 = sub["outcome_4way"].to_numpy()
    n = len(sub)
    d = {
        "n": int(n),
        "bd_rate": round(float(sub["is_breakdown"].mean()), 4),
        "success_rate": round(float(sub["is_success"].mean()), 4),
        "comp_rate": round(float(sub["is_complete"].mean()), 4),
        "trap_comp_rate": round(float((out4 == 1).mean()), 4),
        "inc_int_rate": round(float((out4 == 0).mean()), 4),
        "eff_gain_rate": round(float((out4 == 2).mean()), 4),
        "mean_epa": round(float(sub["epa"].mean()), 3),
        "mean_yards": round(float(sub["yards"].mean()), 2),
        "third_down_rate": round(float((sub["down"] == 3).mean()), 4),
        "top_route": str(sub["route_cluster"].value_counts().index[0]) if n > 0 else "-",
        "means": {k: round(float(sub[k].mean()), 3) for k in PHYS_KEYS},
    }
    return d


def within_cluster_svf(sub: pd.DataFrame, target_col: str = "is_success") -> List[Dict]:
    pos = sub[sub[target_col] == 1]
    neg = sub[sub[target_col] == 0]
    rows = []
    for k, lbl, grp in PHYS_COLS:
        va = pos[k].to_numpy(dtype=np.float64)
        vb = neg[k].to_numpy(dtype=np.float64)
        d_val = cohens_d(va, vb)
        if len(va) >= 5 and len(vb) >= 5:
            try:
                p_val = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
            except Exception:
                p_val = 1.0
        else:
            p_val = 1.0
        rows.append(
            {
                "key": k,
                "label": lbl,
                "group": grp,
                "succ_mean": round(float(np.mean(va)) if len(va) else 0.0, 3),
                "fail_mean": round(float(np.mean(vb)) if len(vb) else 0.0, 3),
                "diff": round(float(np.mean(va) - np.mean(vb)) if (len(va) and len(vb)) else 0.0, 3),
                "cohens_d": round(d_val, 3),
                "p_val": round(p_val, 5),
            }
        )
    return rows


def pick_representative_plays(sub: pd.DataFrame, pts_sub: np.ndarray) -> Dict[str, List[Dict]]:
    out = {"success": [], "failure": []}
    for label, mask in [
        ("success", sub["is_breakdown"].to_numpy() == 1),
        ("failure", sub["outcome_4way"].to_numpy() == 1),  # Prefer Trap Completion for failure showcase!
    ]:
        if mask.sum() < 2:
            mask = (sub["is_success"].to_numpy() == (1 if label == "success" else 0))
        if mask.sum() == 0:
            continue
        idxs = np.flatnonzero(mask)
        cent = pts_sub[idxs].mean(axis=0)
        dists = np.linalg.norm(pts_sub[idxs] - cent[None, :], axis=1)
        pick_local = idxs[np.argsort(dists)[:2]]
        for li in pick_local:
            row = sub.iloc[int(li)]
            out[label].append(
                {
                    "row_idx": int(row["row_idx"]),
                    "week": int(row["week"]),
                    "off_team": str(row["off_team"]),
                    "def_team": str(row["def_team"]),
                    "down": int(row["down"]),
                    "yards_to_go": float(row["yards_to_go"]),
                    "pass_result": str(row["pass_result"]),
                    "yards": round(float(row["yards"]), 1),
                    "epa": round(float(row["epa"]), 2),
                    "is_breakdown": int(row["is_breakdown"]),
                    "outcome_name": OUTCOME_NAMES[int(row["outcome_4way"])],
                    "air_yards": round(float(row["air_yards"]), 1),
                    "sep_throw_yd": round(float(row["sep_throw_yd"]), 2),
                    "sep_arrival_yd": round(float(row["sep_arrival_yd"]), 2),
                    "vlev_throw_yd": round(float(row["vlev_throw_yd"]), 2),
                    "time_to_throw_s": round(float(row["time_to_throw_s"]), 2),
                    "description": str(row["description"])[:130],
                }
            )
    return out


def analyze_tactic_arch(
    tid: str,
    arch: str,
    mdir: Path,
    df_all: pd.DataFrame,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, str]:
    sum_path = mdir / tid / "summary.json"
    npz_path = mdir / tid / "tulca_bundle.npz"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    bz = np.load(npz_path)
    save_dict = {k: bz[k] for k in bz.files}

    best_vk = pick_best_variant_for_arch(summary)
    ridx = save_dict["row_idx"].astype(int)
    sub_df = df_all.iloc[ridx].copy().reset_index(drop=True)
    pts_euc = save_dict[f"{best_vk}_disc_umap_euc"].astype(np.float32)
    pts_cos = save_dict[f"{best_vk}_disc_umap"].astype(np.float32)

    c4, cl_method = fit_canonical_c4(pts_euc, sub_df["is_breakdown"].to_numpy(), sub_df["air_yards"].to_numpy())
    sub_df["cluster"] = c4

    # Cosine 2-lobe comparison vs [C1+C2] vs [C3+C4]
    cos_lobe = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(pts_cos)
    c_half = (c4 >= 2).astype(np.int64)
    agree = max(float((cos_lobe == c_half).mean()), float(((1 - cos_lobe) == c_half).mean()))
    ari_cos_euc = float(adjusted_rand_score(c_half, cos_lobe))

    # Persist cluster_c4_euc back into tulca_bundle.npz for instant web app loading
    save_dict["cluster_c4_euc"] = c4.astype(np.int64)
    save_dict["best_umap_variant_flag"] = np.array([best_vk])
    np.savez_compressed(npz_path, **save_dict)

    # Between-cluster Kruskal-Wallis tests
    kw_tests = {}
    for k, lbl, _ in PHYS_COLS:
        groups = [sub_df.loc[sub_df["cluster"] == c, k].to_numpy(dtype=np.float64) for c in range(4)]
        try:
            H, p = kruskal(*groups)
        except Exception:
            H, p = 0.0, 1.0
        kw_tests[k] = {"H": round(float(H), 2), "p": round(float(p), 6)}

    clusters_info = []
    for c in range(4):
        m = c4 == c
        cdf = sub_df.loc[m]
        stats = summarize_group_df(cdf)
        svf = within_cluster_svf(cdf, "is_success")
        reps = pick_representative_plays(cdf, pts_euc[m])
        clusters_info.append(
            {
                **CLUSTER_META[c],
                "centroid": [round(float(pts_euc[m, 0].mean()), 3), round(float(pts_euc[m, 1].mean()), 3)],
                "stats": stats,
                "within_svf": svf,
                "representative_plays": reps,
            }
        )

    profile = {
        "tactic_id": tid,
        "arch": arch,
        "best_variant": best_vk,
        "clustering_method": cl_method,
        "n_plays": int(len(sub_df)),
        "min_cluster_size": int(min((c4 == c).sum() for c in range(4))),
        "cosine_2lobe_agreement_with_C12_vs_C34": round(agree, 4),
        "cosine_2lobe_ari": round(ari_cos_euc, 4),
        "kruskal_wallis": kw_tests,
        "clusters": clusters_info,
    }
    return profile, ridx, c4, pts_euc, best_vk


def draw_field_diagram_panel(
    ax: plt.Axes,
    row: pd.Series,
    xy_arr: np.ndarray,
    t_thr_all: np.ndarray,
    oy0: float,
    title: str,
    subtitle: str,
) -> None:
    ri = int(row["row_idx"])
    tt = int(t_thr_all[ri])
    tn = int(row["targ_node"])
    dn = int(row["nn_def_thr"])
    ytg = float(row["yards_to_go"])

    ax.set_facecolor("#0b2f1f")
    xa, ya = xy_arr[ri, 0], xy_arr[ri, 1]  # (64, 14)

    min_x = min(-10.0, float(xa.min()) - 2.0)
    max_x = max(ytg + 5.0, float(xa.max()) + 3.0)
    bot_y = -oy0
    top_y = 53.3 - oy0
    min_y = max(bot_y - 1.5, float(ya.min()) - 3.5)
    max_y = min(top_y + 1.5, float(ya.max()) + 3.5)

    # Yard lines
    for yd in range(int(np.ceil(min_x / 5.0) * 5), int(max_x) + 1, 5):
        ax.axvline(yd, color="white", alpha=0.14, lw=0.7, zorder=1)
    ax.axvline(0.0, color="#38bdf8", ls="--", lw=1.3, zorder=2)          # LOS
    ax.axvline(ytg, color="#facc15", ls="--", lw=1.3, zorder=2)          # 1st down line
    ax.axhline(bot_y, color="white", alpha=0.5, lw=1.0, zorder=1)
    ax.axhline(top_y, color="white", alpha=0.5, lw=1.0, zorder=1)

    # Draw background players (faint)
    for v in range(1, 14):
        if v in (1, tn, dn):
            continue
        col = "#f87171" if 2 <= v <= 6 else "#60a5fa"
        ax.plot(xa[:, v], ya[:, v], color=col, alpha=0.32, lw=1.0, zorder=3)
        ax.scatter(xa[-1, v], ya[-1, v], color=col, alpha=0.45, s=22, zorder=4)

    # QB -> Target ball flight
    ax.plot([xa[tt, 1], xa[-1, 0]], [ya[tt, 1], ya[-1, 0]], color="#f59e0b", ls=":", lw=1.9, zorder=5)
    ax.scatter(xa[tt, 1], ya[tt, 1], color="#fef08a", edgecolor="black", s=68, zorder=7)
    ax.text(xa[tt, 1] - 0.6, ya[tt, 1] + 1.4, "QB", color="#fef08a", fontsize=6.6, fontweight="bold")

    # Targeted receiver path (solid snap->throw, lighter throw->arr)
    ax.plot(xa[: tt + 1, tn], ya[: tt + 1, tn], color="#ef4444", lw=2.4, zorder=6)
    ax.plot(xa[tt:, tn], ya[tt:, tn], color="#fca5a5", ls="-", lw=1.8, alpha=0.9, zorder=5)
    ax.scatter(xa[tt, tn], ya[tt, tn], color="#dc2626", marker="s", edgecolor="white", s=46, zorder=8)
    ax.scatter(xa[-1, tn], ya[-1, tn], color="#dc2626", marker="^", edgecolor="white", s=72, zorder=9)

    # Nearest Defender path
    ax.plot(xa[: tt + 1, dn], ya[: tt + 1, dn], color="#3b82f6", lw=2.4, zorder=6)
    ax.plot(xa[tt:, dn], ya[tt:, dn], color="#93c5fd", ls="-", lw=1.8, alpha=0.9, zorder=5)
    ax.scatter(xa[tt, dn], ya[tt, dn], color="#1d4ed8", marker="s", edgecolor="white", s=46, zorder=8)
    ax.scatter(xa[-1, dn], ya[-1, dn], color="#1d4ed8", marker="o", edgecolor="white", s=66, zorder=9)

    # Ball arrival star
    ax.scatter(xa[-1, 0], ya[-1, 0], color="#f59e0b", marker="*", edgecolor="black", s=115, zorder=10)

    # Separation connector lines at throw (cyan) & arrival (white)
    ax.plot([xa[tt, tn], xa[tt, dn]], [ya[tt, tn], ya[tt, dn]], color="#22d3ee", ls="--", lw=1.25, zorder=7)
    ax.plot([xa[-1, tn], xa[-1, dn]], [ya[-1, tn], ya[-1, dn]], color="white", ls="--", lw=1.15, zorder=7)

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.1, fontweight="bold", pad=4)
    ax.tick_params(labelsize=6.5)


def generate_figures(
    tactics: List[Dict],
    df_all: pd.DataFrame,
    xy_arr: np.ndarray,
    t_thr_all: np.ndarray,
    oy0: np.ndarray,
    report: Dict,
) -> List[Dict]:
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    pooled_df = pd.read_csv(CLUSTER_DIR / "noblitz2492_physical_and_cluster_profiles.csv")
    c_colors = [m["color"] for m in CLUSTER_META]

    # ---------------- FIG 1: 6-Tactic 4-Cluster UMAP + 4-Way Outcomes + Cosine Bridge ----------------
    fig = plt.figure(figsize=(22.0, 14.0))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.18, 1.0], hspace=0.34)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.14)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.05, 1.0], wspace=0.28)
    fig.suptitle(
        "4 Canonical Tactical Regimes (C1-C4) in Post-TULCA Euclidean UMAP & Outcome Taxonomy (N=2,492 No-Blitz Plays)\n"
        "C1: Rally-Trap | C2: Delayed Outlet/Flat | C3: Intermediate Void/Seam | C4: Deep Vertical Stack Hotspot",
        fontsize=13.8, fontweight="bold", y=0.975,
    )

    show_tids = [
        "off_3x1_Trips", "off_2x2_Balanced", "def_1High_Press",
        "def_2High_Off", "match_3x1_x_2High", "match_2x2_x_2High",
    ]
    tid_lbl = {t["id"]: t["short_label"] for t in tactics}
    for i, tid in enumerate(show_tids):
        ax = fig.add_subplot(gs_top[0, i])
        bz = np.load(ORIG_MODELS_DIR / tid / "tulca_bundle.npz")
        prof = report["orig"]["per_tactic"][tid]
        vk = prof["best_variant"]
        pts = bz[f"{vk}_disc_umap_euc"]
        c4 = bz["cluster_c4_euc"]
        y_bd = bz["y_bd"]

        for c in range(4):
            m = c4 == c
            m0 = m & (y_bd == 0)
            m1 = m & (y_bd == 1)
            ax.scatter(pts[m0, 0], pts[m0, 1], c=c_colors[c], s=14, alpha=0.42, marker="o", linewidths=0)
            ax.scatter(pts[m1, 0], pts[m1, 1], c=c_colors[c], s=32, alpha=0.92, marker="^", edgecolors="white", linewidths=0.35)
            cx, cy = pts[m, 0].mean(), pts[m, 1].mean()
            bd_pct = prof["clusters"][c]["stats"]["bd_rate"] * 100
            ax.text(
                cx, cy, f"C{c+1}\n{bd_pct:.0f}%", fontsize=6.8, fontweight="bold",
                ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=c_colors[c], edgecolor="white", lw=0.8, alpha=0.92),
            )
        ax.set_title(f"{tid_lbl[tid]}\n(Orig {vk[:4]}, N={len(pts)})", fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-Left: 4-Way Outcome Stacked Bar (Pooled N=2,492 Defense Shells)
    ax1 = fig.add_subplot(gs_bot[0, 0])
    xs = np.arange(4)
    c_labels = [f"C{c+1}: {CLUSTER_META[c]['name_en']}\n(n={(pooled_df['orig_cluster_c4']==c).sum()})" for c in range(4)]
    bottom = np.zeros(4)
    for oid, (onm, ocol) in enumerate(zip(OUTCOME_NAMES, OUTCOME_COLORS)):
        vals = np.array([(pooled_df.loc[pooled_df["orig_cluster_c4"] == c, "outcome_4way"] == oid).mean() * 100 for c in range(4)])
        ax1.bar(xs, vals, bottom=bottom, width=0.58, color=ocol, edgecolor="white", lw=0.8, label=onm)
        for xi, v, b in zip(xs, vals, bottom):
            if v >= 6.0:
                ax1.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals

    ax1_r = ax1.twinx()
    comp_rates = [pooled_df.loc[pooled_df["orig_cluster_c4"] == c, "is_complete"].mean() * 100 for c in range(4)]
    mean_epas = [pooled_df.loc[pooled_df["orig_cluster_c4"] == c, "epa"].mean() for c in range(4)]
    ax1_r.plot(xs, comp_rates, color="#111827", marker="D", ms=7, lw=2.3, ls="--", label="Completion % (Paradox!)")
    for xi, cr, ep in zip(xs, comp_rates, mean_epas):
        ax1_r.text(xi, cr + 3.0, f"Comp {cr:.1f}%\n(EPA {ep:+.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111827",
                   bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="#cbd5e1"))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(c_labels, fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1_r.set_ylim(25, 105)
    ax1.set_ylabel("Outcome Share (%)", fontsize=9.8, fontweight="bold")
    ax1_r.set_ylabel("Pass Completion Rate (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(A) Completion-EPA Paradox Across Clusters (Pooled 4 Defense Shells, N=2,492)", fontsize=10.8, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.1, frameon=True)

    # Bottom-Right: Cosine 2-Island Bridge (def_1High_Press & All-11 Agreement)
    ax2 = fig.add_subplot(gs_bot[0, 1])
    tids_all = [t["id"] for t in tactics]
    orig_ag = [report["orig"]["per_tactic"][t]["cosine_2lobe_agreement_with_C12_vs_C34"] * 100 for t in tids_all]
    sem_ag = [report["sem"]["per_tactic"][t]["cosine_2lobe_agreement_with_C12_vs_C34"] * 100 for t in tids_all]
    xt = np.arange(len(tids_all))
    ax2.bar(xt - 0.19, sem_ag, 0.36, color="#0284c7", label=f"Semantic (32d) Mean={np.mean(sem_ag):.1f}%")
    ax2.bar(xt + 0.19, orig_ag, 0.36, color="#10b981", label=f"Original (D=512) Mean={np.mean(orig_ag):.1f}%")
    ax2.axhline(50.0, ls="--", color="#dc2626", lw=1.0, label="Random Split (50%)")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([tid_lbl[t] for t in tids_all], rotation=28, ha="right", fontsize=8.0)
    ax2.set_ylim(45, 105)
    ax2.set_ylabel("Agreement (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(B) Cosine UMAP 2-Island vs Euclidean [C1+C2] vs [C3+C4] Polarity", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.1, frameon=True)
    ax2.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(left=0.05, right=0.96, top=0.895, bottom=0.12)
    p1 = CLUSTER_DIR / "cluster_fig1_4regime_umap_and_outcomes.png"
    fig.savefig(p1, dpi=240)
    plt.close(fig)

    # ---------------- FIG 2: Physical Feature Fingerprint Heatmap + 6 Profiles ----------------
    fig = plt.figure(figsize=(21.0, 11.8))
    gs = gridspec.GridSpec(2, 5, figure=fig, width_ratios=[2.3, 1.0, 1.0, 1.0, 1.0], wspace=0.36, hspace=0.38)
    fig.suptitle(
        "Physical & Spatiotemporal Feature Fingerprints of the 4 UMAP Clusters (Pooled 4 Defense Shells, N=2,492, Original D=512)\n"
        "Color = Standardized Cluster Mean (z-score) | Text = Real Physical Mean (yd, yd/s, s, or %)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    ax_hm = fig.add_subplot(gs[:, 0])
    zmat = np.zeros((len(PHYS_COLS), 4))
    annot = np.empty((len(PHYS_COLS), 4), dtype=object)
    for r, (k, lbl, grp) in enumerate(PHYS_COLS):
        vals = pooled_df[k].to_numpy(dtype=np.float64)
        mu, sd = float(vals.mean()), float(vals.std() + 1e-8)
        for c in range(4):
            cm = float(pooled_df.loc[pooled_df["orig_cluster_c4"] == c, k].mean())
            zmat[r, c] = np.clip((cm - mu) / sd, -1.8, 1.8)
            if k == "is_stacked_throw":
                annot[r, c] = f"{cm*100:.1f}%"
            elif k.endswith("_s"):
                annot[r, c] = f"{cm:.2f}s"
            else:
                annot[r, c] = f"{cm:+.1f}" if k in ("air_minus_ytg_yd", "vlev_throw_yd") else f"{cm:.2f}"

    sns.heatmap(
        zmat, annot=annot, fmt="", cmap="RdBu_r", center=0.0, vmin=-1.3, vmax=1.3,
        xticklabels=["C1\nRally-Trap", "C2\nOutlet/Flat", "C3\nVoid/Seam", "C4\nDeep Stack"],
        yticklabels=[lbl for _, lbl, _ in PHYS_COLS],
        ax=ax_hm, linewidths=0.5, linecolor="white",
        annot_kws={"fontsize": 8.0, "fontweight": "bold"},
        cbar_kws={"label": "Cluster Mean z-score"},
    )
    ax_hm.set_title("(A) 19 Physical Features × 4 Clusters", fontsize=11.0, fontweight="bold", pad=8)

    # Right 2x3 panels -> use subgridspec inside gs[:, 1:]
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[:, 1:], wspace=0.35, hspace=0.38)
    hl_vars = [
        ("air_yards", "Air Yards (yd)"),
        ("air_minus_ytg_yd", "Air Yards - YTG (yd)"),
        ("time_to_throw_s", "Time to Throw (s)"),
        ("vlev_throw_yd", "Pre-Throw Vert Leverage\n(x_def - x_rec, <0=Stacked)"),
        ("db_closing_yd", "DB In-Flight Closing (yd)"),
        ("safety_depth_throw_yd", "2-Deep Safety Depth (yd)"),
    ]
    for i, (k, yl) in enumerate(hl_vars):
        ax = fig.add_subplot(gs_r[i // 3, i % 3])
        grps = [pooled_df.loc[pooled_df["orig_cluster_c4"] == c, k].to_numpy() for c in range(4)]
        H, p = kruskal(*grps)
        means = [g.mean() for g in grps]
        ses = [1.96 * g.std(ddof=1) / np.sqrt(len(g)) for g in grps]
        ax.bar(range(4), means, yerr=ses, color=c_colors, alpha=0.88, capsize=4, edgecolor="white", lw=0.8)
        if k in ("air_minus_ytg_yd", "vlev_throw_yd"):
            ax.axhline(0.0, ls="--", color="#111827", lw=1.0)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["C1", "C2", "C3", "C4"], fontweight="bold")
        p_txt = "<1e-4" if p < 1e-4 else f"{p:.3f}"
        ax.set_title(f"{yl}\nKW H={H:.1f}, p={p_txt}", fontsize=9.0, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(left=0.145, right=0.985, top=0.89, bottom=0.07)
    p2 = CLUSTER_DIR / "cluster_fig2_physical_feature_fingerprints.png"
    fig.savefig(p2, dpi=240)
    plt.close(fig)

    # ---------------- FIG 3: Within-Cluster Success vs Failure Drivers (2x2) ----------------
    fig, axes = plt.subplots(2, 2, figsize=(20.5, 12.6))
    fig.suptitle(
        "What Flips Play Success (EPA > 0) vs Failure (EPA <= 0) INSIDE the Exact Same UMAP Cluster? (Pooled N=2,492)\n"
        "Pre-Throw Causal Leverage & Lane Clearance vs In-Flight DB Closing + Cross-Architecture Consistency",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    # Panel (A): Cohen's d forest bar inside C1..C4
    ax = axes[0, 0]
    drv_keys = [
        ("air_yards", "Air Yards"),
        ("air_minus_ytg_yd", "Air − YTG"),
        ("vlev_throw_yd", "VertLev Throw\n(<0=Stacked)"),
        ("sep_throw_yd", "Sep at Throw"),
        ("sep_arrival_yd", "Sep at Arrival"),
        ("db_closing_yd", "DB Closing"),
        ("lane_clear_throw_yd", "Lane Clear Thr"),
        ("rec_speed_arrival_yd_s", "Rec Spd Arr"),
        ("time_to_throw_s", "Time to Throw"),
    ]
    y_pos = np.arange(len(drv_keys))
    bh = 0.19
    for c in range(4):
        svf_map = {r["key"]: r for r in report["orig"]["pooled_defense_4"]["clusters"][c]["within_svf"]}
        ds = [svf_map[k]["cohens_d"] for k, _ in drv_keys]
        ax.barh(y_pos + (1.5 - c) * bh, ds, height=bh - 0.02, color=c_colors[c], label=f"C{c+1}: {CLUSTER_META[c]['name_en']}")
    ax.axvline(0.0, color="#111827", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([l for _, l in drv_keys], fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Cohen's d (Success EPA>0 − Failure EPA<=0)", fontsize=9.5, fontweight="bold")
    ax.set_title("(A) Within-Cluster Success vs Failure Effect Sizes", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.7, loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.3)

    # Panel (B): Cushion & Closing Slopegraph (Sep Throw -> Sep Arrival) for C3 & C4
    ax = axes[0, 1]
    for c, mkr, lsz in [(2, "o", "-"), (3, "^", "--")]:
        cdf = pooled_df[pooled_df["orig_cluster_c4"] == c]
        for sflag, slbl, col in [(1, "Success (EPA>0)", "#10b981"), (0, "Fail (EPA<=0)", "#ef4444")]:
            sdf = cdf[cdf["is_success"] == sflag]
            st, sa = sdf["sep_throw_yd"].mean(), sdf["sep_arrival_yd"].mean()
            vl = sdf["vlev_throw_yd"].mean()
            ax.plot([0, 1], [st, sa], color=col, ls=lsz, marker=mkr, ms=8.5, lw=2.5,
                    label=f"C{c+1} {slbl} (Δ={sa-st:+.2f}yd, VLev={vl:+.2f})")
            ax.text(-0.04, st, f"{st:.2f}yd", ha="right", va="center", fontsize=7.6, color=col, fontweight="bold")
            ax.text(1.04, sa, f"{sa:.2f}yd", ha="left", va="center", fontsize=7.6, color=col, fontweight="bold")
    ax.set_xlim(-0.32, 1.32)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["At QB Throw\n(Pre-Throw Cushion)", "At Ball Arrival\n(Catch-Point Separation)"], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Receiver-to-Nearest-Defender Separation (yd)", fontsize=9.6, fontweight="bold")
    ax.set_title("(B) Cushion & In-Flight Closing Paradox (C3 Seam & C4 Deep Shot)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel (C): 2D Phase Diagram (Air Yards vs Pre-Throw Vertical Leverage)
    ax = axes[1, 0]
    air_edges = np.array([-5, 5, 10, 15, 22, 45])
    vlev_edges = np.array([-10, -2.5, -0.5, 1.0, 3.0, 12])
    bd_grid = np.full((len(vlev_edges) - 1, len(air_edges) - 1), np.nan)
    cnt_grid = np.zeros_like(bd_grid, dtype=int)
    for r in range(len(vlev_edges) - 1):
        for c in range(len(air_edges) - 1):
            m = (
                (pooled_df["air_yards"] >= air_edges[c]) & (pooled_df["air_yards"] < air_edges[c + 1])
                & (pooled_df["vlev_throw_yd"] >= vlev_edges[r]) & (pooled_df["vlev_throw_yd"] < vlev_edges[r + 1])
            )
            cnt_grid[r, c] = int(m.sum())
            if m.sum() >= 15:
                bd_grid[r, c] = float(pooled_df.loc[m, "is_breakdown"].mean() * 100)
    an_p = np.empty_like(bd_grid, dtype=object)
    for r in range(bd_grid.shape[0]):
        for c in range(bd_grid.shape[1]):
            an_p[r, c] = f"{bd_grid[r,c]:.0f}%\n(n={cnt_grid[r,c]})" if np.isfinite(bd_grid[r, c]) else f"n={cnt_grid[r,c]}"
    sns.heatmap(
        bd_grid, annot=an_p, fmt="", cmap="YlOrRd", vmin=2, vmax=55,
        xticklabels=[f"{air_edges[i]}–{air_edges[i+1]}" for i in range(len(air_edges) - 1)],
        yticklabels=[f"{vlev_edges[i]} to {vlev_edges[i+1]}" for i in range(len(vlev_edges) - 1)],
        ax=ax, linewidths=0.6, linecolor="white", annot_kws={"fontsize": 8.0, "fontweight": "bold"},
        cbar_kws={"label": "Empirical Breakdown Rate (%)"},
    )
    ax.invert_yaxis()
    ax.axhline(2.3, color="#0f172a", ls="--", lw=1.6)
    ax.set_xlabel("Air Yards at Arrival (yd)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Pre-Throw Vert Leverage: x_def − x_rec (yd)\n(<0 = Receiver Stacked DB!)", fontsize=9.2, fontweight="bold")
    ax.set_title("(C) Empirical Breakdown Phase Diagram (Air Yards × Vertical Leverage)", fontsize=10.8, fontweight="bold")

    # Panel (D): Semantic (32d) vs Original (D=512) Cluster Gradient Consistency
    ax = axes[1, 1]
    xc = np.arange(4)
    bw = 0.20
    s_bd = [report["sem"]["pooled_defense_4"]["clusters"][c]["stats"]["bd_rate"] * 100 for c in range(4)]
    o_bd = [report["orig"]["pooled_defense_4"]["clusters"][c]["stats"]["bd_rate"] * 100 for c in range(4)]
    s_air = [report["sem"]["pooled_defense_4"]["clusters"][c]["stats"]["means"]["air_yards"] for c in range(4)]
    o_air = [report["orig"]["pooled_defense_4"]["clusters"][c]["stats"]["means"]["air_yards"] for c in range(4)]
    ax.bar(xc - 1.5 * bw, s_bd, bw, color="#38bdf8", label="Sem (32d) BD %")
    ax.bar(xc - 0.5 * bw, o_bd, bw, color="#10b981", label="Orig (D=512) BD %")
    ax.bar(xc + 0.5 * bw, s_air, bw, color="#0369a1", label="Sem (32d) Air Yards")
    ax.bar(xc + 1.5 * bw, o_air, bw, color="#047857", label="Orig (D=512) Air Yards")
    ari_so = adjusted_rand_score(pooled_df["sem_cluster_c4"], pooled_df["orig_cluster_c4"])
    ax.set_xticks(xc)
    ax.set_xticklabels(["C1\nRally-Trap", "C2\nOutlet/Flat", "C3\nVoid/Seam", "C4\nDeep Stack"], fontweight="bold")
    ax.set_ylabel("BD Rate (%)  /  Mean Air Yards (yd)", fontsize=9.6, fontweight="bold")
    ax.set_title(f"(D) Cross-Architecture Convergence (Sem vs Orig, ARI={ari_so:.3f})", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0.015, 1, 0.925])
    p3 = CLUSTER_DIR / "cluster_fig3_within_cluster_success_vs_failure.png"
    fig.savefig(p3, dpi=240)
    plt.close(fig)

    # ---------------- FIG 4: 2x4 Representative NFL Field Trajectories (def_2High_Off) ----------------
    fig, axes = plt.subplots(2, 4, figsize=(21.0, 10.6))
    fig.suptitle(
        "Representative 1:1 NFL Field Trajectories Across C1–C4 (2H-Off Coverage, Original D=512)\n"
        "Top Row = Representative Breakdown / Success | Bottom Row = Representative Trap Completion / Failure | Cyan Line = Throw Sep, White Line = Arrival Sep",
        fontsize=12.8, fontweight="bold", y=0.975,
    )
    prof_2ho = report["orig"]["per_tactic"]["def_2High_Off"]
    for c in range(4):
        cl_info = prof_2ho["clusters"][c]
        for r_i, kind, r_lbl in [(0, "success", "SUCC/BD"), (1, "failure", "FAIL/TRAP")]:
            ax = axes[r_i, c]
            plist = cl_info["representative_plays"][kind]
            if not plist:
                ax.axis("off")
                continue
            rp = plist[0]
            row = df_all.iloc[rp["row_idx"]]
            t1 = f"C{c+1} [{r_lbl}] W{rp['week']} {rp['off_team']} vs {rp['def_team']} ({rp['pass_result']} {rp['yards']}yd)"
            t2 = f"EPA {rp['epa']:+.2f} | Air {rp['air_yards']:+.1f}yd | Sep {rp['sep_throw_yd']:.1f}->{rp['sep_arrival_yd']:.1f} | VLev {rp['vlev_throw_yd']:+.1f}yd"
            draw_field_diagram_panel(ax, row, xy_arr, t_thr_all, float(oy0[rp["row_idx"]]), t1, t2)

    fig.subplots_adjust(left=0.035, right=0.985, top=0.885, bottom=0.045, wspace=0.14, hspace=0.28)
    p4 = CLUSTER_DIR / "cluster_fig4_archetype_field_diagrams.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)

    return [
        {"key": "cluster_fig1", "title": "4戦術クラスタ (C1-C4) UMAP & 4段階結果のパラドックス", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "cluster_fig2", "title": "4戦術クラスタ 物理・時空間特徴フィンガープリント (19指標)", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "cluster_fig3", "title": "同一クラスタ内 成功 vs 失敗の物理要因 & 縦レバレッジ相図", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "cluster_fig4", "title": "C1-C4 代表プレー 1:1 NFL フィールド軌跡図 (2H-Off)", "file": str(p4.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t0 = time.time()
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Deep UMAP Cluster Characteristics & Outcome Drivers Study ===")

    z_arr = np.load(LABELED_NPZ, allow_pickle=False)
    tactics = define_tactics(z_arr)
    tids = [t["id"] for t in tactics]

    print("[1/4] Extracting 19 real-unit physical features across N=2,492 plays...")
    df_all, xy_arr, t_thr_all, sp_arr, oy0 = extract_physical_table()

    report: Dict = {
        "meta": {
            "num_plays": int(len(df_all)),
            "num_tactics": len(tactics),
            "cluster_meta": CLUSTER_META,
            "outcome_names": OUTCOME_NAMES,
            "physical_features": [{"key": k, "label": l, "group": g} for k, l, g in PHYS_COLS],
        },
        "orig": {"per_tactic": {}, "pooled_defense_4": {}},
        "sem": {"per_tactic": {}, "pooled_defense_4": {}},
        "figures": [],
    }

    # Analyze all 11 tactics x both architectures
    print("[2/4] Clustering all 11 tactics x 2 architectures & computing stats...")
    pooled_assign = {"orig": np.full(len(df_all), -1, dtype=int), "sem": np.full(len(df_all), -1, dtype=int)}
    pooled_pts = {"orig": np.zeros((len(df_all), 2), dtype=np.float32), "sem": np.zeros((len(df_all), 2), dtype=np.float32)}

    for arch, mdir in [("orig", ORIG_MODELS_DIR), ("sem", SEM_MODELS_DIR)]:
        for tid in tids:
            prof, ridx, c4, pts_euc, best_vk = analyze_tactic_arch(tid, arch, mdir, df_all)
            report[arch]["per_tactic"][tid] = prof
            if tid in DEF_SHELL_IDS:
                pooled_assign[arch][ridx] = c4
                pooled_pts[arch][ridx] = pts_euc
        print(
            f"  [{arch}] min_cluster_size across 11 tactics = "
            f"{min(report[arch]['per_tactic'][t]['min_cluster_size'] for t in tids)} | "
            f"mean Cosine-2lobe vs C12/C34 agree = "
            f"{np.mean([report[arch]['per_tactic'][t]['cosine_2lobe_agreement_with_C12_vs_C34'] for t in tids])*100:.1f}%"
        )

    assert (pooled_assign["orig"] >= 0).all() and (pooled_assign["sem"] >= 0).all()
    df_all["orig_cluster_c4"] = pooled_assign["orig"]
    df_all["sem_cluster_c4"] = pooled_assign["sem"]
    csv_path = CLUSTER_DIR / "noblitz2492_physical_and_cluster_profiles.csv"
    df_all.to_csv(csv_path, index=False)

    # Pooled 4-Defense-Shell summary (every play counted strictly once, N=2,492!)
    for arch in ("orig", "sem"):
        col = f"{arch}_cluster_c4"
        kw_p = {}
        for k, _, _ in PHYS_COLS:
            grps = [df_all.loc[df_all[col] == c, k].to_numpy(dtype=np.float64) for c in range(4)]
            H, p = kruskal(*grps)
            kw_p[k] = {"H": round(float(H), 2), "p": round(float(p), 8)}
        cl_list = []
        for c in range(4):
            m = df_all[col].to_numpy() == c
            cdf = df_all.loc[m]
            cl_list.append(
                {
                    **CLUSTER_META[c],
                    "stats": summarize_group_df(cdf),
                    "within_svf": within_cluster_svf(cdf, "is_success"),
                    "within_comp_inc": within_cluster_svf(cdf, "is_complete"),
                    "representative_plays": pick_representative_plays(cdf, pooled_pts[arch][m]),
                }
            )
        report[arch]["pooled_defense_4"] = {
            "n_plays": int(len(df_all)),
            "kruskal_wallis": kw_p,
            "clusters": cl_list,
        }

    # Print headline summary table
    print("\n=== POOLED N=2,492 CLUSTER SUMMARY (Original D=512 Post-TULCA Euclidean UMAP) ===")
    for cl in report["orig"]["pooled_defense_4"]["clusters"]:
        st = cl["stats"]
        ms = st["means"]
        print(
            f"  {cl['code']} {cl['name_en']:28s} (n={st['n']:4d}) | "
            f"BD={st['bd_rate']*100:4.1f}% | Comp={st['comp_rate']*100:4.1f}% | Trap={st['trap_comp_rate']*100:4.1f}% | "
            f"EPA={st['mean_epa']:+.2f} | Air={ms['air_yards']:4.1f}yd | Air-YTG={ms['air_minus_ytg_yd']:+4.1f} | "
            f"TTT={ms['time_to_throw_s']:.2f}s | VLev={ms['vlev_throw_yd']:+4.2f}yd | DBClose={ms['db_closing_yd']:+4.2f}yd"
        )

    print("\n[3/4] Generating 4 publication-grade cluster figures...")
    figs = generate_figures(tactics, df_all, xy_arr, t_thr_all, oy0, report)
    report["figures"] = figs

    rep_path = CLUSTER_DIR / "umap_cluster_characteristics_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append cluster_fig1..4 to multi_metrics_11tactics.json so Tab 5 displays all 10 figures
    print("[4/4] Registering cluster figures in multi_metrics_11tactics.json...")
    mm = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm["figures"] if not fg["key"].startswith("cluster_fig")]
    mm["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== CLUSTER STUDY COMPLETE in {time.time() - t0:.1f}s -> {rep_path} ===")


if __name__ == "__main__":
    main()
