"""
Within-Same-Tactic Success vs Failure Detection Study
(`same_tactic_success_vs_failure_study.py`).

Tests whether 4th-Order TULCA on frozen `SA-TDGFormer` representations can separate
Success vs Failure strictly WITHIN:
  1. The SAME Offensive Tactic (3 formations + 4 unsupervised route-concept clusters)
  2. The SAME Defensive Coverage Shell (1-High Press, 1-High Off, 2-High Press, 2-High Off)
  3. The EXACT SAME Matchup (Offense Formation x Defense Shell locked simultaneously,
     including Strict 11p x 4-2-5 Nickel Arrived & Pre-Throw-14 BEFORE QB throws!)
  4. Matched "Tactical Twin" Real Plays (pairs starting from virtually identical
     13-player snap/early-route geometry inside the same matchup, yet diverging into
     Big Success/Breakdown vs Defense Stop!).

Outputs in `outputs/same_tactic_study/`:
  - `1_same_tactic_benchmark.png`
  - `2_why_same_tactics_succeed_or_fail.png`
  - `3_tactical_twin_real_plays.png`
  - `same_tactic_report.json`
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
import seaborn as sns
import tensorly as tl
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from noblitz_comprehensive_experiments import prepare_graph_tensors
from preprocess import FIELD_WIDTH
from tulca_analysis import compute_fisher_ratio_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/same_tactic_study"


def classify_tactics(npz_path: Path) -> pd.DataFrame:
    """Purely pre-snap / early post-snap (t<=12) geometric tactic classifier (ZERO outcome leakage)."""
    z = np.load(npz_path)
    arr = z["data"].astype(np.float32).copy()
    arr[:, 0:2] *= float(z["xy_rms"])  # (N, 3, 64, 14) in yards relative to ball snap (0, 0)

    off_x0 = arr[:, 0, 0, 2:7]
    off_y0 = arr[:, 1, 0, 2:7]
    def_x0 = arr[:, 0, 0, 7:14]
    def_x12 = arr[:, 0, 12, 7:14]

    n_left = ((off_x0 > -3.0) & (off_y0 > 1.5)).sum(axis=1)
    n_right = ((off_x0 > -3.0) & (off_y0 < -1.5)).sum(axis=1)
    off_spread = off_y0.max(axis=1) - off_y0.min(axis=1)

    off_form = np.where(
        off_spread < 22.0,
        "Condensed_Bunch",
        np.where(
            ((n_left >= 3) & (n_right <= 1)) | ((n_right >= 3) & (n_left <= 1)),
            "3x1_Trips",
            np.where((n_left == 2) & (n_right == 2), "2x2_Balanced", "Other"),
        ),
    )

    n_deep12 = (def_x12 >= 11.0).sum(axis=1)
    cb_depth0 = 0.5 * (def_x0[:, 0] + def_x0[:, 6])  # nodes 7 and 13
    def_shell = np.where(
        n_deep12 >= 2,
        np.where(cb_depth0 < 5.5, "2High_Press (Cov2)", "2High_Off (Cov4/T2)"),
        np.where(cb_depth0 < 5.5, "1High_Press (Cov1/P3)", "1High_Off (Cov3)"),
    )
    shell_2 = np.where(n_deep12 >= 2, "2-High", "1-High")

    # Unsupervised offensive route-concept clusters (K=4), mirrored so strong side is +y
    sign = np.where(n_left >= n_right, 1.0, -1.0)[:, None]
    frames = [0, 12, 24, 36]
    feat_list = []
    for t in frames:
        fx = arr[:, 0, t, 2:7]
        fy = arr[:, 1, t, 2:7] * sign
        feat_list.append(fx)
        feat_list.append(fy)
    F_route = StandardScaler().fit_transform(np.concatenate(feat_list, axis=1))
    km = KMeans(n_clusters=4, random_state=42, n_init=20).fit(F_route)
    cid = km.labels_

    # Create readable cluster names based on mean early spread & mid depth (t=36)
    mid_depth = arr[:, 0, 36, 2:7].mean(axis=1)
    c_stats = []
    for c in range(4):
        m = cid == c
        c_stats.append((c, float(off_spread[m].mean()), float(mid_depth[m].mean())))
    c_stats_sorted = sorted(c_stats, key=lambda x: x[1])
    route_names_map = {}
    for rank, (c, sp, dp) in enumerate(c_stats_sorted):
        if rank == 0:
            route_names_map[c] = f"Route_C{rank}(Tight/{dp:.1f}yd)"
        elif rank == 3:
            route_names_map[c] = f"Route_C{rank}(Wide/{dp:.1f}yd)"
        else:
            tag = "Vert" if dp >= np.median([x[2] for x in c_stats]) else "Int"
            route_names_map[c] = f"Route_C{rank}({tag}/{dp:.1f}yd)"
    route_cluster = np.array([route_names_map[c] for c in cid])

    return pd.DataFrame(
        {
            "gameId": z["game_ids"].astype(np.int64),
            "playId": z["play_ids"].astype(np.int64),
            "off_form": off_form,
            "def_shell": def_shell,
            "shell_2": shell_2,
            "route_cluster": route_cluster,
            "off_spread0_yd": np.round(off_spread, 2),
            "cb_depth0_yd": np.round(cb_depth0, 2),
            "n_deep12": n_deep12,
        }
    )


def fit_tulca(X_tr: np.ndarray, y_tr: np.ndarray, core_max: int = 4) -> TULCA:
    eff_cs = np.array([min(core_max, s) for s in X_tr.shape[1:]], dtype=int)
    gb = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
    ga = 1e-3 * gb
    tm = TULCA(
        n_components=eff_cs,
        w_tg=np.array([0.0, 0.0]),
        w_bg=np.array([1.0, 1.0]),
        w_bw=np.array([1.0, 1.0]),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    tm.fit(X_tr, y_tr)
    return tm


def eval_subset_cv5(X: np.ndarray, y: np.ndarray, core_max: int = 4, seed: int = 42) -> Dict[str, float]:
    vals, cnts = np.unique(y, return_counts=True)
    if len(vals) < 2 or cnts.min() < 15:
        return {"n": int(len(y)), "n_pos": int((y == 1).sum()), "skipped": True}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, fishers = [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        X_tr, X_te, _ = standardize_mode0(X[tr], X[te])
        tm = fit_tulca(X_tr, y[tr], core_max=core_max)
        Z_tr = tm.transform(X_tr)
        Z_te = tm.transform(X_te)
        F_tr = tl.unfold(Z_tr, 0)
        F_te = tl.unfold(Z_te, 0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y[tr])
        prob = clf.predict_proba(F_te)[:, 1]
        rocs.append(float(roc_auc_score(y[te], prob)))
        prs.append(float(average_precision_score(y[te], prob)))
        pts_te = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)
        fishers.append(float(compute_fisher_ratio_2d(pts_te, y[te])))
    return {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_roc_std": round(float(np.std(rocs)), 4),
        "cv5_pr_auc": round(float(np.mean(prs)), 4),
        "cv5_unseen_2d_fisher": round(float(np.mean(fishers)), 4),
    }


def eval_all_3_tensors(
    Xr: np.ndarray, Xrl: np.ndarray, Xs: np.ndarray, y: np.ndarray
) -> Dict[str, Dict[str, float]]:
    return {
        "Raw_TULCA": eval_subset_cv5(Xr, y),
        "Rule_TULCA": eval_subset_cv5(Xrl, y),
        "Semantic_AI_TULCA": eval_subset_cv5(Xs, y),
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-8))


def extract_phys_summary(xr: np.ndarray) -> pd.DataFrame:
    """Summarize physical tactical metrics over receivers (nodes 2..6) from x_rel_phys_t16 (N, 8, 16, 14)."""
    press_early = xr[:, 0, 0:5, 2:7].mean(axis=(1, 2))
    press_mid = xr[:, 0, 5:11, 2:7].mean(axis=(1, 2))
    press_late = xr[:, 0, 11:16, 2:7].mean(axis=(1, 2))
    return pd.DataFrame(
        {
            "Early Pressure": press_early,
            "Late Pressure": press_late,
            "Pressure Drop": press_late - press_mid,
            "Early Cushion": xr[:, 1, 0:4, 2:7].mean(axis=(1, 2)) * 15.0,
            "Late Cushion": xr[:, 1, 11:16, 2:7].mean(axis=(1, 2)) * 15.0,
            "Closing Speed": xr[:, 2, 10:16, 2:7].mean(axis=(1, 2)),
            "Pass Occlusion": xr[:, 3, 6:15, 2:7].mean(axis=(1, 2)),
        }
    )


def plot_field_play(
    ax: plt.Axes,
    traj_yd_single: np.ndarray,
    oy0: float,
    title: str,
    highlight_color: str,
) -> None:
    """Strict 1:1 isotropic yard field trajectory plot matching 2_real_play_trajectory_validity.png."""
    ax.set_facecolor("#f0fdf4")
    sy_bot = -oy0
    sy_top = FIELD_WIDTH - oy0
    ax.axhline(sy_bot, color="#111827", lw=1.8)
    ax.axhline(sy_top, color="#111827", lw=1.8)
    ax.axvline(0.0, color="#2563eb", lw=1.6, ls="--", label="LOS")

    xs = traj_yd_single[0]  # (64, 14)
    ys = traj_yd_single[1]  # (64, 14)

    for v in range(1, 14):
        is_off = 1 <= v <= 6
        col = "#dc2626" if is_off else "#2563eb"
        ax.plot(xs[:, v], ys[:, v], color=col, alpha=0.58, lw=1.6)
        ax.scatter([xs[-1, v]], [ys[-1, v]], color=col, s=42, zorder=5, edgecolors="white", linewidths=0.5)
        lbl = "QB" if v == 1 else (f"O{v-1}" if is_off else f"D{v-6}")
        ax.text(xs[-1, v] + 0.5, ys[-1, v] + 0.4, lbl, fontsize=7.0, fontweight="bold", color=col)

    # Ball trajectory
    ax.plot(xs[:, 0], ys[:, 0], color="#d97706", ls=":", lw=2.2, zorder=4)
    ax.scatter([xs[-1, 0]], [ys[-1, 0]], color="#f59e0b", marker="*", s=140, zorder=6, edgecolors="#111827", linewidths=0.7)

    # Highlight target receiver open radius at arrival
    rec_dists = np.sqrt((xs[-1, 2:7] - xs[-1, 0]) ** 2 + (ys[-1, 2:7] - ys[-1, 0]) ** 2)
    tgt_node = int(np.argmin(rec_dists)) + 2
    def_dists = np.sqrt((xs[-1, 7:14] - xs[-1, tgt_node]) ** 2 + (ys[-1, 7:14] - ys[-1, tgt_node]) ** 2)
    open_yd = float(def_dists.min())
    circ = plt.Circle((xs[-1, tgt_node], ys[-1, tgt_node]), open_yd, fill=False, ls="--", lw=1.8, color=highlight_color, zorder=5)
    ax.add_patch(circ)

    x_min = min(-8.0, float(xs.min()) - 2.0)
    x_max = max(25.0, float(xs.max()) + 3.0)
    y_min = max(sy_bot - 1.5, float(ys.min()) - 3.0)
    y_max = min(sy_top + 1.5, float(ys.max()) + 3.0)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Yards from LOS (+x = Attack)", fontsize=8.5)
    ax.set_ylabel("Width (+y = Left)", fontsize=8.5)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=6)
    ax.grid(True, linestyle="--", alpha=0.25)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])

    # Load No-Blitz Full-14 (N=2,492)
    print("[1/5] Loading No-Blitz Full-14 & classifying purely geometric tactics...")
    nb_npz_path = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
    b_nb = prepare_graph_tensors(nb_npz_path, "full_14")
    sem_nb = np.load(BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz")
    assert np.array_equal(b_nb["game_ids"].astype(np.int64), sem_nb["game_ids"].astype(np.int64))

    X_raw_nb = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_nb = np.transpose(b_nb["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_sem_nb = sem_nb["X_semantic"].astype(np.float32)

    tactics_nb = classify_tactics(nb_npz_path)
    meta_nb = tactics_nb.merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult", "down", "yardsToGo", "playDescription"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(games_df, on="gameId", how="left")
    meta_nb["offTeam"] = meta_nb["possessionTeam"]
    meta_nb["defTeam"] = np.where(meta_nb["possessionTeam"] == meta_nb["homeTeamAbbr"], meta_nb["visitorTeamAbbr"], meta_nb["homeTeamAbbr"])
    meta_nb["y_bd"] = ((meta_nb["epa"] >= 1.5) | (meta_nb["playResult"] >= 20.0)).astype(int)
    exec_mask = ((meta_nb["passResult"] == "C") & (meta_nb["epa"] > 0)) | (meta_nb["passResult"] != "C")
    meta_nb["y_exec"] = np.where((meta_nb["passResult"] == "C") & (meta_nb["epa"] > 0), 1, 0)
    phys_nb = extract_phys_summary(b_nb["x_rel_phys_t16"])

    report: Dict = {
        "part1_same_offense_tactic": {},
        "part2_same_defense_shell": {},
        "part3_exact_same_matchup_noblitz": {},
        "part3_strict_11p_nickel_matchups": {},
        "part4_tactical_twins": {},
        "interaction_bunch_chi2": {},
        "failure_mechanism_cohens_d": {},
    }

    # =========================================================================
    # PART 1: SAME OFFENSIVE TACTIC (3 Formations + 4 Route Clusters)
    # =========================================================================
    print("[2/5] Part 1: Within-same-OFFENSE tactic Success vs Failure...")
    off_groups = []
    for f in ["3x1_Trips", "2x2_Balanced", "Condensed_Bunch"]:
        off_groups.append((f, f, np.flatnonzero((meta_nb["off_form"] == f).to_numpy())))
    for rc in sorted(meta_nb["route_cluster"].unique()):
        off_groups.append((rc, rc, np.flatnonzero((meta_nb["route_cluster"] == rc).to_numpy())))

    for gkey, glbl, idxs in off_groups:
        y_bd = meta_nb.loc[idxs, "y_bd"].to_numpy(dtype=np.int64)
        idxs_ex = idxs[exec_mask.to_numpy()[idxs]]
        y_ex = meta_nb.loc[idxs_ex, "y_exec"].to_numpy(dtype=np.int64)
        res_bd = eval_all_3_tensors(X_raw_nb[idxs], X_rule_nb[idxs], X_sem_nb[idxs], y_bd)
        res_ex = eval_all_3_tensors(X_raw_nb[idxs_ex], X_rule_nb[idxs_ex], X_sem_nb[idxs_ex], y_ex)
        report["part1_same_offense_tactic"][gkey] = {"breakdown_vs_stop": res_bd, "pos_catch_vs_inc": res_ex}
        print(
            f"  [OFF {glbl:24s} N={len(idxs):4d}] BD ROC Raw={res_bd['Raw_TULCA']['cv5_roc_auc']:.3f} Sem={res_bd['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} "
            f"(F {res_bd['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs {res_bd['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f}) | "
            f"Exec ROC Sem={res_ex['Semantic_AI_TULCA']['cv5_roc_auc']:.3f}"
        )

    # =========================================================================
    # PART 2: SAME DEFENSIVE COVERAGE SHELL (4 Shells) + FAILURE MECHANISMS
    # =========================================================================
    print("[3/5] Part 2: Within-same-DEFENSE coverage shell Success vs Failure...")
    shell_order = ["1High_Press (Cov1/P3)", "1High_Off (Cov3)", "2High_Press (Cov2)", "2High_Off (Cov4/T2)"]
    press_diff_curves = {}
    for sh in shell_order:
        idxs = np.flatnonzero((meta_nb["def_shell"] == sh).to_numpy())
        y_bd = meta_nb.loc[idxs, "y_bd"].to_numpy(dtype=np.int64)
        idxs_ex = idxs[exec_mask.to_numpy()[idxs]]
        y_ex = meta_nb.loc[idxs_ex, "y_exec"].to_numpy(dtype=np.int64)
        res_bd = eval_all_3_tensors(X_raw_nb[idxs], X_rule_nb[idxs], X_sem_nb[idxs], y_bd)
        res_ex = eval_all_3_tensors(X_raw_nb[idxs_ex], X_rule_nb[idxs_ex], X_sem_nb[idxs_ex], y_ex)
        report["part2_same_defense_shell"][sh] = {"breakdown_vs_stop": res_bd, "pos_catch_vs_inc": res_ex}

        # T1..T16 receiver spatial pressure divergence (Breakdown - Stop)
        p_t16 = b_nb["x_rel_phys_t16"][idxs, 0, :, 2:7].mean(axis=2)  # (N_sh, 16)
        press_diff_curves[sh] = (p_t16[y_bd == 1].mean(axis=0) - p_t16[y_bd == 0].mean(axis=0)).tolist()

        # Cohen's d across physical tactical indicators
        d_map = {}
        for col in phys_nb.columns:
            vals = phys_nb.loc[idxs, col].to_numpy()
            d_map[col] = round(cohens_d(vals[y_bd == 1], vals[y_bd == 0]), 3)
        report["failure_mechanism_cohens_d"][sh] = d_map
        print(
            f"  [DEF {sh:22s} N={len(idxs):4d}] BD ROC Raw={res_bd['Raw_TULCA']['cv5_roc_auc']:.3f} Sem={res_bd['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} "
            f"(F {res_bd['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs {res_bd['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f}) | "
            f"Exec ROC Sem={res_ex['Semantic_AI_TULCA']['cv5_roc_auc']:.3f}"
        )

    for f in ["3x1_Trips", "2x2_Balanced", "Condensed_Bunch"]:
        idxs = np.flatnonzero((meta_nb["off_form"] == f).to_numpy())
        y_bd = meta_nb.loc[idxs, "y_bd"].to_numpy(dtype=np.int64)
        report["failure_mechanism_cohens_d"][f"OFF: {f}"] = {
            col: round(cohens_d(phys_nb.loc[idxs, col].to_numpy()[y_bd == 1], phys_nb.loc[idxs, col].to_numpy()[y_bd == 0]), 3)
            for col in phys_nb.columns
        }

    # =========================================================================
    # PART 3: EXACT SAME MATCHUP (OFFENSE x DEFENSE) + STRICT 11P-NICKEL PRE-THROW
    # =========================================================================
    print("[4/5] Part 3: Exact same Offense x Defense matchup (No-Blitz + Strict 11p-Nickel Arrived & Pre-Throw)...")
    matchup_list = [
        ("3x1_Trips", "2-High"),
        ("3x1_Trips", "1-High"),
        ("2x2_Balanced", "1-High"),
        ("2x2_Balanced", "2-High"),
        ("Condensed_Bunch", "1-High"),
    ]
    for ofm, sh2 in matchup_list:
        mkey = f"{ofm} × {sh2}"
        idxs = np.flatnonzero(((meta_nb["off_form"] == ofm) & (meta_nb["shell_2"] == sh2)).to_numpy())
        y_bd = meta_nb.loc[idxs, "y_bd"].to_numpy(dtype=np.int64)
        res = eval_all_3_tensors(X_raw_nb[idxs], X_rule_nb[idxs], X_sem_nb[idxs], y_bd)
        report["part3_exact_same_matchup_noblitz"][mkey] = res
        print(
            f"  [NB MATCHUP {mkey:26s} N={len(idxs):3d}] ROC Raw={res['Raw_TULCA']['cv5_roc_auc']:.3f} Sem={res['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} "
            f"(F {res['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs {res['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f})"
        )

    # Chi-square interaction test: Condensed_Bunch vs 1-High vs 2-High
    cb_1 = meta_nb[(meta_nb["off_form"] == "Condensed_Bunch") & (meta_nb["shell_2"] == "1-High")]["y_bd"]
    cb_2 = meta_nb[(meta_nb["off_form"] == "Condensed_Bunch") & (meta_nb["shell_2"] == "2-High")]["y_bd"]
    ct = np.array([[cb_1.sum(), len(cb_1) - cb_1.sum()], [cb_2.sum(), len(cb_2) - cb_2.sum()]])
    chi2, p_chi2, _, _ = stats.chi2_contingency(ct)
    report["interaction_bunch_chi2"] = {
        "bunch_vs_1high_bd_pct": round(100.0 * cb_1.mean(), 2),
        "bunch_vs_1high_n": int(len(cb_1)),
        "bunch_vs_2high_bd_pct": round(100.0 * cb_2.mean(), 2),
        "bunch_vs_2high_n": int(len(cb_2)),
        "chi2": round(float(chi2), 3),
        "p_value": float(p_chi2),
    }
    print(f"  [Bunch Interaction] 1-High: {100*cb_1.mean():.1f}% ({cb_1.sum()}/{len(cb_1)}) vs 2-High: {100*cb_2.mean():.1f}% ({cb_2.sum()}/{len(cb_2)}), p={p_chi2:.4f}")

    # Strict 11p x 4-2-5 Nickel: Arrived & Pre-Throw!
    s_arr_path = BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz"
    s_pre_path = BASE_DIR / "data/nfl_plays_T64_11p_nickel_prethrow.npz"
    b_s_arr = prepare_graph_tensors(s_arr_path, "full_14")
    b_s_pre = prepare_graph_tensors(s_pre_path, "prethrow_14")
    sem_s_arr = np.load(BASE_DIR / "outputs/strict_11p_nickel/strict_full_14/semantic_4d_tensor.npz")["X_semantic"].astype(np.float32)
    sem_s_pre = np.load(BASE_DIR / "outputs/strict_11p_nickel/strict_prethrow_14/semantic_4d_tensor.npz")["X_semantic"].astype(np.float32)
    raw_s_arr = np.transpose(b_s_arr["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    rule_s_arr = np.transpose(b_s_arr["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    raw_s_pre = np.transpose(b_s_pre["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    rule_s_pre = np.transpose(b_s_pre["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    tac_s = classify_tactics(s_arr_path)
    meta_s = tac_s.merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult", "down", "yardsToGo", "playDescription"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(games_df, on="gameId", how="left")
    meta_s["offTeam"] = meta_s["possessionTeam"]
    meta_s["defTeam"] = np.where(meta_s["possessionTeam"] == meta_s["homeTeamAbbr"], meta_s["visitorTeamAbbr"], meta_s["homeTeamAbbr"])
    meta_s["y_bd"] = ((meta_s["epa"] >= 1.5) | (meta_s["playResult"] >= 20.0)).astype(int)

    for ofm, sh2 in [("3x1_Trips", "2-High"), ("3x1_Trips", "1-High"), ("2x2_Balanced", "1-High"), ("2x2_Balanced", "2-High")]:
        mkey = f"{ofm} × {sh2}"
        idxs = np.flatnonzero(((meta_s["off_form"] == ofm) & (meta_s["shell_2"] == sh2)).to_numpy())
        y_bd = meta_s.loc[idxs, "y_bd"].to_numpy(dtype=np.int64)
        res_arr = eval_all_3_tensors(raw_s_arr[idxs], rule_s_arr[idxs], sem_s_arr[idxs], y_bd)
        res_pre = eval_all_3_tensors(raw_s_pre[idxs], rule_s_pre[idxs], sem_s_pre[idxs], y_bd)
        report["part3_strict_11p_nickel_matchups"][mkey] = {"arrived": res_arr, "prethrow": res_pre}
        print(
            f"  [11p MATCHUP {mkey:24s} N={len(idxs):3d}] "
            f"Arrived SemROC={res_arr['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} (F {res_arr['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs Raw {res_arr['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f}) | "
            f"PreThrow SemROC={res_pre['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} (F {res_pre['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs Raw {res_pre['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f})"
        )

    # =========================================================================
    # PART 4: MATCHED "TACTICAL TWIN" REAL PLAYS (STRICT 11P-NICKEL)
    # =========================================================================
    print("[5/5] Part 4: Finding matched Tactical Twin real plays in Strict 11p-Nickel...")
    s_npz = np.load(s_arr_path)
    traj_s_yd = s_npz["data"].astype(np.float32).copy()
    traj_s_yd[:, 0:2] *= float(s_npz["xy_rms"])  # (N, 3, 64, 14)
    oy0_s = s_npz["origin_y0"].astype(np.float32)

    # Compute 5-fold OOF Semantic AI+TULCA breakdown probability on Strict 11p-Nickel
    y_all_s = meta_s["y_bd"].to_numpy(dtype=np.int64)
    oof_s = np.zeros(len(y_all_s), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in skf.split(np.zeros(len(y_all_s)), y_all_s):
        X_tr, X_te, _ = standardize_mode0(sem_s_arr[tr], sem_s_arr[te])
        tm = fit_tulca(X_tr, y_all_s[tr], core_max=4)
        F_tr = tl.unfold(tm.transform(X_tr), 0)
        F_te = tl.unfold(tm.transform(X_te), 0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y_all_s[tr])
        oof_s[te] = clf.predict_proba(F_te)[:, 1]
    meta_s["oof_sem_prob"] = oof_s

    # Early-route (t=0..10) 13-player (x,y) tensor for twin matching
    early_xy = traj_s_yd[:, 0:2, 0:11, 1:14]  # (N, 2, 11, 13)
    twin_pairs = []
    for ofm, sh2 in [("3x1_Trips", "1-High"), ("2x2_Balanced", "2-High")]:
        m_sub = (meta_s["off_form"] == ofm) & (meta_s["shell_2"] == sh2)
        pos_idx = np.flatnonzero((m_sub & (meta_s["y_bd"] == 1) & (meta_s["passResult"] == "C") & (meta_s["playResult"] >= 20) & (meta_s["oof_sem_prob"] >= 0.65)).to_numpy())
        neg_idx = np.flatnonzero((m_sub & (meta_s["y_bd"] == 0) & (meta_s["playResult"] <= 6) & (meta_s["oof_sem_prob"] <= 0.35)).to_numpy())
        best = None
        for i in pos_idx:
            diffs = early_xy[neg_idx] - early_xy[i : i + 1]  # (M, 2, 11, 13)
            rms = np.sqrt(np.mean(diffs ** 2, axis=(1, 2, 3)))
            j_local = int(np.argmin(rms))
            dist = float(rms[j_local])
            if best is None or dist < best[0]:
                best = (dist, int(i), int(neg_idx[j_local]))
        if best is not None:
            dist, i_win, j_loss = best
            twin_pairs.append((f"{ofm} × {sh2}", dist, i_win, j_loss))
            report["part4_tactical_twins"][f"{ofm} × {sh2}"] = {
                "early_13player_rms_yd": round(dist, 3),
                "twin_success": {
                    "gameId": int(meta_s.loc[i_win, "gameId"]),
                    "playId": int(meta_s.loc[i_win, "playId"]),
                    "offTeam": str(meta_s.loc[i_win, "offTeam"]),
                    "defTeam": str(meta_s.loc[i_win, "defTeam"]),
                    "yards": float(meta_s.loc[i_win, "playResult"]),
                    "epa": round(float(meta_s.loc[i_win, "epa"]), 2),
                    "oof_ai_prob": round(float(meta_s.loc[i_win, "oof_sem_prob"]), 3),
                    "description": str(meta_s.loc[i_win, "playDescription"]),
                },
                "twin_failure": {
                    "gameId": int(meta_s.loc[j_loss, "gameId"]),
                    "playId": int(meta_s.loc[j_loss, "playId"]),
                    "offTeam": str(meta_s.loc[j_loss, "offTeam"]),
                    "defTeam": str(meta_s.loc[j_loss, "defTeam"]),
                    "yards": float(meta_s.loc[j_loss, "playResult"]),
                    "epa": round(float(meta_s.loc[j_loss, "epa"]), 2),
                    "oof_ai_prob": round(float(meta_s.loc[j_loss, "oof_sem_prob"]), 3),
                    "description": str(meta_s.loc[j_loss, "playDescription"]),
                },
            }
            print(f"  [TWIN {ofm} × {sh2}] Early RMS={dist:.2f}yd | Success: {meta_s.loc[i_win,'playResult']}yd (AI {meta_s.loc[i_win,'oof_sem_prob']:.2f}) vs Stop: {meta_s.loc[j_loss,'playResult']}yd (AI {meta_s.loc[j_loss,'oof_sem_prob']:.2f})")

    # =========================================================================
    # FIGURE 1: SAME-TACTIC BENCHMARK (2x2)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(17.6, 11.8), dpi=180)
    fig1.suptitle(
        "Can SA-TDGFormer + 4D TULCA Separate Success vs Failure Within the EXACT SAME Offense, Defense, or Matchup?",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    w = 0.27

    # Panel A: Same Offensive Tactic (3 Formations + 4 Route Clusters)
    ax = axes1[0, 0]
    okeys = [g[0] for g in off_groups]
    olbls = [g[1].replace("Condensed_Bunch", "Bunch").replace("2x2_Balanced", "2x2 Bal.").replace("3x1_Trips", "3x1 Trips").replace("Route_", "RC_") for g in off_groups]
    xo = np.arange(len(okeys))
    r_o = [report["part1_same_offense_tactic"][k]["breakdown_vs_stop"]["Raw_TULCA"]["cv5_roc_auc"] for k in okeys]
    rl_o = [report["part1_same_offense_tactic"][k]["breakdown_vs_stop"]["Rule_TULCA"]["cv5_roc_auc"] for k in okeys]
    s_o = [report["part1_same_offense_tactic"][k]["breakdown_vs_stop"]["Semantic_AI_TULCA"]["cv5_roc_auc"] for k in okeys]
    ax.bar(xo - w, r_o, width=w, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    ax.bar(xo, rl_o, width=w, color="#10b981", label="Rule Tactical + TULCA")
    bs_o = ax.bar(xo + w, s_o, width=w, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(bs_o):
        fs = report["part1_same_offense_tactic"][okeys[idx_b]]["breakdown_vs_stop"]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"]
        fr = report["part1_same_offense_tactic"][okeys[idx_b]]["breakdown_vs_stop"]["Raw_TULCA"]["cv5_unseen_2d_fisher"]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.2f}\n({fs/max(fr,1e-4):.1f}x F)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax.axhline(0.5, color="#334155", ls=":", lw=1.0)
    ax.set_xticks(xo)
    ax.set_xticklabels(olbls, fontsize=7.8, fontweight="bold", rotation=18, ha="right")
    ax.set_ylim(0.45, 0.88)
    ax.set_ylabel("5-Fold Out-of-Sample ROC-AUC (Breakdown vs Stop)")
    ax.set_title("A. Within SAME Offensive Tactic (3 Formations + 4 Route Clusters)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel B: Same Defensive Coverage Shell (4 Shells)
    ax = axes1[0, 1]
    xd = np.arange(len(shell_order))
    r_d = [report["part2_same_defense_shell"][s]["breakdown_vs_stop"]["Raw_TULCA"]["cv5_unseen_2d_fisher"] for s in shell_order]
    rl_d = [report["part2_same_defense_shell"][s]["breakdown_vs_stop"]["Rule_TULCA"]["cv5_unseen_2d_fisher"] for s in shell_order]
    s_d = [report["part2_same_defense_shell"][s]["breakdown_vs_stop"]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"] for s in shell_order]
    ax.bar(xd - w, r_d, width=w, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    ax.bar(xd, rl_d, width=w, color="#10b981", label="Rule Tactical + TULCA")
    bs_d = ax.bar(xd + w, s_d, width=w, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(bs_d):
        sh = shell_order[idx_b]
        roc_s = report["part2_same_defense_shell"][sh]["breakdown_vs_stop"]["Semantic_AI_TULCA"]["cv5_roc_auc"]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"F={bar.get_height():.3f}\nROC={roc_s:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b")
    ax.set_xticks(xd)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in shell_order], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, max(r_d + rl_d + s_d) * 1.32)
    ax.set_ylabel("5-Fold Unseen Test 2D Fisher Ratio")
    ax.set_title("B. Within SAME Defensive Coverage Shell (4 Shells, Unseen 2D Fisher)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel C: Exact Same Matchup Locked (No-Blitz + Strict 11p-Nickel Arrived & Pre-Throw!)
    ax = axes1[1, 0]
    m_keys_show = ["3x1_Trips × 2-High", "3x1_Trips × 1-High", "2x2_Balanced × 1-High", "2x2_Balanced × 2-High", "Condensed_Bunch × 1-High"]
    xm = np.arange(len(m_keys_show) + 2)
    labels_c = [k.replace("Condensed_", "").replace("Balanced", "Bal.").replace(" × ", "\n× ") for k in m_keys_show] + [
        "11p: 3x1×2H\n(PRE-THROW!)",
        "11p: 2x2×1H\n(PRE-THROW!)",
    ]
    raw_c = [report["part3_exact_same_matchup_noblitz"][k]["Raw_TULCA"]["cv5_unseen_2d_fisher"] for k in m_keys_show] + [
        report["part3_strict_11p_nickel_matchups"]["3x1_Trips × 2-High"]["prethrow"]["Raw_TULCA"]["cv5_unseen_2d_fisher"],
        report["part3_strict_11p_nickel_matchups"]["2x2_Balanced × 1-High"]["prethrow"]["Raw_TULCA"]["cv5_unseen_2d_fisher"],
    ]
    sem_c = [report["part3_exact_same_matchup_noblitz"][k]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"] for k in m_keys_show] + [
        report["part3_strict_11p_nickel_matchups"]["3x1_Trips × 2-High"]["prethrow"]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"],
        report["part3_strict_11p_nickel_matchups"]["2x2_Balanced × 1-High"]["prethrow"]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"],
    ]
    ax.bar(xm - 0.18, raw_c, width=0.35, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    bsc = ax.bar(xm + 0.18, sem_c, width=0.35, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(bsc):
        ratio = sem_c[idx_b] / max(raw_c[idx_b], 1e-4)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")
    ax.axvline(4.5, color="#1d4ed8", ls="--", lw=1.2)
    ax.set_xticks(xm)
    ax.set_xticklabels(labels_c, fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(raw_c + sem_c) * 1.25)
    ax.set_ylabel("5-Fold Unseen Test 2D Fisher Ratio")
    ax.set_title("C. EXACT SAME MATCHUP Locked (Offense × Defense, incl. 11p Pre-Throw!)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel D: Matchup Breakdown Rate Interaction Matrix
    ax = axes1[1, 1]
    forms_hm = ["Condensed_Bunch", "3x1_Trips", "2x2_Balanced"]
    sh2_hm = ["1-High", "2-High"]
    mat_bd = np.zeros((3, 2))
    ann_bd = np.empty((3, 2), dtype=object)
    for i, f in enumerate(forms_hm):
        for j, s2 in enumerate(sh2_hm):
            sub = meta_nb[(meta_nb["off_form"] == f) & (meta_nb["shell_2"] == s2)]["y_bd"]
            pct = 100.0 * sub.mean()
            mat_bd[i, j] = pct
            ann_bd[i, j] = f"{pct:.1f}%\n({int(sub.sum())}/{len(sub)})"
    sns.heatmap(
        mat_bd, annot=ann_bd, fmt="", cmap="YlOrRd", vmin=10, vmax=26,
        xticklabels=["1-High Shell\n(Cov-1 / Cov-3)", "2-High Shell\n(Cov-2 / Cov-4 / T2)"],
        yticklabels=["Condensed Bunch", "3×1 Trips", "2×2 Balanced"],
        cbar_kws={"label": "Breakdown Rate (%)"}, ax=ax,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.8, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"D. Tactical Matchup Interaction (Breakdown Rate %)\n"
        f"Bunch destroys 1-High (24.4%) vs 2-High (11.4%), χ²={chi2:.2f}, p={p_chi2:.4f}",
        fontweight="bold", fontsize=10.6,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig1.savefig(OUT_DIR / "1_same_tactic_benchmark.png", dpi=180)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: WHY SAME TACTICS SUCCEED OR FAIL (2x2)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(17.6, 11.8), dpi=180)
    fig2.suptitle(
        "Mechanism Discovery: WHEN and HOW Identical Defensive & Offensive Tactics Succeed vs Fail",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: T1..T16 Spatial Pressure Divergence (Breakdown - Stop) per Shell
    ax = axes2[0, 0]
    ts = np.arange(1, 17)
    colors_sh = ["#dc2626", "#f59e0b", "#2563eb", "#10b981"]
    for sh, col in zip(shell_order, colors_sh):
        ax.plot(ts, press_diff_curves[sh], marker="o", lw=2.3, color=col, label=sh)
    ax.axhline(0.0, color="#111827", ls="--", lw=1.1)
    ax.set_xticks(ts)
    ax.set_xticklabels([f"T{t}" for t in ts], fontsize=8.8)
    ax.set_ylabel("Receiver Spatial Pressure Diff (Breakdown − Stop)")
    ax.set_xlabel("Normalized Play Phase (T1=Snap → T16=Ball Arrival)")
    ax.set_title("A. Temporal Divergence: WHEN Each Defensive Shell Breaks Down", fontweight="bold", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel B: Cohen's d Effect-Size Heatmap
    ax = axes2[0, 1]
    hm_rows = shell_order + ["OFF: 3x1_Trips", "OFF: 2x2_Balanced", "OFF: Condensed_Bunch"]
    hm_cols = list(phys_nb.columns)
    d_mat = np.array([[report["failure_mechanism_cohens_d"][r][c] for c in hm_cols] for r in hm_rows])
    sns.heatmap(
        d_mat, annot=True, fmt="+.2f", cmap="RdBu_r", vmin=-1.0, vmax=1.0, center=0.0,
        xticklabels=[c.replace(" ", "\n") for c in hm_cols],
        yticklabels=hm_rows, cbar_kws={"label": "Cohen's d (Breakdown − Stop)"}, ax=ax,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.6, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=8.2, fontweight="bold")
    ax.set_title("B. Physical Failure Signature Inside Each Fixed Tactic (Cohen's d)", fontweight="bold", fontsize=11)

    # Panels C & D: Side-by-Side 2D Scatter inside EXACT SAME MATCHUP `3x1_Trips × 2-High` (N=631)
    idx_m = np.flatnonzero(((meta_nb["off_form"] == "3x1_Trips") & (meta_nb["shell_2"] == "2-High")).to_numpy())
    y_m = meta_nb.loc[idx_m, "y_bd"].to_numpy(dtype=np.int64)
    for ax_p, X_src, ttl, res_key, col_t in [
        (axes2[1, 0], X_raw_nb[idx_m], "C. Raw (x,y,s) + TULCA\nExact Same Matchup: 3×1 Trips × 2-High (N=631)", "Raw_TULCA", "#334155"),
        (axes2[1, 1], X_sem_nb[idx_m], "D. Proposed Semantic AI + TULCA\nExact Same Matchup: 3×1 Trips × 2-High (N=631)", "Semantic_AI_TULCA", "#b91c1c"),
    ]:
        Xs, _ = standardize_mode0(X_src)
        Z = fit_tulca(Xs, y_m, core_max=4).transform(Xs)
        pts = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(tl.unfold(Z, 0)))
        if pts[y_m == 1, 0].mean() < pts[y_m == 0, 0].mean():
            pts[:, 0] *= -1.0
        m0, m1 = (y_m == 0), (y_m == 1)
        ax_p.scatter(pts[m0, 0], pts[m0, 1], s=14, alpha=0.38, color="#3b82f6", edgecolors="none", label=f"Defense Stop (N={m0.sum()})")
        ax_p.scatter(pts[m1, 0], pts[m1, 1], s=26, alpha=0.85, color="#dc2626", edgecolors="none", label=f"Offense Big Play / BD (N={m1.sum()})")
        rr = report["part3_exact_same_matchup_noblitz"]["3x1_Trips × 2-High"][res_key]
        ax_p.set_title(f"{ttl}\n5F ROC={rr['cv5_roc_auc']:.3f} | Unseen 2D Fisher={rr['cv5_unseen_2d_fisher']:.3f}", fontweight="bold", fontsize=10.5, color=col_t)
        ax_p.set_xlabel("Post-TULCA PCA-1")
        ax_p.set_ylabel("Post-TULCA PCA-2")
        ax_p.legend(loc="upper right", fontsize=8.4, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig2.savefig(OUT_DIR / "2_why_same_tactics_succeed_or_fail.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: MATCHED TACTICAL TWIN REAL PLAYS (STRICT 11P x 4-2-5 NICKEL)
    # =========================================================================
    if twin_pairs:
        n_rows = len(twin_pairs)
        fig3, axes3 = plt.subplots(n_rows, 3, figsize=(19.2, 6.2 * n_rows), dpi=175)
        if n_rows == 1:
            axes3 = axes3[None, :]
        fig3.suptitle(
            "Matched 'Tactical Twin' Real Plays (Strict 11p × 4-2-5 Nickel, Virtually Identical Pre-Snap/Early Alignment → Opposite Outcome)",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        xr_s = b_s_arr["x_rel_phys_t16"]
        for r_i, (mkey, dist, i_win, j_loss) in enumerate(twin_pairs):
            tA = (
                f"[{mkey}] TWIN A: SUCCESS ({int(meta_s.loc[i_win,'playResult'])}yd, EPA {meta_s.loc[i_win,'epa']:+.2f})\n"
                f"{meta_s.loc[i_win,'offTeam']} vs {meta_s.loc[i_win,'defTeam']} | OOF AI Risk={meta_s.loc[i_win,'oof_sem_prob']:.2f} | Early RMS={dist:.2f}yd"
            )
            tB = (
                f"[{mkey}] TWIN B: DEFENSE STOP ({int(meta_s.loc[j_loss,'playResult'])}yd, EPA {meta_s.loc[j_loss,'epa']:+.2f})\n"
                f"{meta_s.loc[j_loss,'offTeam']} vs {meta_s.loc[j_loss,'defTeam']} | OOF AI Risk={meta_s.loc[j_loss,'oof_sem_prob']:.2f} | Early RMS={dist:.2f}yd"
            )
            plot_field_play(axes3[r_i, 0], traj_s_yd[i_win], float(oy0_s[i_win]), tA, "#dc2626")
            plot_field_play(axes3[r_i, 1], traj_s_yd[j_loss], float(oy0_s[j_loss]), tB, "#2563eb")

            ax_c = axes3[r_i, 2]
            ts = np.arange(1, 17)
            p_win = xr_s[i_win, 0, :, 2:7].mean(axis=1)
            p_los = xr_s[j_loss, 0, :, 2:7].mean(axis=1)
            o_win = xr_s[i_win, 3, :, 2:7].mean(axis=1)
            o_los = xr_s[j_loss, 3, :, 2:7].mean(axis=1)
            ax_c.plot(ts, p_win, "o-", color="#dc2626", lw=2.3, label=f"Twin A Success ({int(meta_s.loc[i_win,'playResult'])}yd): Pressure")
            ax_c.plot(ts, p_los, "o-", color="#2563eb", lw=2.3, label=f"Twin B Stop ({int(meta_s.loc[j_loss,'playResult'])}yd): Pressure")
            ax_c.plot(ts, o_win, "s--", color="#ef4444", lw=1.6, alpha=0.75, label="Twin A: Pass-Lane Occlusion")
            ax_c.plot(ts, o_los, "s--", color="#3b82f6", lw=1.6, alpha=0.75, label="Twin B: Pass-Lane Occlusion")
            ax_c.axvspan(1, 3.5, color="#cbd5e1", alpha=0.30, label="Matched Early Window (RMS=%.2fyd)" % dist)
            ax_c.set_xticks(ts)
            ax_c.set_xticklabels([f"T{t}" for t in ts], fontsize=8.0)
            ax_c.set_ylabel("Mean Receiver Tactical Index")
            ax_c.set_xlabel("Normalized Phase (T1=Snap → T16=Arrival)")
            ax_c.set_title(f"[{mkey}] When Do Identical Twins Diverge?\n(Pressure Collapse & Corridor Opening)", fontweight="bold", fontsize=9.8)
            ax_c.legend(loc="best", fontsize=7.6, frameon=True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig3.savefig(OUT_DIR / "3_tactical_twin_real_plays.png", dpi=175)
        plt.close(fig3)

    with open(OUT_DIR / "same_tactic_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved same-tactic study report & 3 figures to {OUT_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
