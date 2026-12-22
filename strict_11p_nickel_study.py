"""
Strict Personnel-Controlled Validity & Discovery Study (`strict_11p_nickel_study.py`):

Locks every tactical variable to eliminate all personnel & blitz confounding:
  - Formation        : `SHOTGUN` + `TRADITIONAL` dropback (Open-Field, No Red Zone, No Sacks/Penalties, No Quick-Short)
  - Pass Rush        : Strictly No-Blitz (`numberOfPassRushers <= 4`)
  - Offense Personnel: Strictly `11 Personnel` (`1 RB, 1 TE, 3 WR`)
  - Defense Personnel: Strictly `Nickel 4-2-5` (`4 DL, 2 LB, 5 DB`)
  -> Exact homogeneous population: `N = 1,602` plays (every play has identical role composition!).

Investigates TWO core scientific questions:
  1. VALIDITY (妥当性):
     - Do canonical spatial slots (Off_1..5, Def_1..7) map cleanly to true NFL positions (WR/TE/RB, CB/LB/S)?
     - Does Semantic SA-TDGFormer + 4D TULCA outperform Raw & Flattened baselines out-of-sample (5-Fold CV)
       and extract true coverage mechanics rather than geometric distance?
     - Case-by-case trajectory & play-description verification:
         * Top TULCA Breakdown hits (true coverage busts)
         * Low TULCA Normal stops (tight coverage holds)
         * Crucial Validity Test — "Hidden Breakdowns / Near-Misses": Plays where `is_breakdown == 0`
           (incomplete pass, 0 yards) YET Semantic AI + TULCA assigns a high breakdown score!
           Checking real separation in yards & NFL play descriptions (`overthrown`, `dropped`, `incomplete deep`)
           verifies whether the model detects true coverage separation independent of catch outcome!
  2. NOVEL DISCOVERIES (新たな発見):
     - Even when 100% of plays share the exact same `11 Personnel vs 4-2-5 Nickel` & `No-Blitz` setup
       (eliminating Dime%, Nickel%, 11-Pers%, and Blitz% differences completely!), do NFL teams still exhibit
       statistically significant tactical process differences while outcomes remain equal?
     - Inside (`WR_slot/TE/RB vs 2LB+Nickel+2S`) vs Outside (`2 Outside WR vs 2 Outside CB`) vulnerability
       in pure 11-vs-Nickel football, plus Pre-Throw (`pass_forward`) early warning signals.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorly as tl
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from noblitz_comprehensive_experiments import (
    prepare_graph_tensors,
    train_ssl_and_evaluate,
)
from preprocess import FIELD_LENGTH, FIELD_WIDTH
from tulca_analysis import compute_fisher_ratio_2d, evaluate_tulca_cv, project_core_to_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/strict_11p_nickel"


def step_build_data() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    arr_nb = np.load(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz")
    pre_nb = np.load(BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz")
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")

    meta = pd.DataFrame({"gameId": arr_nb["game_ids"], "playId": arr_nb["play_ids"]}).merge(
        plays_df[["gameId", "playId", "personnelO", "personnelD", "epa", "playResult", "passResult"]],
        on=["gameId", "playId"],
        how="left",
    )
    keep_mask = (meta["personnelO"] == "1 RB, 1 TE, 3 WR") & (meta["personnelD"] == "4 DL, 2 LB, 5 DB")
    keep_idx = np.flatnonzero(keep_mask.to_numpy())
    gids = arr_nb["game_ids"][keep_idx]
    pids = arr_nb["play_ids"][keep_idx]
    print(f"[11p_nickel] Filtered No-Blitz 2492 -> Strict 11-Pers vs Nickel (4-2-5): N={len(gids)} plays")

    for name, src_npz, out_name in [
        ("arrived", arr_nb, "nfl_plays_T64_11p_nickel_arrived.npz"),
        ("prethrow", pre_nb, "nfl_plays_T64_11p_nickel_prethrow.npz"),
    ]:
        yards = src_npz["data"][keep_idx].astype(np.float32).copy()
        yards[:, 0:2] *= float(src_npz["xy_rms"])
        yards[:, 2] = yards[:, 2] * float(src_npz["s_std"]) + float(src_npz["s_mean"])

        xy_rms = float(np.sqrt(np.mean(yards[:, 0:2] ** 2)))
        s_mean = float(np.mean(yards[:, 2]))
        s_std = float(np.std(yards[:, 2]))

        norm = yards.copy()
        norm[:, 0:2] /= xy_rms + 1e-6
        norm[:, 2] = (norm[:, 2] - s_mean) / (s_std + 1e-6)

        out_p = BASE_DIR / "data" / out_name
        np.savez_compressed(
            out_p,
            data=norm,
            game_ids=gids,
            play_ids=pids,
            orig_lengths=src_npz["orig_lengths"][keep_idx],
            snap_frames=src_npz["snap_frames"][keep_idx],
            origin_x0=src_npz["origin_x0"][keep_idx],
            origin_y0=src_npz["origin_y0"][keep_idx],
            xy_rms=np.float32(xy_rms),
            s_mean=np.float32(s_mean),
            s_std=np.float32(s_std),
        )
        print(f"  Saved {name}: {norm.shape} (xy_rms={xy_rms:.3f}) -> {out_p}")

    # Verify exact true NFL position (`WR, TE, RB, CB, SS, FS, ILB, MLB, OLB`) assigned to each canonical node 1..13!
    target_keys = {(int(g), int(p)) for g, p in zip(gids, pids)}
    snap_rows: Dict[Tuple[int, int], list] = defaultdict(list)
    src_csv = DATA_DIR / "tracking_openfield_developing_pass.csv"

    with src_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = (int(row["gameId"]), int(row["playId"]))
            if k in target_keys and row["event"] == "ball_snap":
                snap_rows[k].append(
                    (
                        float(row["x"]),
                        float(row["y"]),
                        row["nflId"],
                        row["position"],
                        row["team"],
                        row["playDirection"],
                        row["displayName"],
                    )
                )

    slot_pos_counts = {v: Counter() for v in range(1, 14)}
    for k in sorted(target_keys):
        rlist = snap_rows[k]
        if not rlist:
            continue
        dedup = {}
        for x, y, nid, pos, tm, pdir, dname in rlist:
            if pdir == "left":
                x = FIELD_LENGTH - x
                y = FIELD_WIDTH - y
            eid = "football" if tm == "football" else nid
            dedup[eid] = (x, y, pos, tm, dname)
        if "football" not in dedup or len(dedup) != 14:
            continue
        bx, by = dedup["football"][0], dedup["football"][1]
        teams = defaultdict(list)
        for eid, info in dedup.items():
            if eid != "football":
                teams[info[3]].append((eid, info[0] - bx, info[1] - by, info[2]))
        ts = list(teams.keys())
        off_l, def_l = (teams[ts[0]], teams[ts[1]]) if len(teams[ts[0]]) == 6 else (teams[ts[1]], teams[ts[0]])
        qbs = [item for item in off_l if item[3] == "QB"]
        qb = min(qbs if qbs else off_l, key=lambda it: it[1] ** 2 + it[2] ** 2)
        rem_off = sorted([it for it in off_l if it[0] != qb[0]], key=lambda it: (it[2], it[1]))
        rem_def = sorted(def_l, key=lambda it: (it[2], it[1]))

        slot_pos_counts[1][qb[3]] += 1
        for idx_o, it in enumerate(rem_off, start=2):
            slot_pos_counts[idx_o][it[3]] += 1
        for idx_d, it in enumerate(rem_def, start=7):
            slot_pos_counts[idx_d][it[3]] += 1

    slot_summary = {}
    slot_labels = [
        "1:QB",
        "2:Off_1(RightOut)",
        "3:Off_2(RightIn)",
        "4:Off_3(Middle)",
        "5:Off_4(LeftIn)",
        "6:Off_5(LeftOut)",
        "7:Def_1(RightOut)",
        "8:Def_2(RightIn)",
        "9:Def_3(MidRight)",
        "10:Def_4(Mid)",
        "11:Def_5(MidLeft)",
        "12:Def_6(LeftIn)",
        "13:Def_7(LeftOut)",
    ]
    print("\n[Validity Check 1] True NFL Position Composition of Each Canonical Node Slot:")
    for v_idx, slbl in zip(range(1, 14), slot_labels):
        tot = sum(slot_pos_counts[v_idx].values())
        top3 = [(p, round(c / max(1, tot) * 100, 1)) for p, c in slot_pos_counts[v_idx].most_common(4)]
        slot_summary[slbl] = top3
        print(f"  {slbl:20s}: {top3}")

    (OUT_DIR / "slot_position_validity.json").write_text(json.dumps(slot_summary, indent=2, ensure_ascii=False))
    print(f"[11p_nickel] Data & slot check completed in {time.time() - t0:.1f}s")


def step_train_one(exp_name: str, epochs: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    arr_npz = BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz"
    pre_npz = BASE_DIR / "data/nfl_plays_T64_11p_nickel_prethrow.npz"

    # Temporarily route output into OUT_DIR by overriding noblitz OUT_DIR
    import noblitz_comprehensive_experiments as nce
    nce.OUT_DIR = OUT_DIR

    if exp_name == "strict_full_14":
        b = prepare_graph_tensors(arr_npz, "full_14")
        train_ssl_and_evaluate("strict_full_14", b, plays_df, epochs=epochs, save_4d_tensor=True)
    elif exp_name == "strict_noball_13":
        b = prepare_graph_tensors(arr_npz, "players_only_13")
        train_ssl_and_evaluate("strict_noball_13", b, plays_df, epochs=epochs, save_4d_tensor=True)
    elif exp_name == "strict_prethrow_14":
        b = prepare_graph_tensors(pre_npz, "prethrow_14")
        train_ssl_and_evaluate("strict_prethrow_14", b, plays_df, epochs=epochs, save_4d_tensor=True)
    elif exp_name == "strict_outside_5":
        b = prepare_graph_tensors(arr_npz, "outside_5")
        train_ssl_and_evaluate("strict_outside_5", b, plays_df, epochs=epochs)
    elif exp_name == "strict_inside_9":
        b = prepare_graph_tensors(arr_npz, "inside_9")
        train_ssl_and_evaluate("strict_inside_9", b, plays_df, epochs=epochs)
    else:
        raise ValueError(exp_name)


def step_analyze_and_plot() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv")
    arr_npz = np.load(BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz")
    b_full = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz", "full_14")

    t_res = np.load(OUT_DIR / "strict_full_14/tulca_results.npz")
    X_sem = np.load(OUT_DIR / "strict_full_14/semantic_4d_tensor.npz")["X_semantic"].astype(np.float32)

    df = pd.DataFrame(
        {
            "row_idx": np.arange(len(b_full["game_ids"])),
            "gameId": b_full["game_ids"],
            "playId": b_full["play_ids"],
            "is_breakdown": t_res["y_breakdown"],
            "sem_tulca_x": t_res["pts_sem_disc"][:, 0],
            "sem_tulca_y": t_res["pts_sem_disc"][:, 1],
            "sem_contrastive_x": t_res["pts_sem_cont"][:, 0],
            "geom_tulca_x": t_res["pts_geom_disc"][:, 0],
        }
    ).merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult", "down", "yardsToGo", "playDescription"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(
        games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr"]],
        on="gameId",
        how="left",
    )
    df["offTeam"] = df["possessionTeam"]
    df["defTeam"] = np.where(df["possessionTeam"] == df["homeTeamAbbr"], df["visitorTeamAbbr"], df["homeTeamAbbr"])

    # Compute out-of-sample 5-Fold TULCA predicted breakdown probability for EVERY play (strict zero-leakage!)
    y = df["is_breakdown"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_sem_prob = np.zeros(len(df), dtype=np.float64)
    oof_raw_prob = np.zeros(len(df), dtype=np.float64)
    X_geom = np.transpose(b_full["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)

    for tr, te in skf.split(np.zeros(len(y)), y):
        for X_src, out_arr in [(X_sem, oof_sem_prob), (X_geom, oof_raw_prob)]:
            X_tr, X_te, _ = standardize_mode0(X_src[tr], X_src[te])
            gb = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
            tm = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb, gamma_b=gb)
            Z_tr = tm.fit_transform(X_tr, y[tr])
            Z_te = tm.transform(X_te)
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(tl.unfold(Z_tr, 0), y[tr])
            out_arr[te] = clf.predict_proba(tl.unfold(Z_te, 0))[:, 1]

    df["oof_sem_prob"] = oof_sem_prob
    df["oof_raw_prob"] = oof_raw_prob

    # Recover physical trajectories (yards) and target receiver cushion at arrival!
    xy_rms = float(arr_npz["xy_rms"])
    traj_yd = arr_npz["data"].astype(np.float32).copy()
    traj_yd[:, 0:2] *= xy_rms  # (N, 3, 64, 14)

    # For each play, identify the target receiver (offense skill player 2..6 closest to ball at arrival t=63)
    # and measure his true separation cushion (distance to nearest defender 7..13) at arrival & mid-route!
    ball_end = traj_yd[:, 0:2, -1, 0]       # (N, 2)
    rec_end = traj_yd[:, 0:2, -1, 2:7]      # (N, 2, 5)
    def_end = traj_yd[:, 0:2, -1, 7:14]     # (N, 2, 7)

    rec_to_ball = np.sqrt(((rec_end - ball_end[:, :, None]) ** 2).sum(axis=1))  # (N, 5)
    target_rec_offset = np.argmin(rec_to_ball, axis=1)  # 0..4 -> node 2..6
    target_rec_node = target_rec_offset + 2
    df["target_rec_ball_dist_yd"] = rec_to_ball[np.arange(len(df)), target_rec_offset]
    df["air_yards"] = ball_end[:, 0]

    target_xy_end = rec_end[np.arange(len(df)), :, target_rec_offset]  # (N, 2)
    target_def_dists = np.sqrt(((def_end - target_xy_end[:, :, None]) ** 2).sum(axis=1))  # (N, 7)
    df["target_separation_arrival_yd"] = target_def_dists.min(axis=1)

    # Mid-route (frame 36 / 64 ~ T10) target separation
    rec_mid = traj_yd[:, 0:2, 36, 2:7]
    def_mid = traj_yd[:, 0:2, 36, 7:14]
    target_xy_mid = rec_mid[np.arange(len(df)), :, target_rec_offset]
    df["target_separation_mid_yd"] = np.sqrt(((def_mid - target_xy_mid[:, :, None]) ** 2).sum(axis=1)).min(axis=1)

    xr = b_full["x_rel_phys_t16"]
    df["rec_press_early"] = xr[:, 0, 0:5, 2:7].mean(axis=(1, 2))
    df["rec_press_mid"] = xr[:, 0, 5:11, 2:7].mean(axis=(1, 2))
    df["rec_press_late"] = xr[:, 0, 11:16, 2:7].mean(axis=(1, 2))
    df["rec_press_drop"] = df["rec_press_late"] - df["rec_press_mid"]
    df["rec_cush_early_yd"] = xr[:, 1, 0:4, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_cush_late_yd"] = xr[:, 1, 11:16, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_occlusion"] = xr[:, 3, 6:15, 2:7].mean(axis=(1, 2))
    df["off_spacing_early_yd"] = xr[:, 7, 0:4, 2:7].mean(axis=(1, 2)) * 15.0

    # =========================================================================
    # VALIDITY TEST A: "Hidden Breakdowns" among INCOMPLETE passes (`passResult == 'I'`, 0 yards!)
    # If Semantic AI + TULCA truly measures coverage breakdown rather than yardage outcome:
    # Among incomplete passes (all 0 yards, all y=0!), plays with HIGH out-of-sample Semantic TULCA probability
    # MUST show significantly wider receiver separation (open receiver missed due to overthrow/drop)
    # and higher Mid->Late pressure drop than incomplete passes with LOW Semantic TULCA probability!
    # =========================================================================
    inc_df = df[df["passResult"] == "I"].copy()
    q_hi = inc_df["oof_sem_prob"].quantile(0.80)
    q_lo = inc_df["oof_sem_prob"].quantile(0.20)
    inc_hi = inc_df[inc_df["oof_sem_prob"] >= q_hi]
    inc_lo = inc_df[inc_df["oof_sem_prob"] <= q_lo]

    t_sep, p_sep = stats.ttest_ind(inc_hi["target_separation_arrival_yd"], inc_lo["target_separation_arrival_yd"], equal_var=False)
    t_occ, p_occ = stats.ttest_ind(inc_hi["rec_occlusion"], inc_lo["rec_occlusion"], equal_var=False)
    t_drp, p_drp = stats.ttest_ind(inc_hi["rec_press_drop"], inc_lo["rec_press_drop"], equal_var=False)

    hidden_bd_validity = {
        "num_incompletes": int(len(inc_df)),
        "top20pct_oof_prob_mean": round(float(inc_hi["oof_sem_prob"].mean()), 4),
        "bot20pct_oof_prob_mean": round(float(inc_lo["oof_sem_prob"].mean()), 4),
        "target_separation_arrival_yd_top20": round(float(inc_hi["target_separation_arrival_yd"].mean()), 3),
        "target_separation_arrival_yd_bot20": round(float(inc_lo["target_separation_arrival_yd"].mean()), 3),
        "target_separation_p_value": float(p_sep),
        "mean_late_cushion_yd_top20": round(float(inc_hi["rec_cush_late_yd"].mean()), 3),
        "mean_late_cushion_yd_bot20": round(float(inc_lo["rec_cush_late_yd"].mean()), 3),
        "pressure_drop_top20": round(float(inc_hi["rec_press_drop"].mean()), 4),
        "pressure_drop_bot20": round(float(inc_lo["rec_press_drop"].mean()), 4),
        "pressure_drop_p_value": float(p_drp),
        "pass_occlusion_top20": round(float(inc_hi["rec_occlusion"].mean()), 4),
        "pass_occlusion_bot20": round(float(inc_lo["rec_occlusion"].mean()), 4),
        "pass_occlusion_p_value": float(p_occ),
        "sample_hidden_breakdowns": inc_hi.sort_values("target_separation_arrival_yd", ascending=False)[
            ["gameId", "playId", "offTeam", "defTeam", "oof_sem_prob", "target_separation_arrival_yd", "air_yards", "playDescription"]
        ].head(8).to_dict(orient="records"),
    }

    # =========================================================================
    # DISCOVERY TEST B: Team Variance under 100% Identical Personnel (11-Pers vs 4-2-5 Nickel, No-Blitz!)
    # Zero Dime%, Zero Nickel%, Zero 11-Pers%, Zero Blitz% differences!
    # =========================================================================
    valid_offs = df["offTeam"].value_counts()[lambda s: s >= 25].index
    valid_defs = df["defTeam"].value_counts()[lambda s: s >= 25].index
    df_off_v = df[df["offTeam"].isin(valid_offs)]
    df_def_v = df[df["defTeam"].isin(valid_defs)]

    test_cols = [
        "off_spacing_early_yd",
        "rec_cush_early_yd",
        "rec_cush_late_yd",
        "rec_press_early",
        "rec_press_drop",
        "rec_occlusion",
        "target_separation_arrival_yd",
        "sem_contrastive_x",
        "sem_tulca_y",
        "sem_tulca_x",
        "geom_tulca_x",
        "is_breakdown",
        "epa",
    ]

    def _anova_dict(sub, gcol):
        res = {}
        for c in test_cols:
            gs = [g[c].dropna().to_numpy() for _, g in sub.groupby(gcol)]
            f_v, p_v = stats.f_oneway(*gs)
            kw_v, kw_p = stats.kruskal(*gs)
            ss_t = float(((sub[c] - sub[c].mean()) ** 2).sum())
            ss_b = float(sum(len(g) * ((g.mean() - sub[c].mean()) ** 2) for g in gs))
            res[c] = {
                "F": round(float(f_v), 3),
                "p_anova": float(p_v),
                "p_kruskal": float(kw_p),
                "eta2_pct": round(ss_b / (ss_t + 1e-12) * 100.0, 2),
            }
        return res

    off_anova_strict = _anova_dict(df_off_v, "offTeam")
    def_anova_strict = _anova_dict(df_def_v, "defTeam")

    # Man vs Soft-Zone scheme TULCA separation inside 100% identical 4-2-5 Nickel No-Blitz!
    scheme_mask = df["defTeam"].isin(["NE", "DEN", "KC", "IND", "LAC", "PHI"]).to_numpy()
    y_scheme = df.loc[scheme_mask, "defTeam"].isin(["NE", "DEN", "KC"]).astype(np.int64).to_numpy()
    scheme_check = {}
    if (y_scheme == 1).sum() >= 15 and (y_scheme == 0).sum() >= 15:
        scheme_check = {
            "n_plays": int(scheme_mask.sum()),
            "n_man": int((y_scheme == 1).sum()),
            "n_zone": int((y_scheme == 0).sum()),
            "Raw_TULCA": evaluate_tulca_cv(X_geom[scheme_mask], y_scheme, n_components=(3, 3, 3)),
            "Semantic_AI_TULCA": evaluate_tulca_cv(X_sem[scheme_mask], y_scheme, n_components=(3, 3, 3)),
        }

    # Load all 5 trained strict model reports
    model_ids = ["strict_full_14", "strict_noball_13", "strict_prethrow_14", "strict_inside_9", "strict_outside_5"]
    model_reps = {m: json.loads((OUT_DIR / m / "report.json").read_text()) for m in model_ids}
    slot_validity = json.loads((OUT_DIR / "slot_position_validity.json").read_text())

    # =========================================================================
    # FIGURE 1: Validity Verification (Slot Position Mapping + 5-Model CV + Hidden Breakdown Proof)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(17, 12.5), dpi=200)
    fig1.suptitle(
        "Strict 11-Personnel vs 4-2-5 Nickel No-Blitz (N = 1,602): Methodological & Tactical Validity Proof",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: True NFL Position Alignment Purity across Canonical Slots
    slot_keys = list(slot_validity.keys())
    pos_groups = ["QB", "WR", "TE", "RB", "CB", "S (FS/SS)", "LB (ILB/MLB/OLB)"]
    mat_pos = np.zeros((len(slot_keys), len(pos_groups)))
    # Recompute exact percentages from slot_validity top entries
    for si, sk in enumerate(slot_keys):
        for p_str, pct in slot_validity[sk]:
            if p_str == "QB":
                mat_pos[si, 0] += pct
            elif p_str == "WR":
                mat_pos[si, 1] += pct
            elif p_str == "TE":
                mat_pos[si, 2] += pct
            elif p_str in ("RB", "FB", "HB"):
                mat_pos[si, 3] += pct
            elif p_str in ("CB", "DB"):
                mat_pos[si, 4] += pct
            elif p_str in ("FS", "SS", "S"):
                mat_pos[si, 5] += pct
            elif "LB" in p_str:
                mat_pos[si, 6] += pct
    sns.heatmap(
        mat_pos,
        ax=axes1[0, 0],
        cmap="Blues",
        annot=True,
        fmt=".1f",
        yticklabels=slot_keys,
        xticklabels=pos_groups,
        cbar_kws={"label": "Assignment Share (%)"},
    )
    axes1[0, 0].set_title("A. Canonical Node Slot → True NFL Position Validity (%)", fontsize=11.5, fontweight="bold")

    # Panel B: 5-Fold Out-of-Sample 2D Fisher Separation across Strict Models
    m_labels = ["Full 14\n(Arrived)", "No-Ball 13\n(Players Only)", "Pre-Throw 14\n(Snap→Throw)", "Inside 9\n(Slot/LB/S)", "Outside 5\n(Out WR vs CB)"]
    xb = np.arange(len(model_ids))
    w = 0.26
    for idx_m, (m_key, m_col) in enumerate([
        ("Raw (x,y,s) + TULCA", "#8C969E"),
        ("Rule Tactical + TULCA", "#55A868"),
        ("Semantic AI(32d) + TULCA", "#D62728"),
    ]):
        vals = [model_reps[mid]["breakdown_cv5"][m_key]["fisher_2d_mean"] for mid in model_ids]
        bars = axes1[0, 1].bar(xb + (idx_m - 1) * w, vals, width=w, color=m_col, alpha=0.9, label=m_key)
        for b, v in zip(bars, vals):
            axes1[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes1[0, 1].set_xticks(xb)
    axes1[0, 1].set_xticklabels(m_labels, fontsize=9.0, fontweight="bold")
    axes1[0, 1].set_ylim(0, max(model_reps[mid]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["fisher_2d_mean"] for mid in model_ids) * 1.25)
    axes1[0, 1].set_title("B. Unseen 5-Fold 2D Fisher Separation (11-Pers vs Nickel, N=1,602)", fontsize=11.5, fontweight="bold")
    axes1[0, 1].legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel C: Physical Tactical Correlations r (Full 14 vs No-Ball 13 vs Pre-Throw 14)
    ckeys = ["pass_lane_occlusion", "spatial_pressure", "nearest_opp_cushion", "opp_closing_speed", "dist_from_qb", "teammate_spacing"]
    clbls = ["Pass Occlusion", "Spatial Pressure", "Enemy Cushion", "Closing Speed", "Dist from QB", "Team Spacing"]
    yc = np.arange(len(ckeys))
    for ic, (mid, mlbl, col) in enumerate([
        ("strict_full_14", "Full 14 (Arrived)", "#D62728"),
        ("strict_noball_13", "No-Ball 13 (Players)", "#1F77B4"),
        ("strict_prethrow_14", "Pre-Throw (Snap→Throw)", "#2CA02C"),
    ]):
        cd = model_reps[mid]["top_axis_physical_correlations"]
        axes1[1, 0].barh(yc + (ic - 1) * 0.25, [cd.get(k, 0.0) for k in ckeys], height=0.25, color=col, alpha=0.9, label=mlbl)
    axes1[1, 0].axvline(0.0, color="black", linewidth=1.0)
    axes1[1, 0].set_yticks(yc)
    axes1[1, 0].set_yticklabels(clbls, fontsize=9.2, fontweight="bold")
    axes1[1, 0].set_xlim(-0.85, 0.92)
    axes1[1, 0].set_xlabel("Pearson r with Top TULCA Semantic Axis")
    axes1[1, 0].set_title("C. Tactical Axis Meaning (Zero Geometric Shortcut in Pre-Throw/No-Ball)", fontsize=11.5, fontweight="bold")
    axes1[1, 0].legend(loc="lower right", fontsize=8.2, frameon=True)

    # Panel D: Crucial Validity Test — Out-of-Sample AI Score Quintiles on 0-Yard INCOMPLETE Passes!
    inc_df["prob_bin"] = pd.qcut(inc_df["oof_sem_prob"], q=5, labels=["Q1 (Lowest\nAI Risk)", "Q2", "Q3", "Q4", "Q5 (Highest\nAI Risk)"])
    grp_inc = inc_df.groupby("prob_bin", observed=False).agg(
        drop_mean=("rec_press_drop", "mean"),
        drop_se=("rec_press_drop", lambda s: s.std() / np.sqrt(len(s))),
        occ_mean=("rec_occlusion", "mean"),
    )
    xq = np.arange(len(grp_inc))
    ax_d = axes1[1, 1]
    bars_d = ax_d.bar(xq, grp_inc["drop_mean"], yerr=grp_inc["drop_se"], capsize=4, width=0.52, color=["#2563EB", "#60A5FA", "#94A3B8", "#F97316", "#DC2626"], alpha=0.9)
    ax_d.axhline(0.0, color="black", linewidth=1.0)
    for b, v in zip(bars_d, grp_inc["drop_mean"]):
        y_txt = v - 0.024 if v < 0 else v + 0.012
        ax_d.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.8, fontweight="bold")
    ax_d.set_xticks(xq)
    ax_d.set_xticklabels(grp_inc.index, fontsize=8.8, fontweight="bold")
    ax_d.set_ylabel("Mid→Late Coverage Pressure Change (Negative = Coverage Shed!)")
    ax_d.set_ylim(float(grp_inc["drop_mean"].min()) * 1.38, max(0.08, float(grp_inc["drop_mean"].max()) * 1.55))
    ax_d.set_title(
        f"D. Validity on 0-Yard Incompletes (N={len(inc_df)}): AI Risk vs True Pressure Collapse (p={p_drp:.2e})",
        fontsize=11.0,
        fontweight="bold",
    )

    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    fig1.savefig(OUT_DIR / "1_strict_validity_verification.png", bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Real Play Trajectory Inspection (True Breakdown vs True Stop vs Hidden Near-Miss!)
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=200)
    fig2.suptitle(
        "Ground-Truth Play Trajectory Verification (11-Personnel vs 4-2-5 Nickel, 1:1 Isotropic Yards)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )

    # Select 3 archetypal plays strictly by out-of-sample AI prediction & physical truth:
    # 1) High OOF AI score + Actual 25+ yd Explosive Breakdown (`y==1`, wide open downfield catch)
    bd_open = df[(df["is_breakdown"] == 1) & (df["playResult"] >= 25) & (df["target_separation_arrival_yd"] >= 4.5)]
    p_true_bd = (bd_open if len(bd_open) > 0 else df[df["is_breakdown"] == 1]).sort_values("oof_sem_prob", ascending=False).iloc[0]
    # 2) Low OOF AI score + Actual Tightly Contested Normal Hold (`y==0`, tight <=2.0yd defender contest)
    st_tight = df[(df["is_breakdown"] == 0) & (df["passResult"] == "C") & (df["playResult"] <= 10) & (df["target_separation_arrival_yd"] <= 2.2)]
    p_true_stop = (st_tight if len(st_tight) > 0 else df[df["is_breakdown"] == 0]).sort_values("oof_sem_prob", ascending=True).iloc[0]
    # 3) High OOF AI score + Incomplete 0-yard pass (`y==0`, `passResult=='I'`, wide open near-miss!)
    p_near_miss = inc_hi.sort_values("target_separation_arrival_yd", ascending=False).iloc[0]

    exemplars = [
        (axes2[0], p_true_bd, "1. True Breakdown (High AI Score + Caught Big Play)", "#DC2626"),
        (axes2[1], p_true_stop, "2. True Coverage Stop (Low AI Score + Tight Tackle)", "#2563EB"),
        (axes2[2], p_near_miss, "3. 'Hidden Breakdown' (High AI Score on 0-yd Incomplete!)", "#D97706"),
    ]

    for ax, prow, ptitle, border_col in exemplars:
        ridx = int(prow["row_idx"])
        tr_xy = traj_yd[ridx, 0:2]  # (2, 64, 14)
        oy0 = float(arr_npz["origin_y0"][ridx])
        s_bot, s_top = -oy0, 53.3 - oy0

        ax.set_facecolor("#F0FDF4")
        ax.axhline(s_top, color="#1E293B", linewidth=2.0)
        ax.axhline(s_bot, color="#1E293B", linewidth=2.0)
        ax.axvline(0.0, color="#0284C7", linewidth=1.6, linestyle="--", label="LOS (x=0)")

        for v in range(1, 14):
            is_off = v <= 6
            col = "#DC2626" if is_off else "#0284C7"
            ax.plot(tr_xy[0, :, v], tr_xy[1, :, v], color=col, alpha=0.55, linewidth=1.5)
            ax.scatter([tr_xy[0, -1, v]], [tr_xy[1, -1, v]], s=75, color=col, edgecolors="white", linewidths=1.0, zorder=5)
            lbl = "QB" if v == 1 else (f"O{v-1}" if is_off else f"D{v-6}")
            ax.text(tr_xy[0, -1, v] + 0.4, tr_xy[1, -1, v] + 0.4, lbl, fontsize=7.8, fontweight="bold", color=col)

        # Ball trajectory
        ax.plot(tr_xy[0, :, 0], tr_xy[1, :, 0], color="#D97706", linestyle=":", linewidth=2.2, label="Ball Flight")
        ax.scatter([tr_xy[0, -1, 0]], [tr_xy[1, -1, 0]], s=90, marker="*", color="#F59E0B", edgecolors="black", zorder=6)

        # Highlight target receiver separation circle at arrival
        tnode = int(target_rec_node[ridx])
        sep_r = float(prow["target_separation_arrival_yd"])
        circ = plt.Circle((tr_xy[0, -1, tnode], tr_xy[1, -1, tnode]), sep_r, color=border_col, fill=False, linestyle="--", linewidth=1.8, zorder=4)
        ax.add_patch(circ)

        ax.set_xlim(min(-8.0, float(tr_xy[0].min()) - 3), max(24.0, float(tr_xy[0].max()) + 4))
        ax.set_ylim(s_bot - 2.0, s_top + 2.0)
        ax.set_aspect("equal", adjustable="box")
        desc_short = str(prow["playDescription"])[:82] + ("..." if len(str(prow["playDescription"])) > 82 else "")
        ax.set_title(
            f"{ptitle}\n[{prow['offTeam']} vs {prow['defTeam']}] OOF AI Risk={prow['oof_sem_prob']:.2f} | "
            f"Target Open={sep_r:.1f}yd | Result={prow['passResult']} ({int(prow['playResult'])}yd)\n\"{desc_short}\"",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_xlabel("Yards from Snap LOS (+x = Attack Direction)")
        ax.set_ylabel("Field Width (+y = Offense Left)")

    fig2.tight_layout()
    fig2.savefig(OUT_DIR / "2_real_play_trajectory_validity.png", bbox_inches="tight")
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: Novel Discovery — Team Signatures Persist Inside 100% Homogeneous 11p vs Nickel!
    # =========================================================================
    fig3, axes3 = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=200)
    fig3.suptitle(
        "Novel Discovery under 100% Fixed Personnel (11-Pers vs 4-2-5 Nickel, No-Blitz, N=1,602): Pure Coaching Schemes",
        fontsize=14.2,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: Offense Team Variance (zero 11-pers difference!)
    o_items = [
        ("off_spacing_early_yd", "Receiver Spacing (Early)"),
        ("rec_cush_late_yd", "Late Cushion Induced"),
        ("rec_press_early", "Early Pressure Induced"),
        ("sem_tulca_y", "Semantic AI TULCA-2"),
        ("rec_press_drop", "Mid→Late Pressure Drop"),
        ("sem_contrastive_x", "Semantic Contrastive-1"),
        ("geom_tulca_x", "Raw (x,y,s) TULCA-1"),
        ("epa", "Play EPA (Outcome)"),
        ("is_breakdown", "Breakdown Rate (Outcome)"),
    ][::-1]
    vo = [off_anova_strict[k]["eta2_pct"] for k, _ in o_items]
    po = [off_anova_strict[k]["p_anova"] for k, _ in o_items]
    co = ["#B0B7BF" if pv >= 0.05 else ("#D62728" if "sem_" in k else ("#7F8C8D" if "geom_" in k else "#2B5C8F")) for (k, _), pv in zip(o_items, po)]
    bo = axes3[0].barh([l for _, l in o_items], vo, color=co, alpha=0.9)
    for b, v, pv in zip(bo, vo, po):
        sig = "***" if pv < 1e-3 else ("*" if pv < 0.05 else "n.s.")
        axes3[0].text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}% ({sig})", va="center", fontsize=8.3)
    axes3[0].set_xlim(0, max(vo) * 1.28)
    axes3[0].set_title(f"A. Offense Teams (G={len(valid_offs)}): Pure Alignment/Route η² (%)", fontsize=11.3, fontweight="bold")
    axes3[0].set_xlabel("Between-Team η² (%) [100% 11-Personnel]")

    # Panel B: Defense Team Variance (zero Dime/Nickel/Blitz difference!)
    d_items = [
        ("rec_cush_early_yd", "Early Defender Cushion"),
        ("rec_press_early", "Early Spatial Pressure"),
        ("rec_cush_late_yd", "Late Defender Cushion"),
        ("rec_occlusion", "Pass-Lane Occlusion"),
        ("sem_tulca_y", "Semantic AI TULCA-2"),
        ("sem_contrastive_x", "Semantic Contrastive-1"),
        ("geom_tulca_x", "Raw (x,y,s) TULCA-1"),
        ("is_breakdown", "Breakdown Rate (Outcome)"),
        ("epa", "EPA Allowed (Outcome)"),
    ][::-1]
    vd = [def_anova_strict[k]["eta2_pct"] for k, _ in d_items]
    pd_v = [def_anova_strict[k]["p_anova"] for k, _ in d_items]
    cd_c = ["#B0B7BF" if pv >= 0.05 else ("#D62728" if "sem_" in k else ("#7F8C8D" if "geom_" in k else "#2B5C8F")) for (k, _), pv in zip(d_items, pd_v)]
    bd_b = axes3[1].barh([l for _, l in d_items], vd, color=cd_c, alpha=0.9)
    for b, v, pv in zip(bd_b, vd, pd_v):
        sig = "***" if pv < 1e-3 else ("*" if pv < 0.05 else "n.s.")
        axes3[1].text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.1f}% ({sig})", va="center", fontsize=8.3)
    axes3[1].set_xlim(0, max(vd) * 1.30)
    axes3[1].set_title(f"B. Defense Teams (G={len(valid_defs)}): Pure 4-2-5 Coverage η² (%)", fontsize=11.3, fontweight="bold")
    axes3[1].set_xlabel("Between-Team η² (%) [100% 4-2-5 Nickel, Zero Blitz]")

    # Panel C: Defense Team Centroids inside Pure 4-2-5 Nickel (Early Cushion vs Occlusion)
    d_agg = df_def_v.groupby("defTeam").agg(
        n=("playId", "count"),
        cush=("rec_cush_early_yd", "mean"),
        occ=("rec_occlusion", "mean"),
        bd=("is_breakdown", "mean"),
    ).reset_index()
    sc = axes3[2].scatter(d_agg["cush"], d_agg["occ"], s=d_agg["n"] * 1.6 + 40, c=d_agg["bd"] * 100.0, cmap="coolwarm", edgecolors="black", linewidths=0.8, alpha=0.9)
    for _, r in d_agg.iterrows():
        axes3[2].text(r["cush"] + 0.02, r["occ"] + 0.002, r["defTeam"], fontsize=8.5, fontweight="bold")
    cb = fig3.colorbar(sc, ax=axes3[2], pad=0.02)
    cb.set_label("Breakdown Rate (%)")
    axes3[2].set_title("C. Pure 4-2-5 Nickel Coverage Styles (Color = Breakdown %)", fontsize=11.3, fontweight="bold")
    axes3[2].set_xlabel("Early Cushion in 4-2-5 Nickel (yards) [Left=Press, Right=Off-Zone]")
    axes3[2].set_ylabel("Pass-Lane Occlusion in 4-2-5 Nickel")

    fig3.tight_layout()
    fig3.savefig(OUT_DIR / "3_strict_homogeneous_team_discoveries.png", bbox_inches="tight")
    plt.close(fig3)

    summary = {
        "population": "Strict 11-Personnel (1RB,1TE,3WR) vs 4-2-5 Nickel (4DL,2LB,5DB), No-Blitz (<=4 Rushers), Open-Field Developing Shotgun Pass",
        "num_plays": int(len(df)),
        "num_breakdowns": int(y.sum()),
        "breakdown_pct": round(float(y.mean() * 100.0), 2),
        "slot_position_validity": slot_validity,
        "models_5fold_summary": model_reps,
        "hidden_breakdown_incomplete_validity": hidden_bd_validity,
        "pure_11p_offense_team_anova": off_anova_strict,
        "pure_425_defense_team_anova": def_anova_strict,
        "pure_425_man_vs_zone_tulca": scheme_check,
    }
    (OUT_DIR / "strict_11p_nickel_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[11p_nickel] Saved complete analysis report and figures to", OUT_DIR)
    print("Hidden Breakdown Validity (0-yd Incompletes):", json.dumps({k: v for k, v in hidden_bd_validity.items() if k != "sample_hidden_breakdowns"}, indent=2))
    print("Pure 4-2-5 Man vs Zone Scheme TULCA:", json.dumps(scheme_check, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, required=True, choices=["build_data", "train", "analyze"])
    parser.add_argument("--exp", type=str, default="strict_full_14")
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    if args.step == "build_data":
        step_build_data()
    elif args.step == "train":
        step_train_one(args.exp, args.epochs)
    elif args.step == "analyze":
        step_analyze_and_plot()


if __name__ == "__main__":
    main()
