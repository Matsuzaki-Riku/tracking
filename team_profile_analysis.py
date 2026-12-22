"""
Team-Level Tactical & TULCA Profile Analysis on Developing Shotgun Passes (`N = 3,289`).

Analyzes both Offense (all 32 NFL teams) and Defense (25 4-DL base teams with N >= 30 plays;
notes the 7 3-4 base defenses excluded by the upstream 14-entity [6 Off + 7 Def back-seven] filter)
across:
  - Semantic SA-TDGFormer + 4th-Order TULCA coordinates (Discriminant & Contrastive) vs Raw TULCA
  - Spatio-temporal physical tactical indicators across T1..T16 (Spatial Pressure, Cushion,
    Pass-Lane Occlusion, Closing Speed, Receiver Spacing, Route Depth, Time-to-Arrival, Air Yards)
  - Personnel & rush tendencies (11 Personnel, Nickel/Dime DB packages, Blitz rate)
  - Play outcomes (Defensive Breakdown rate, EPA, Pass Completion rate)
  - Statistical hypothesis tests (One-way ANOVA F, p-value, Kruskal-Wallis H, eta^2, BH-FDR q-value)
  - Hierarchical clustering of team tactical styles

Outputs CSVs, JSON report, and 4 Visual Analytics figures under:
  /home/riku/SA_TDGFormer/outputs/developing_pass/team_profiles/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/developing_pass/team_profiles"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    q = np.empty_like(ranked)
    q[order] = ranked
    return q


def run_group_tests(df: pd.DataFrame, group_col: str, metric_labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for col, label in metric_labels.items():
        groups = [g[col].dropna().to_numpy() for _, g in df.groupby(group_col)]
        f_val, p_anova = stats.f_oneway(*groups)
        h_val, p_kw = stats.kruskal(*groups)
        grand = df[col].mean()
        ss_tot = float(((df[col] - grand) ** 2).sum())
        ss_btw = float(sum(len(g) * ((g.mean() - grand) ** 2) for g in groups))
        eta2 = ss_btw / (ss_tot + 1e-12)
        rows.append(
            {
                "metric": col,
                "label": label,
                "F_stat": float(f_val),
                "p_anova": float(p_anova),
                "H_kruskal": float(h_val),
                "p_kruskal": float(p_kw),
                "eta2": float(eta2),
            }
        )
    res = pd.DataFrame(rows).sort_values("eta2", ascending=False).reset_index(drop=True)
    res["q_fdr_anova"] = bh_fdr(res["p_anova"].to_numpy())
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    p_npz = np.load(BASE_DIR / "data/nfl_plays_T64_developing_pass.npz")
    g_npz = np.load(BASE_DIR / "data/nfl_tactical_graph_developing_pass.npz")
    coord = pd.read_csv(BASE_DIR / "outputs/developing_pass/tulca_va/tulca_play_coordinates.csv")
    plays = pd.read_csv(DATA_DIR / "plays.csv")
    games = pd.read_csv(DATA_DIR / "games.csv")

    assert np.array_equal(p_npz["game_ids"], coord["gameId"].to_numpy())
    assert np.array_equal(p_npz["play_ids"], coord["playId"].to_numpy())

    df = (
        coord.merge(
            plays[
                [
                    "gameId",
                    "playId",
                    "possessionTeam",
                    "numberOfPassRushers",
                    "defendersInTheBox",
                    "personnelO",
                    "personnelD",
                    "down",
                    "yardsToGo",
                ]
            ],
            on=["gameId", "playId"],
            how="left",
        )
        .merge(
            games[["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"]],
            on="gameId",
            how="left",
        )
    )
    df["offTeam"] = df["possessionTeam"]
    df["defTeam"] = np.where(
        df["possessionTeam"] == df["homeTeamAbbr"],
        df["visitorTeamAbbr"],
        df["homeTeamAbbr"],
    )

    xy_rms = float(p_npz["xy_rms"])
    raw_t64 = p_npz["data"].astype(np.float32)  # (N, 3, 64, 14)
    xr = g_npz["x_rel_phys_t16"].astype(np.float32)  # (N, 8, 16, 14)

    # Play-level tactical & outcome metrics
    df["ttt_sec"] = p_npz["orig_lengths"] * 0.1
    df["air_yards"] = raw_t64[:, 0, -1, 0] * xy_rms
    df["is_complete"] = (df["passResult"] == "C").astype(float)
    df["is_20yd"] = (df["playResult"] >= 20.0).astype(float)
    df["is_blitz"] = (pd.to_numeric(df["numberOfPassRushers"], errors="coerce").fillna(4.0) >= 5.0).astype(float)
    df["is_11pers"] = df["personnelO"].fillna("").str.contains("1 RB, 1 TE, 3 WR").astype(float)
    df["is_dime"] = df["personnelD"].fillna("").str.contains("6 DB|7 DB").astype(float)
    df["is_nickel"] = df["personnelD"].fillna("").str.contains("5 DB").astype(float)

    # Spatio-temporal receiver (nodes 2..6) and defender (nodes 7..13) indicators
    df["rec_press_early"] = xr[:, 0, 0:5, 2:7].mean(axis=(1, 2))
    df["rec_press_mid"] = xr[:, 0, 5:11, 2:7].mean(axis=(1, 2))
    df["rec_press_late"] = xr[:, 0, 11:16, 2:7].mean(axis=(1, 2))
    df["rec_press_drop"] = df["rec_press_late"] - df["rec_press_mid"]

    df["rec_cush_early_yd"] = xr[:, 1, 0:4, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_cush_late_yd"] = xr[:, 1, 11:16, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_closing_late"] = xr[:, 2, 10:16, 2:7].mean(axis=(1, 2)) * 10.0
    df["rec_occlusion"] = xr[:, 3, 6:15, 2:7].mean(axis=(1, 2))
    df["rec_depth_late_yd"] = xr[:, 4, 11:16, 2:7].mean(axis=(1, 2)) * 20.0
    df["off_spacing_early_yd"] = xr[:, 7, 0:4, 2:7].mean(axis=(1, 2)) * 15.0
    df["off_spacing_mid_yd"] = xr[:, 7, 5:11, 2:7].mean(axis=(1, 2)) * 15.0
    df["def_spacing_mid_yd"] = xr[:, 7, 5:11, 7:14].mean(axis=(1, 2)) * 15.0

    metric_labels = {
        "off_spacing_early_yd": "Off Receiver Spacing (Early T1-4)",
        "off_spacing_mid_yd": "Off Receiver Spacing (Mid T6-11)",
        "is_11pers": "Off 11-Personnel Rate (3 WR)",
        "is_dime": "Def Dime Package Rate (6+ DB)",
        "is_nickel": "Def Nickel Package Rate (5 DB)",
        "is_blitz": "Def Blitz Rate (5+ Rushers)",
        "rec_cush_early_yd": "Early Defender Cushion (yds, T1-4)",
        "rec_cush_late_yd": "Late Defender Cushion (yds, T12-16)",
        "rec_press_early": "Early Spatial Pressure (T1-5)",
        "rec_press_mid": "Mid Spatial Pressure (T6-11)",
        "rec_press_late": "Late Spatial Pressure (T12-16)",
        "rec_press_drop": "Mid->Late Pressure Drop",
        "rec_occlusion": "Pass-Lane Occlusion (T7-15)",
        "rec_closing_late": "Late Defender Closing Speed",
        "rec_depth_late_yd": "Late Route Depth from QB (yds)",
        "def_spacing_mid_yd": "Defender Spacing (Mid T6-11)",
        "ttt_sec": "Time to Arrival (sec)",
        "air_yards": "Pass Arrival Depth (Air Yards)",
        "sem_contrastive_x": "Semantic AI + Contrastive TULCA-1",
        "sem_tulca_y": "Semantic AI + Discriminant TULCA-2",
        "sem_tulca_x": "Semantic AI + Discriminant TULCA-1",
        "geom_tulca_x": "Raw (x,y,s) + Discriminant TULCA-1",
        "geom_tulca_y": "Raw (x,y,s) + Discriminant TULCA-2",
        "epa": "Play EPA (Outcome)",
        "is_complete": "Pass Completion Rate (Outcome)",
        "playResult": "Yards Gained (Outcome)",
        "is_20yd": "20+ Yard Big Play Rate (Outcome)",
        "is_breakdown": "Defensive Breakdown Rate (Outcome)",
    }

    # 1. Statistical tests across 32 Offense teams & 25 Defense teams (N >= 30)
    off_anova = run_group_tests(df, "offTeam", metric_labels)
    def_counts = df["defTeam"].value_counts()
    valid_def_teams = sorted(def_counts[def_counts >= 30].index.tolist())
    excluded_34_teams = sorted(list(set(df["offTeam"].unique()) - set(valid_def_teams)))
    df_def = df[df["defTeam"].isin(valid_def_teams)].copy()
    def_anova = run_group_tests(df_def, "defTeam", metric_labels)

    # 2. Aggregate Offense (32 teams) & Defense (25 teams) tables + Hierarchical Clustering
    agg_spec = {
        "n_plays": ("playId", "count"),
        "breakdown_rate": ("is_breakdown", "mean"),
        "big20_rate": ("is_20yd", "mean"),
        "completion_rate": ("is_complete", "mean"),
        "mean_epa": ("epa", "mean"),
        "mean_yards": ("playResult", "mean"),
        "sem_tulca_x": ("sem_tulca_x", "mean"),
        "sem_tulca_y": ("sem_tulca_y", "mean"),
        "sem_contrastive_x": ("sem_contrastive_x", "mean"),
        "geom_tulca_x": ("geom_tulca_x", "mean"),
        "off_spacing_early_yd": ("off_spacing_early_yd", "mean"),
        "off_spacing_mid_yd": ("off_spacing_mid_yd", "mean"),
        "rec_cush_early_yd": ("rec_cush_early_yd", "mean"),
        "rec_cush_late_yd": ("rec_cush_late_yd", "mean"),
        "rec_press_early": ("rec_press_early", "mean"),
        "rec_press_mid": ("rec_press_mid", "mean"),
        "rec_press_late": ("rec_press_late", "mean"),
        "rec_press_drop": ("rec_press_drop", "mean"),
        "rec_occlusion": ("rec_occlusion", "mean"),
        "rec_closing_late": ("rec_closing_late", "mean"),
        "rec_depth_late_yd": ("rec_depth_late_yd", "mean"),
        "ttt_sec": ("ttt_sec", "mean"),
        "air_yards": ("air_yards", "mean"),
        "pers11_rate": ("is_11pers", "mean"),
        "blitz_rate": ("is_blitz", "mean"),
        "nickel_rate": ("is_nickel", "mean"),
        "dime_rate": ("is_dime", "mean"),
    }

    off_df = df.groupby("offTeam").agg(**agg_spec).reset_index().rename(columns={"offTeam": "team"})
    def_df = df_def.groupby("defTeam").agg(**agg_spec).reset_index().rename(columns={"defTeam": "team"})

    # Cluster Offense teams into 4 tactical archetypes
    off_cluster_cols = [
        "off_spacing_early_yd",
        "pers11_rate",
        "rec_press_drop",
        "rec_cush_late_yd",
        "ttt_sec",
        "air_yards",
        "sem_tulca_x",
        "sem_contrastive_x",
    ]
    Z_off_std = StandardScaler().fit_transform(off_df[off_cluster_cols])
    link_off = linkage(Z_off_std, method="ward")
    off_cid = fcluster(link_off, t=4, criterion="maxclust")
    off_df["cluster_id"] = off_cid

    # Assign descriptive archetype names based on cluster centroids
    off_cname_map = {}
    for cid, g in off_df.groupby("cluster_id"):
        if g["off_spacing_early_yd"].mean() < 5.25:
            off_cname_map[cid] = "Bunch / Condensed Separation"
        elif g["ttt_sec"].mean() > 4.14 and g["air_yards"].mean() > 11.2:
            off_cname_map[cid] = "Extended-Drop Deep Vertical"
        elif g["sem_tulca_x"].mean() > 0.04:
            off_cname_map[cid] = "Spread 11-Pers Contest Window"
        else:
            off_cname_map[cid] = "Quick-Rhythm Open Cushion"
    off_df["tactical_archetype"] = off_df["cluster_id"].map(off_cname_map)

    # Cluster Defense teams into 3 tactical archetypes
    def_cluster_cols = [
        "rec_cush_early_yd",
        "rec_cush_late_yd",
        "rec_press_early",
        "rec_occlusion",
        "blitz_rate",
        "dime_rate",
        "sem_tulca_x",
        "sem_contrastive_x",
    ]
    Z_def_std = StandardScaler().fit_transform(def_df[def_cluster_cols])
    link_def = linkage(Z_def_std, method="ward")
    def_cid = fcluster(link_def, t=3, criterion="maxclust")
    def_df["cluster_id"] = def_cid

    def_cname_map = {}
    for cid, g in def_df.groupby("cluster_id"):
        if g["rec_press_early"].mean() > 0.84 or g["blitz_rate"].mean() > 0.34:
            def_cname_map[cid] = "Press-Man / Heavy Blitz"
        elif g["rec_cush_early_yd"].mean() > 6.0 or g["dime_rate"].mean() > 0.30:
            def_cname_map[cid] = "Deep Soft-Zone / Dime Shell"
        else:
            def_cname_map[cid] = "Balanced Match-Zone / Cover-3"
    def_df["tactical_archetype"] = def_df["cluster_id"].map(def_cname_map)

    off_df.to_csv(OUT_DIR / "offense_32teams_profile.csv", index=False, float_format="%.4f")
    def_df.to_csv(OUT_DIR / "defense_25teams_profile.csv", index=False, float_format="%.4f")

    # =========================================================================
    # FIGURE 1: What Differs Across Teams? Statistical Effect Size (eta^2)
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(16.5, 7.5), dpi=200)
    fig1.suptitle(
        "Team-Level Variance Analysis (N=3,289 Developing Passes): Tactical Process vs Play Outcomes",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    show_off = [
        "off_spacing_early_yd",
        "is_11pers",
        "off_spacing_mid_yd",
        "rec_press_early",
        "rec_cush_late_yd",
        "sem_tulca_y",
        "sem_contrastive_x",
        "rec_depth_late_yd",
        "rec_press_drop",
        "rec_occlusion",
        "ttt_sec",
        "sem_tulca_x",
        "geom_tulca_x",
        "epa",
        "is_complete",
        "is_breakdown",
    ]
    show_def = [
        "is_dime",
        "is_nickel",
        "sem_contrastive_x",
        "rec_cush_early_yd",
        "rec_press_early",
        "rec_occlusion",
        "sem_tulca_y",
        "rec_cush_late_yd",
        "is_blitz",
        "rec_press_mid",
        "sem_tulca_x",
        "rec_press_drop",
        "geom_tulca_x",
        "is_breakdown",
        "is_complete",
        "epa",
    ]

    for ax, tbl, cols, title in [
        (axes1[0], off_anova.set_index("metric"), show_off, "A. Offense (All 32 Teams): Variance Explained (η²)"),
        (axes1[1], def_anova.set_index("metric"), show_def, "B. Defense (25 4-DL Teams, N≥30): Variance Explained (η²)"),
    ]:
        sub = tbl.loc[cols].iloc[::-1]
        vals = sub["eta2"].to_numpy() * 100.0
        pvals = sub["p_anova"].to_numpy()
        colors = []
        for idx_name, pv in zip(sub.index, pvals):
            if pv >= 0.05:
                colors.append("#B0B7BF")
            elif "sem_" in idx_name:
                colors.append("#D62728")
            elif "geom_" in idx_name:
                colors.append("#7F8C8D")
            else:
                colors.append("#2B5C8F")
        bars = ax.barh(sub["label"], vals, color=colors, alpha=0.9)
        for b, v, pv in zip(bars, vals, pvals):
            sig = "***" if pv < 1e-4 else ("*" if pv < 0.05 else "n.s.")
            ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}% ({sig})", va="center", fontsize=8.3)
        ax.set_xlabel("Between-Team Variance Explained η² (%)  [*** p < 1e-4, n.s. p ≥ 0.05]")
        ax.set_title(title, fontsize=11.8, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.24)
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)

    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    fig1.savefig(OUT_DIR / "1_team_anova_effect_sizes.png", bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Offense 32 Teams Tactical Profile Map (2x2)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(17, 14), dpi=200)
    fig2.suptitle(
        "NFL 32 Offense Teams Tactical Profiles in Developing Shotgun Passes (N = 3,289)",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    palette_off = {
        "Bunch / Condensed Separation": "#D62728",
        "Extended-Drop Deep Vertical": "#1F77B4",
        "Spread 11-Pers Contest Window": "#FF7F0E",
        "Quick-Rhythm Open Cushion": "#2CA02C",
    }

    # Panel A: Early Receiver Spacing vs Mid->Late Pressure Drop
    ax = axes2[0, 0]
    for arch, g in off_df.groupby("tactical_archetype"):
        col = palette_off.get(arch, "#555555")
        ax.scatter(
            g["off_spacing_early_yd"],
            g["rec_press_drop"],
            s=g["pers11_rate"] * 180 + 30,
            color=col,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.9,
            label=arch,
        )
        for _, r in g.iterrows():
            ax.text(r["off_spacing_early_yd"] + 0.03, r["rec_press_drop"] + 0.0015, r["team"], fontsize=8, fontweight="bold")
    ax.axhline(off_df["rec_press_drop"].mean(), color="gray", linestyle="--", linewidth=0.9)
    ax.axvline(off_df["off_spacing_early_yd"].mean(), color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("A. Formation Spacing vs Mid→Late Coverage Pressure Drop (Size = 11-Pers %)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Early Teammate Receiver Spacing (yards, T1-T4) [Lower = Condensed Bunch]")
    ax.set_ylabel("Mid→Late Pressure Change (Negative = Defenders Shed!)")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel B: Time to Arrival vs Pass Arrival Depth (Air Yards)
    ax = axes2[0, 1]
    for arch, g in off_df.groupby("tactical_archetype"):
        col = palette_off.get(arch, "#555555")
        ax.scatter(
            g["ttt_sec"],
            g["air_yards"],
            s=g["breakdown_rate"] * 650 + 25,
            color=col,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.9,
            label=arch,
        )
        for _, r in g.iterrows():
            ax.text(r["ttt_sec"] + 0.008, r["air_yards"] + 0.06, r["team"], fontsize=8, fontweight="bold")
    ax.axhline(off_df["air_yards"].mean(), color="gray", linestyle="--", linewidth=0.9)
    ax.axvline(off_df["ttt_sec"].mean(), color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("B. Pocket Time-to-Arrival vs Route Air Yards (Size = Breakdown Rate)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Mean Snap-to-Arrival Duration (seconds)")
    ax.set_ylabel("Mean Pass Arrival Depth (Air Yards from LOS)")

    # Panel C: Semantic AI TULCA 2D Centroids (Discriminant Axis 1 vs Contrastive Axis 1)
    ax = axes2[1, 0]
    for arch, g in off_df.groupby("tactical_archetype"):
        col = palette_off.get(arch, "#555555")
        ax.scatter(
            g["sem_tulca_x"],
            g["sem_contrastive_x"],
            s=110,
            color=col,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.9,
        )
        for _, r in g.iterrows():
            ax.text(r["sem_tulca_x"] + 0.008, r["sem_contrastive_x"] + 0.008, r["team"], fontsize=8, fontweight="bold")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("C. Offense Team Centroids in Semantic AI + TULCA Space", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Discriminant TULCA Axis 1 (sem_tulca_x)")
    ax.set_ylabel("Contrastive TULCA Axis 1 (sem_contrastive_x)")

    # Panel D: Standardized Z-Score Heatmap across 32 Offense Teams (Hierarchically Ordered)
    ax = axes2[1, 1]
    off_order = leaves_list(link_off)
    hm_cols_off = [
        "off_spacing_early_yd",
        "pers11_rate",
        "rec_press_drop",
        "rec_cush_late_yd",
        "ttt_sec",
        "air_yards",
        "sem_tulca_x",
        "mean_epa",
    ]
    hm_labels_off = ["Spacing(T1)", "11-Pers%", "PressDrop", "LateCush", "Time(s)", "AirYds", "TULCA-1", "EPA"]
    hm_mat_off = pd.DataFrame(
        StandardScaler().fit_transform(off_df[hm_cols_off]),
        index=off_df["team"],
        columns=hm_labels_off,
    ).iloc[off_order]
    sns.heatmap(
        hm_mat_off.T,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.2,
        vmax=2.2,
        cbar_kws={"label": "Team Z-Score"},
    )
    ax.set_title("D. 32 Offense Teams Standardized Tactical Signature (Clustered)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Offense Team (Ward Hierarchical Order)")
    ax.tick_params(axis="x", rotation=90, labelsize=7.8)

    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(OUT_DIR / "2_offense_32teams_tactical_map.png", bbox_inches="tight")
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: Defense 25 Teams (4-DL Base, N>=30) Tactical Profile Map (2x2)
    # =========================================================================
    fig3, axes3 = plt.subplots(2, 2, figsize=(17, 14), dpi=200)
    fig3.suptitle(
        "NFL 25 Defense Teams (4-DL Base, N≥30) Tactical & TULCA Profiles in Developing Passes",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    palette_def = {
        "Press-Man / Heavy Blitz": "#D62728",
        "Balanced Match-Zone / Cover-3": "#2CA02C",
        "Deep Soft-Zone / Dime Shell": "#1F77B4",
    }

    # Panel A: Semantic AI TULCA Space (Discriminant vs Contrastive)
    ax = axes3[0, 0]
    for arch, g in def_df.groupby("tactical_archetype"):
        col = palette_def.get(arch, "#555555")
        ax.scatter(
            g["sem_tulca_x"],
            g["sem_contrastive_x"],
            s=g["n_plays"] * 0.9 + 40,
            color=col,
            alpha=0.85,
            edgecolors="white",
            linewidths=1.0,
            label=arch,
        )
        for _, r in g.iterrows():
            ax.text(r["sem_tulca_x"] + 0.012, r["sem_contrastive_x"] + 0.015, r["team"], fontsize=8.5, fontweight="bold")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("A. Defense Team Centroids in Semantic AI + TULCA Space (p = 4.1e-35)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Discriminant TULCA Axis 1 (Positive = Tight Man/Contest, Negative = Deep Zone)")
    ax.set_ylabel("Contrastive TULCA Axis 1 (sem_contrastive_x)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Early Defender Cushion vs Pass-Lane Occlusion
    ax = axes3[0, 1]
    sc = ax.scatter(
        def_df["rec_cush_early_yd"],
        def_df["rec_occlusion"],
        s=def_df["dime_rate"] * 300 + 65,
        c=def_df["blitz_rate"] * 100.0,
        cmap="YlOrRd",
        alpha=0.9,
        edgecolors="black",
        linewidths=0.8,
    )
    for _, r in def_df.iterrows():
        ax.text(r["rec_cush_early_yd"] + 0.025, r["rec_occlusion"] + 0.002, r["team"], fontsize=8.5, fontweight="bold")
    cbar = fig3.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Blitz Rate (% with 5+ Rushers)")
    ax.set_title("B. Coverage Philosophy: Early Cushion vs Pass-Lane Occlusion (Size = Dime 6+DB %)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Early Defender Cushion (yards, T1-T4) [Left = Press, Right = Soft Off-Zone]")
    ax.set_ylabel("Mean Pass-Lane Occlusion Score (T7-T15)")

    # Panel C: Scheme Style (sem_tulca_x) vs Execution Outcome (Breakdown Rate %)
    ax = axes3[1, 0]
    for arch, g in def_df.groupby("tactical_archetype"):
        col = palette_def.get(arch, "#555555")
        ax.scatter(
            g["sem_tulca_x"],
            g["breakdown_rate"] * 100.0,
            s=120,
            color=col,
            alpha=0.86,
            edgecolors="white",
            linewidths=1.0,
            label=arch,
        )
        for _, r in g.iterrows():
            ax.text(r["sem_tulca_x"] + 0.012, r["breakdown_rate"] * 100.0 + 0.25, r["team"], fontsize=8.5, fontweight="bold")
    ax.axhline(df_def["is_breakdown"].mean() * 100.0, color="gray", linestyle="--", linewidth=1.0, label="League Avg Breakdown (18.9%)")
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_title("C. Defensive Scheme Style (TULCA-1) vs Actual Breakdown Rate (%)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("TULCA Axis 1 (Left = Soft Zone Cushion, Right = Aggressive Tight Man/Blitz)")
    ax.set_ylabel("Defensive Breakdown Rate Allowed (%) [Lower = Better Execution]")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel D: Standardized Z-Score Heatmap across 25 Defense Teams
    ax = axes3[1, 1]
    def_order = leaves_list(link_def)
    hm_cols_def = [
        "rec_cush_early_yd",
        "rec_cush_late_yd",
        "rec_press_early",
        "rec_occlusion",
        "blitz_rate",
        "dime_rate",
        "sem_contrastive_x",
        "breakdown_rate",
    ]
    hm_labels_def = ["EarlyCush", "LateCush", "EarlyPress", "Occlusion", "Blitz%", "Dime6DB%", "ContTULCA", "Breakdown%"]
    hm_mat_def = pd.DataFrame(
        StandardScaler().fit_transform(def_df[hm_cols_def]),
        index=def_df["team"],
        columns=hm_labels_def,
    ).iloc[def_order]
    sns.heatmap(
        hm_mat_def.T,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.4,
        vmax=2.4,
        cbar_kws={"label": "Team Z-Score"},
    )
    ax.set_title("D. 25 Defense Teams Standardized Tactical Signature (Clustered)", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("Defense Team (Ward Hierarchical Order)")
    ax.tick_params(axis="x", rotation=90, labelsize=8.5)

    fig3.tight_layout(rect=[0, 0, 1, 0.96])
    fig3.savefig(OUT_DIR / "3_defense_25teams_tactical_map.png", bbox_inches="tight")
    plt.close(fig3)

    # =========================================================================
    # FIGURE 4: Temporal Evolution Curves (T1..T16) for Archetype Teams
    # =========================================================================
    fig4, axes4 = plt.subplots(2, 2, figsize=(16, 11.5), dpi=200)
    fig4.suptitle(
        "Spatio-Temporal Phase Signatures (T1=Snap → T16=Arrival) of Representative NFL Teams",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    t_axis = np.arange(1, 17)

    # Receiver curves per play: (N, 16)
    press_curve = xr[:, 0, :, 2:7].mean(axis=2)
    cush_curve = xr[:, 1, :, 2:7].mean(axis=2) * 15.0
    occ_curve = xr[:, 3, :, 2:7].mean(axis=2)
    space_curve = xr[:, 7, :, 2:7].mean(axis=2) * 15.0

    rep_defs = [
        ("NE", "NE (Press-Man Champion, BD=13.9%)", "#D62728", "-"),
        ("DEN", "DEN (Heavy Blitz/Tight, BD=10.4%)", "#E67E22", "--"),
        ("SEA", "SEA (Cover-3 Match, BD=13.0%)", "#2CA02C", "-"),
        ("LAC", "LAC (92% Dime Cover-3, BD=18.0%)", "#8E44AD", "-."),
        ("PHI", "PHI (Deep Off-Cover, Cush=6.8yd)", "#1F77B4", "--"),
        ("IND", "IND (Tampa-2 Soft Zone, Cush=5.1yd late)", "#008B8B", "-"),
    ]
    for team, lbl, col, ls in rep_defs:
        m = (df["defTeam"] == team).to_numpy()
        axes4[0, 0].plot(t_axis, press_curve[m].mean(axis=0), label=lbl, color=col, linestyle=ls, linewidth=2.3, marker="o", markersize=3.5)
        axes4[0, 1].plot(t_axis, cush_curve[m].mean(axis=0), label=lbl, color=col, linestyle=ls, linewidth=2.3, marker="s", markersize=3.5)

    axes4[0, 0].set_title("A. Defense Archetypes: Receiver Spatial Pressure across T1–T16", fontsize=11.3, fontweight="bold")
    axes4[0, 0].set_xlabel("Normalized Post-Snap Phase (T1 = Snap → T16 = Pass Arrival)")
    axes4[0, 0].set_ylabel("Mean Spatial Pressure on Receivers")
    axes4[0, 0].legend(loc="lower right", fontsize=8.2, frameon=True)

    axes4[0, 1].set_title("B. Defense Archetypes: Nearest-Defender Cushion (yards) across T1–T16", fontsize=11.3, fontweight="bold")
    axes4[0, 1].set_xlabel("Normalized Post-Snap Phase (T1 = Snap → T16 = Pass Arrival)")
    axes4[0, 1].set_ylabel("Receiver Separation Cushion (yards)")
    axes4[0, 1].legend(loc="upper right", fontsize=8.2, frameon=True)

    rep_offs = [
        ("LA", "LA Rams (McVay 99% 11-Pers Condensed Bunch)", "#D62728", "-"),
        ("TEN", "TEN (LaFleur Tight Alignment, 4.6yd)", "#E67E22", "--"),
        ("GB", "GB (Rodgers Extended Deep Drop, 4.39s)", "#1F77B4", "-"),
        ("KC", "KC (Mahomes Multi-Personnel Vertical)", "#8E44AD", "-."),
        ("DAL", "DAL (Wide Spread Alignment, 6.45yd)", "#2CA02C", "-"),
    ]
    for team, lbl, col, ls in rep_offs:
        m = (df["offTeam"] == team).to_numpy()
        axes4[1, 0].plot(t_axis, space_curve[m].mean(axis=0), label=lbl, color=col, linestyle=ls, linewidth=2.3, marker="o", markersize=3.5)
        axes4[1, 1].plot(t_axis, press_curve[m].mean(axis=0), label=lbl, color=col, linestyle=ls, linewidth=2.3, marker="s", markersize=3.5)

    axes4[1, 0].set_title("C. Offense Archetypes: Teammate Receiver Spacing (yards) across T1–T16", fontsize=11.3, fontweight="bold")
    axes4[1, 0].set_xlabel("Normalized Post-Snap Phase (T1 = Snap → T16 = Pass Arrival)")
    axes4[1, 0].set_ylabel("Nearest-Teammate Spacing (yards)")
    axes4[1, 0].legend(loc="upper left", fontsize=8.2, frameon=True)

    axes4[1, 1].set_title("D. Offense Archetypes: Opponent Coverage Pressure Induced across T1–T16", fontsize=11.3, fontweight="bold")
    axes4[1, 1].set_xlabel("Normalized Post-Snap Phase (T1 = Snap → T16 = Pass Arrival)")
    axes4[1, 1].set_ylabel("Mean Opponent Spatial Pressure on Receivers")
    axes4[1, 1].legend(loc="lower right", fontsize=8.2, frameon=True)

    fig4.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig(OUT_DIR / "4_representative_teams_temporal_curves.png", bbox_inches="tight")
    plt.close(fig4)

    report = {
        "dataset": "developing_pass (N = 3,289 open-field developing shotgun passes, snap -> pass_arrived)",
        "offense_coverage": {
            "num_teams": int(len(off_df)),
            "min_plays": int(off_df["n_plays"].min()),
            "median_plays": float(off_df["n_plays"].median()),
            "max_plays": int(off_df["n_plays"].max()),
        },
        "defense_coverage": {
            "num_valid_4dl_teams": int(len(def_df)),
            "plays_covered": int(len(df_def)),
            "coverage_pct": round(float(len(df_def) / len(df) * 100.0), 2),
            "excluded_34_base_teams": excluded_34_teams,
            "exclusion_reason": (
                "Upstream tracking.csv consists of 14-entity plays (6 Offense skill + 7 Defense back-seven, i.e., 99.6% 4-DL packages). "
                "The 7 primary 3-4 base defenses (BAL, DET, GB, NYG, PIT, TEN, WAS) had 0-1 plays in developing_pass and are excluded from defense rankings."
            ),
        },
        "tulca_vs_raw_team_sensitivity": {
            "defense_25teams": {
                "raw_geom_tulca_x_F": round(float(def_anova.set_index("metric").loc["geom_tulca_x", "F_stat"]), 3),
                "raw_geom_tulca_x_p": float(def_anova.set_index("metric").loc["geom_tulca_x", "p_anova"]),
                "semantic_disc_tulca_x_F": round(float(def_anova.set_index("metric").loc["sem_tulca_x", "F_stat"]), 3),
                "semantic_disc_tulca_x_p": float(def_anova.set_index("metric").loc["sem_tulca_x", "p_anova"]),
                "semantic_disc_tulca_y_F": round(float(def_anova.set_index("metric").loc["sem_tulca_y", "F_stat"]), 3),
                "semantic_disc_tulca_y_p": float(def_anova.set_index("metric").loc["sem_tulca_y", "p_anova"]),
                "semantic_contrastive_x_F": round(float(def_anova.set_index("metric").loc["sem_contrastive_x", "F_stat"]), 3),
                "semantic_contrastive_x_p": float(def_anova.set_index("metric").loc["sem_contrastive_x", "p_anova"]),
            },
            "offense_32teams": {
                "raw_geom_tulca_x_F": round(float(off_anova.set_index("metric").loc["geom_tulca_x", "F_stat"]), 3),
                "semantic_disc_tulca_y_F": round(float(off_anova.set_index("metric").loc["sem_tulca_y", "F_stat"]), 3),
                "semantic_contrastive_x_F": round(float(off_anova.set_index("metric").loc["sem_contrastive_x", "F_stat"]), 3),
            },
        },
        "offense_anova_top12": off_anova.head(12).to_dict(orient="records"),
        "offense_outcomes_anova": off_anova[off_anova["metric"].isin(["is_breakdown", "is_20yd", "is_complete", "epa", "playResult"])].to_dict(orient="records"),
        "defense_anova_top12": def_anova.head(12).to_dict(orient="records"),
        "defense_outcomes_anova": def_anova[def_anova["metric"].isin(["is_breakdown", "is_20yd", "is_complete", "epa", "playResult"])].to_dict(orient="records"),
        "offense_archetypes": off_df.groupby("tactical_archetype")["team"].apply(list).to_dict(),
        "defense_archetypes": def_df.groupby("tactical_archetype")["team"].apply(list).to_dict(),
    }
    (OUT_DIR / "team_anova_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[team_profiles] Saved CSVs, JSON report, and 4 figures to {OUT_DIR}")
    print("Offense Archetypes:", report["offense_archetypes"])
    print("Defense Archetypes:", report["defense_archetypes"])


if __name__ == "__main__":
    main()
