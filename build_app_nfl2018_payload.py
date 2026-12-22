"""
Build the precomputed payload for Discovery Studio "Tab 5: 2018 NFL Official Stats Verification".

Outputs `outputs/app_nfl2018/payload.json` containing:
  - Team-level tables (defense N>=18 plays, offense all 32) of pure Proposed-Method scores vs
    Raw (x,y,s)+TULCA scores vs observed box-score rates, joined to official 2018 NFL stats.
  - Full metric x stat correlation matrices with Pearson r/p, Spearman rho, and Benjamini-Hochberg q
    (multiple-comparison correction across the whole matrix per perspective).
  - A strict out-of-time re-test of the "Weeks 1-8 -> Weeks 9-17" finding where TULCA + classifier
    are fit ONLY on Weeks 1-8 plays (the SSL encoder itself is label-free but saw all-season tracking).
  - Play-level scores for the No-Blitz (N=2,492) and Strict 11p-vs-Nickel (N=1,602) populations so
    the app can list/replay plays per team.
  - Strict 11p-vs-Nickel study summary (slot validity, 5-model benchmark, hidden-bust stats).

Run:
  /home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/build_app_nfl2018_payload.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorly as tl
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from tulca import TULCA

from noblitz_comprehensive_experiments import prepare_graph_tensors
from proposed_method_2018_discoveries import load_2018_official_stats, load_submodel_scores
from tulca_analysis import standardize_mode0

BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/app_nfl2018"


def oof_tulca_prob(X: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(np.zeros(len(y)), y):
        X_tr, X_te, _ = standardize_mode0(X[tr], X[te])
        gb = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
        tm = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb, gamma_b=gb)
        Z_tr = tm.fit_transform(X_tr, y[tr])
        Z_te = tm.transform(X_te)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(tl.unfold(Z_tr, 0), y[tr])
        out[te] = clf.predict_proba(tl.unfold(Z_te, 0))[:, 1]
    return out


def corr(a, b) -> dict:
    s = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(s) < 6 or s["a"].std() == 0 or s["b"].std() == 0:
        return {"r": None, "p": None, "rho": None, "n": int(len(s))}
    r, p = stats.pearsonr(s["a"], s["b"])
    rho, _ = stats.spearmanr(s["a"], s["b"])
    return {"r": round(float(r), 4), "p": float(p), "rho": round(float(rho), 4), "n": int(len(s))}


def bh_q(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out.tolist()


def corr_matrix(df: pd.DataFrame, metrics: list, stat_keys: list) -> dict:
    cells, pvals, keys = {}, [], []
    for mk, _, _ in metrics:
        cells[mk] = {}
        for sk, _ in stat_keys:
            c = corr(df[mk], df[sk])
            cells[mk][sk] = c
            if c["p"] is not None:
                pvals.append(c["p"])
                keys.append((mk, sk))
    for (mk, sk), q in zip(keys, bh_q(pvals)):
        cells[mk][sk]["q"] = float(q)
    return {"cells": cells, "num_tests": len(pvals)}


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if (v is None or math.isnan(float(v))) else round(float(v), 5)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def rows_of(df: pd.DataFrame, cols: list) -> list:
    return [{c: clean(r[c]) for c in cols} for _, r in df[cols].iterrows()]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_2018 = load_2018_official_stats()
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv")

    nb_arr = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
    nb_pre = BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz"
    nb_dir = BASE_DIR / "outputs/noblitz_suite"

    print("[1/5] Loading No-Blitz submodels + OOF scores ...")
    m_full = load_submodel_scores(nb_arr, "full_14", nb_dir / "full_14", compute_oof=True)
    m_pre = load_submodel_scores(nb_pre, "prethrow_14", nb_dir / "prethrow_14")
    m_def = load_submodel_scores(nb_arr, "defense_ball_8", nb_dir / "defense_ball_8")
    m_off = load_submodel_scores(nb_arr, "offense_ball_7", nb_dir / "offense_ball_7")
    m_out5 = load_submodel_scores(nb_arr, "outside_5", nb_dir / "outside_5")
    m_in9 = load_submodel_scores(nb_arr, "inside_9", nb_dir / "inside_9")
    m_nob = load_submodel_scores(nb_arr, "players_only_13", nb_dir / "players_only_13")

    df = pd.DataFrame(
        {
            "gameId": m_full["game_ids"].astype(np.int64),
            "playId": m_full["play_ids"].astype(np.int64),
            "y": m_full["y"],
            "oof_ai": m_full["oof_ai"],
            "oof_raw": m_full["oof_raw"],
            "ai_cont": m_full["sem_cont_z"],
            "raw_disc": m_full["raw_disc_z"],
            "def_only_ai": m_def["sem_disc_z"],
            "def_only_raw": m_def["raw_disc_z"],
            "off_only_ai": m_off["sem_disc_z"],
            "off_only_raw": m_off["raw_disc_z"],
            "out5_ai": m_out5["sem_disc_z"],
            "out5_raw": m_out5["raw_disc_z"],
            "in9_ai": m_in9["sem_disc_z"],
            "in9_raw": m_in9["raw_disc_z"],
            "noball_ai": m_nob["sem_disc_z"],
            "noball_raw": m_nob["raw_disc_z"],
            "bf_ai": m_full["sem_disc_z"] - m_pre["sem_disc_z"],
            "bf_raw": m_full["raw_disc_z"] - m_pre["raw_disc_z"],
        }
    )
    df = df.merge(
        plays_df[["gameId", "playId", "possessionTeam", "passResult", "playResult", "epa", "playDescription"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"]], on="gameId", how="left")
    df["offTeam"] = df["possessionTeam"]
    df["defTeam"] = np.where(df["possessionTeam"] == df["homeTeamAbbr"], df["visitorTeamAbbr"], df["homeTeamAbbr"])
    df["is_inc"] = (df["passResult"] == "I").astype(int)

    # Row indices in the app's No-Blitz population (= npz order)
    nb_npz = np.load(nb_arr)
    key_nb = {(int(g), int(p)): i for i, (g, p) in enumerate(zip(nb_npz["game_ids"], nb_npz["play_ids"]))}
    df["row"] = [key_nb[(int(g), int(p))] for g, p in zip(df["gameId"], df["playId"])]

    print("[2/5] Strict 11p-vs-Nickel OOF scores ...")
    s_arr = BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz"
    s_full = load_submodel_scores(s_arr, "full_14", BASE_DIR / "outputs/strict_11p_nickel/strict_full_14", compute_oof=True)
    dfs = pd.DataFrame(
        {
            "gameId": s_full["game_ids"].astype(np.int64),
            "playId": s_full["play_ids"].astype(np.int64),
            "y": s_full["y"],
            "s_oof_ai": s_full["oof_ai"],
            "s_oof_raw": s_full["oof_raw"],
        }
    ).merge(
        plays_df[["gameId", "playId", "possessionTeam", "passResult", "playResult", "epa", "playDescription"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"]], on="gameId", how="left")
    dfs["offTeam"] = dfs["possessionTeam"]
    dfs["defTeam"] = np.where(dfs["possessionTeam"] == dfs["homeTeamAbbr"], dfs["visitorTeamAbbr"], dfs["homeTeamAbbr"])
    s_npz = np.load(s_arr)
    key_s = {(int(g), int(p)): i for i, (g, p) in enumerate(zip(s_npz["game_ids"], s_npz["play_ids"]))}
    dfs["row"] = [key_s[(int(g), int(p))] for g, p in zip(dfs["gameId"], dfs["playId"])]

    print("[3/5] Strict out-of-time re-test (TULCA fit on Weeks 1-8 only) ...")
    b_nb = prepare_graph_tensors(nb_arr, "full_14")
    X_sem = np.load(nb_dir / "full_14/semantic_4d_tensor.npz")["X_semantic"].astype(np.float32)
    X_geom = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    # Align tensors (prepare_graph_tensors order == tulca_results order == df order)
    assert np.array_equal(b_nb["game_ids"].astype(np.int64), df["gameId"].to_numpy())
    w_mask = (df["week"] <= 8).to_numpy()
    y_w = df["y"].to_numpy()[w_mask]
    oot_ai = oof_tulca_prob(X_sem[w_mask], y_w)
    oot_raw = oof_tulca_prob(X_geom[w_mask], y_w)
    dw = df.loc[w_mask, ["defTeam", "y", "epa", "oof_ai", "oof_raw", "ai_cont"]].copy()
    dw["oot_ai"] = oot_ai
    dw["oot_raw"] = oot_raw
    w1 = dw.groupby("defTeam").agg(
        n_w1=("y", "count"),
        obs_bd_w1=("y", "mean"),
        obs_epa_w1=("epa", "mean"),
        insample_ai_w1=("oof_ai", "mean"),
        insample_raw_w1=("oof_raw", "mean"),
        insample_cont_w1=("ai_cont", "mean"),
        oot_ai_w1=("oot_ai", "mean"),
        oot_raw_w1=("oot_raw", "mean"),
    ).reset_index().rename(columns={"defTeam": "team"})
    w1 = w1[w1["n_w1"] >= 15].merge(
        full_2018[["team", "wins_w1_8", "wins_w9_17", "wins_2018", "playoff_team"]], on="team"
    )
    w1_tests = {}
    for k, lbl in [
        ("obs_bd_w1", "W1-8 実測崩壊率"),
        ("obs_epa_w1", "W1-8 実測 被EPA"),
        ("wins_w1_8", "W1-8 実際の勝数"),
        ("insample_raw_w1", "生座標TULCA (全シーズン学習)"),
        ("insample_ai_w1", "提案AI (全シーズン学習・旧集計)"),
        ("insample_cont_w1", "提案 対照軸 (全シーズン学習・旧集計)"),
        ("oot_raw_w1", "生座標TULCA (W1-8のみで学習)"),
        ("oot_ai_w1", "提案AI (W1-8のみで学習・厳密版)"),
    ]:
        w1_tests[k] = {
            "label": lbl,
            "wins_w9_17": corr(w1[k], w1["wins_w9_17"]),
            "playoff_team": corr(w1[k], w1["playoff_team"]),
        }

    print("[4/5] Team tables & correlation matrices ...")
    inc = df[df["is_inc"] == 1]
    def_t = df.groupby("defTeam").agg(
        n=("y", "count"),
        obs_bd=("y", "mean"),
        oof_ai=("oof_ai", "mean"),
        oof_raw=("oof_raw", "mean"),
        ai_cont=("ai_cont", "mean"),
        raw_disc=("raw_disc", "mean"),
        def_only_ai=("def_only_ai", "mean"),
        def_only_raw=("def_only_raw", "mean"),
        bf_ai=("bf_ai", "mean"),
        bf_raw=("bf_raw", "mean"),
    ).reset_index().rename(columns={"defTeam": "team"})
    inc_def = inc.groupby("defTeam").agg(inc_ai=("oof_ai", "mean"), inc_raw=("oof_raw", "mean"), n_inc=("y", "count"))
    def_t = def_t.merge(inc_def, left_on="team", right_index=True, how="left")
    s_inc = dfs[dfs["passResult"] == "I"]
    s_def = dfs.groupby("defTeam").agg(n_11p=("y", "count"), s_obs_bd=("y", "mean")).merge(
        s_inc.groupby("defTeam").agg(s_inc_ai=("s_oof_ai", "mean"), s_inc_raw=("s_oof_raw", "mean")),
        left_index=True,
        right_index=True,
        how="left",
    )
    def_t = def_t.merge(s_def, left_on="team", right_index=True, how="left")
    def_t.loc[def_t["n_11p"].fillna(0) < 15, ["s_obs_bd", "s_inc_ai", "s_inc_raw"]] = np.nan
    def_t = def_t[def_t["n"] >= 18].merge(full_2018, on="team", how="left")

    off_t = df.groupby("offTeam").agg(
        n=("y", "count"),
        obs_bd=("y", "mean"),
        oof_ai=("oof_ai", "mean"),
        oof_raw=("oof_raw", "mean"),
        out5_ai=("out5_ai", "mean"),
        out5_raw=("out5_raw", "mean"),
        in9_ai=("in9_ai", "mean"),
        in9_raw=("in9_raw", "mean"),
        noball_ai=("noball_ai", "mean"),
        noball_raw=("noball_raw", "mean"),
        off_only_ai=("off_only_ai", "mean"),
        off_only_raw=("off_only_raw", "mean"),
        def_only_ai_vs=("def_only_ai", "mean"),
    ).reset_index().rename(columns={"offTeam": "team"})
    off_t["off_adv_ai"] = off_t["off_only_ai"] - off_t["def_only_ai_vs"]
    off_t = off_t.merge(
        inc.groupby("offTeam").agg(inc_ai=("oof_ai", "mean"), inc_raw=("oof_raw", "mean")),
        left_on="team",
        right_index=True,
        how="left",
    ).merge(full_2018, on="team", how="left")

    DEF_METRICS = [
        ("def_only_ai", "提案: 守備+球のみモデル スコア", "proposed"),
        ("def_only_raw", "生座標TULCA: 守備+球のみ", "raw"),
        ("inc_ai", "提案: 0yd不成功パスの隠れ崩壊リスク", "proposed"),
        ("inc_raw", "生座標TULCA: 0yd不成功パスのリスク", "raw"),
        ("oof_ai", "提案: OOF崩壊リスク (全プレー平均)", "proposed"),
        ("oof_raw", "生座標TULCA: OOF崩壊リスク", "raw"),
        ("ai_cont", "提案: 対照TULCA第1軸", "proposed"),
        ("raw_disc", "生座標TULCA: 判別第1軸", "raw"),
        ("bf_ai", "提案: ボール滞空中のスコア変化 ΔZ", "proposed"),
        ("bf_raw", "生座標TULCA: 滞空中ΔZ", "raw"),
        ("s_inc_ai", "提案(11p×Nickel固定): 0yd不成功リスク", "proposed"),
        ("s_inc_raw", "生座標(11p×Nickel固定): 0yd不成功リスク", "raw"),
        ("obs_bd", "実測: 崩壊率 (非ブリッツ標本)", "baseline"),
        ("s_obs_bd", "実測: 崩壊率 (11p×Nickel標本)", "baseline"),
    ]
    DEF_STATS = [
        ("wins_2018", "2018 年間勝数"),
        ("playoff_team", "プレーオフ進出 (1/0)"),
        ("playoff_wins", "プレーオフ勝利数"),
        ("pa_2018", "年間総失点 PA"),
        ("def_pass_epa_2018", "被パスEPA/プレー"),
        ("def_cpoe_allowed_2018", "被CPOE (%)"),
        ("def_int_rate_2018", "INT率 (守備)"),
        ("def_sack_rate_2018", "サック率 (守備)"),
        ("def_deep_epa_2018", "被ディープパスEPA"),
        ("def_mid_epa_2018", "被中央パスEPA"),
        ("def_out_epa_2018", "被外側パスEPA"),
        ("wins_w9_17", "後半戦(W9-17)勝数"),
    ]
    OFF_METRICS = [
        ("out5_ai", "提案: 外側5体モデル スコア", "proposed"),
        ("out5_raw", "生座標TULCA: 外側5体", "raw"),
        ("in9_ai", "提案: 内側9体モデル スコア", "proposed"),
        ("in9_raw", "生座標TULCA: 内側9体", "raw"),
        ("noball_ai", "提案: ボール除外13体 スコア", "proposed"),
        ("noball_raw", "生座標TULCA: ボール除外13体", "raw"),
        ("off_only_ai", "提案: 攻撃+球のみ スコア", "proposed"),
        ("off_only_raw", "生座標TULCA: 攻撃+球のみ", "raw"),
        ("off_adv_ai", "提案: 攻撃のみ − 守備のみ 差", "proposed"),
        ("oof_ai", "提案: OOF崩壊創出スコア", "proposed"),
        ("oof_raw", "生座標TULCA: OOF崩壊創出", "raw"),
        ("inc_ai", "提案: 0yd不成功時の崩壊創出リスク", "proposed"),
        ("obs_bd", "実測: 崩壊創出率", "baseline"),
    ]
    OFF_STATS = [
        ("wins_2018", "2018 年間勝数"),
        ("playoff_team", "プレーオフ進出 (1/0)"),
        ("playoff_wins", "プレーオフ勝利数"),
        ("pf_2018", "年間総得点 PF"),
        ("off_pass_epa_2018", "パスEPA/プレー"),
        ("off_cpoe_2018", "QB CPOE (%)"),
        ("off_int_rate_2018", "被INT率"),
        ("off_deep_epa_2018", "ディープパスEPA"),
        ("off_out_epa_2018", "外側パスEPA"),
        ("off_mid_epa_2018", "中央パスEPA"),
        ("off_explosive20_2018", "20yd+プレー率"),
    ]

    def_cols = ["team", "n", "n_inc", "n_11p"] + [m for m, _, _ in DEF_METRICS] + [s for s, _ in DEF_STATS] + ["wins_w1_8"]
    off_cols = ["team", "n"] + [m for m, _, _ in OFF_METRICS] + [s for s, _ in OFF_STATS]

    discoveries = [
        {
            "id": "d1",
            "title": "守備+球のみモデル → 2018年間勝数",
            "persp": "defense",
            "x": "def_only_ai",
            "x_raw": "def_only_raw",
            "x_base": "obs_bd",
            "y": "wins_2018",
            "note": "攻撃選手の座標を一切入力しないモデル。対戦相手の強弱の影響を受けにくい。",
        },
        {
            "id": "d2",
            "title": "0yd不成功パスの隠れ崩壊リスク → 2018年間勝数",
            "persp": "defense",
            "x": "inc_ai",
            "x_raw": "inc_raw",
            "x_base": "obs_bd",
            "y": "wins_2018",
            "note": "記録上はどれも0ヤードの不成功パスでも、相手QBのミスで助かっただけの守備崩壊を区別する。",
        },
        {
            "id": "d3",
            "title": "人員固定 (11p×Nickel) 0yd不成功リスク → 2018年間勝数",
            "persp": "defense",
            "x": "s_inc_ai",
            "x_raw": "s_inc_raw",
            "x_base": "s_obs_bd",
            "y": "wins_2018",
            "note": "パーソネル差を0%にした母集団。パーソネル使用率では説明できないことの確認。",
        },
        {
            "id": "d4",
            "title": "ボール滞空中のスコア変化 ΔZ → 被CPOE",
            "persp": "defense",
            "x": "bf_ai",
            "x_raw": "bf_raw",
            "x_base": "obs_bd",
            "y": "def_cpoe_allowed_2018",
            "note": "投球後にパスコースを閉じた守備ほど、相手QBの期待完了率超過が低い。",
        },
        {
            "id": "d5",
            "title": "対照TULCA第1軸 → 年間総失点",
            "persp": "defense",
            "x": "ai_cont",
            "x_raw": "raw_disc",
            "x_base": "obs_bd",
            "y": "pa_2018",
            "note": "教師なし対照軸（チーム間の守備スタイル差）と失点の関係。",
        },
        {
            "id": "d6",
            "title": "攻撃 外側5体モデル → 2018年間勝数",
            "persp": "offense",
            "x": "out5_ai",
            "x_raw": "out5_raw",
            "x_base": "obs_bd",
            "y": "wins_2018",
            "note": "QB + 外WR2名 + 外CB2名だけのモデル。CPOE・外側/ディープパスEPAとも正相関。",
        },
        {
            "id": "d7",
            "title": "攻撃 ボール除外13体 → ディープパスEPA",
            "persp": "offense",
            "x": "noball_ai",
            "x_raw": "noball_raw",
            "x_base": "obs_bd",
            "y": "off_deep_epa_2018",
            "note": "ボールを見ない13選手の配置・動きだけで、ディープパスの効率と関係。",
        },
    ]
    for d in discoveries:
        src = def_t if d["persp"] == "defense" else off_t
        d["proposed"] = corr(src[d["x"]], src[d["y"]])
        d["raw"] = corr(src[d["x_raw"]], src[d["y"]])
        d["baseline"] = corr(src[d["x_base"]], src[d["y"]])

    def_mat = corr_matrix(def_t, DEF_METRICS, DEF_STATS)
    off_mat = corr_matrix(off_t, OFF_METRICS, OFF_STATS)
    for d in discoveries:
        mat = def_mat if d["persp"] == "defense" else off_mat
        d["proposed"]["q"] = mat["cells"][d["x"]][d["y"]].get("q")
        d["proposed"]["num_tests"] = mat["num_tests"]

    print("[5/5] Play-level lists & strict study summary ...")
    play_cols = ["row", "gameId", "playId", "offTeam", "defTeam", "week", "passResult", "playResult", "epa", "y",
                 "oof_ai", "oof_raw", "def_only_ai", "bf_ai", "out5_ai"]
    nb_plays = []
    for _, r in df[play_cols + ["playDescription"]].iterrows():
        nb_plays.append(
            [int(r["row"]), str(r["offTeam"]), str(r["defTeam"]), int(r["week"]), str(r["passResult"]),
             float(r["playResult"]), round(float(r["epa"]), 2), int(r["y"]),
             round(float(r["oof_ai"]), 3), round(float(r["oof_raw"]), 3),
             round(float(r["def_only_ai"]), 3), round(float(r["bf_ai"]), 3), round(float(r["out5_ai"]), 3),
             str(r["playDescription"])[:150]]
        )
    s_plays = []
    for _, r in dfs.iterrows():
        s_plays.append(
            [int(r["row"]), str(r["offTeam"]), str(r["defTeam"]), int(r["week"]), str(r["passResult"]),
             float(r["playResult"]), round(float(r["epa"]), 2), int(r["y"]),
             round(float(r["s_oof_ai"]), 3), round(float(r["s_oof_raw"]), 3), None, None, None,
             str(r["playDescription"])[:150]]
        )

    srep = json.loads((BASE_DIR / "outputs/strict_11p_nickel/strict_11p_nickel_report.json").read_text())
    models = []
    for k, v in srep["models_5fold_summary"].items():
        cv = v["breakdown_cv5"]
        raw = cv.get("Raw (x,y,s) + TULCA", {})
        rule = next((cv[c] for c in cv if c.startswith("Rule")), {})
        sem = cv.get("Semantic AI(32d) + TULCA", {})
        models.append(
            {
                "id": k,
                "num_nodes": v["num_nodes"],
                "raw_roc": raw.get("roc_auc_mean"),
                "rule_roc": rule.get("roc_auc_mean"),
                "sem_roc": sem.get("roc_auc_mean"),
                "raw_noise_roc": raw.get("noisy_shift_roc_auc_mean"),
                "sem_noise_roc": sem.get("noisy_shift_roc_auc_mean"),
                "raw_fisher": raw.get("fisher_2d_mean"),
                "rule_fisher": rule.get("fisher_2d_mean"),
                "sem_fisher": sem.get("fisher_2d_mean"),
                "top_corr": v.get("top_axis_physical_correlations", {}),
            }
        )
    hb = dict(srep["hidden_breakdown_incomplete_validity"])
    samples = hb.pop("sample_hidden_breakdowns", [])
    for s in samples:
        k = (int(s["gameId"]), int(s["playId"]))
        s["row"] = key_s.get(k)

    payload = {
        "caveats": [
            "チーム単位の相関は N=21〜32 と小標本です。表示している p 値は単一検定の値で、q 値は各視点の全指標×全スタッツ行列での Benjamini-Hochberg 補正値です。",
            "一覧の多くは多数の組み合わせを探索して見つかったものです（探索的）。q ≥ 0.10 のものは仮説として扱ってください。",
            "『前半戦→後半戦』の旧集計は全シーズンで学習したTULCAのOOFスコアを使っていました。厳密版（W1-8のプレーだけでTULCA・分類器を学習）も並べて表示しています。SSLエンコーダ自体はラベルを使いませんが、全シーズンの軌跡で学習済みです。",
            "被CPOE・EPA等は nflverse (nflfastR) 2018 プレイバイプレイのレギュラーシーズン全パスプレーから算出しています。",
        ],
        "discoveries": discoveries,
        "defense": {
            "metrics": DEF_METRICS,
            "stats": DEF_STATS,
            "rows": rows_of(def_t, [c for c in def_cols if c in def_t.columns]),
            "matrix": def_mat,
        },
        "offense": {
            "metrics": OFF_METRICS,
            "stats": OFF_STATS,
            "rows": rows_of(off_t, [c for c in off_cols if c in off_t.columns]),
            "matrix": off_mat,
        },
        "w1_8": {
            "rows": rows_of(w1, list(w1.columns)),
            "tests": w1_tests,
        },
        "plays_fields": ["row", "off", "def", "week", "pr", "yds", "epa", "bd", "ai", "raw", "def_only", "bf", "out5", "desc"],
        "plays": {"noblitz": nb_plays, "strict11p": s_plays},
        "strict_study": {
            "population": srep["population"],
            "num_plays": srep["num_plays"],
            "num_breakdowns": srep["num_breakdowns"],
            "slot_validity": srep["slot_position_validity"],
            "models": models,
            "hidden_bust": hb,
            "hidden_bust_samples": samples,
            "man_vs_zone": srep.get("pure_425_man_vs_zone_tulca"),
        },
        "figures": [
            {"key": "p1", "title": "提案手法単体: 将来予測・守備の新発見", "file": "outputs/nfl2018_proposed_discoveries/1_proposed_method_future_and_defense_discoveries.png"},
            {"key": "p2", "title": "提案手法単体: 人員固定・攻撃空間モデル", "file": "outputs/nfl2018_proposed_discoveries/2_proposed_method_spatial_and_noball_discoveries.png"},
            {"key": "v1", "title": "2018年公式成績比較: 守備", "file": "outputs/nfl2018_validation/1_nfl2018_defense_real_stats_discoveries.png"},
            {"key": "v2", "title": "2018年公式成績比較: 攻撃", "file": "outputs/nfl2018_validation/2_nfl2018_offense_real_stats_discoveries.png"},
            {"key": "s1", "title": "11p×Nickel 厳密統制: 妥当性検証", "file": "outputs/strict_11p_nickel/1_strict_validity_verification.png"},
            {"key": "s2", "title": "11p×Nickel 厳密統制: 実プレー軌跡照合", "file": "outputs/strict_11p_nickel/2_real_play_trajectory_validity.png"},
            {"key": "s3", "title": "11p×Nickel 厳密統制: チーム差の発見", "file": "outputs/strict_11p_nickel/3_strict_homogeneous_team_discoveries.png"},
        ],
    }
    (OUT_DIR / "payload.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=clean))
    print(f"[DONE] {OUT_DIR / 'payload.json'}")
    print("W1-8 strict out-of-time test:")
    for k, v in w1_tests.items():
        print(f"  {v['label']:32s} -> W9-17 wins r={v['wins_w9_17']['r']} p={v['wins_w9_17']['p']:.4f} | playoff r={v['playoff_team']['r']} p={v['playoff_team']['p']:.4f}")
    print("Discoveries (proposed r, p, BH q / raw r):")
    for d in discoveries:
        print(f"  {d['title']}: r={d['proposed']['r']} p={d['proposed']['p']:.4f} q={d['proposed']['q']:.3f} | raw r={d['raw']['r']}")


if __name__ == "__main__":
    main()
