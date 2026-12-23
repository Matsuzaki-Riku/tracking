"""
SA-TDGFormer × 4th-Order TULCA Discovery & Verification Studio (`noblitz_discovery_app.py`).

Interactive web application allowing visual verification of all experimental findings:
  1. [Tab 1: 5 Novel Findings & 13 SSL Models Explorer]
     - Instant side-by-side comparison of Semantic AI + TULCA vs Raw (x,y,s) + TULCA 2D spaces
     - 1-click presets for the 5 Novel Findings (Mask vs DAE decoupling, Pre-Throw 2.7s & Ball Removal,
       Inside vs Outside, Defense-Only vs Offense-Only, Hidden High-Level Metrics & Completions-Only)
     - Mode weights (M_pos, M_time), Physical Tactical Correlations r, and synchronized Field Trajectory
       Playback that automatically highlights/masks the active entities & pre-throw cutoff!
  2. [Tab 2: Live 4th-Order Subtensor TULCA & Label-Switching Lab]
     - Real-time TULCA recomputation across No-Blitz (N=2,492) & Developing Pass (N=3,289)
     - Supports switching comparative labels on the fly:
         * Defensive Breakdown (EPA>=1.5 or 20+yd)
         * Strict 20+ Yard Gain
         * Press-Man Teams (NE/DEN/KC) vs Soft-Zone/Dime Teams (IND/LAC/PHI) [6.46x separation!]
         * 3rd & 6+ Pass Alert vs 1st Down
         * Custom Team-vs-Rest (any Offense or Defense team vs rest of NFL!)
     - Team filters, completion filter, position/time/feature subtensor slicing, TULCA weights.
  3. [Tab 3: NFL 32 Offense & 25 Defense Team Tactical Explorer]
     - Outcome vs Process ANOVA variance explained (eta^2) chart
     - Interactive team scatter plot with selectable X/Y axes & tactical archetypes
     - Multi-team T1..T16 temporal curve comparison (Spatial Pressure, Defender Cushion, Receiver Spacing)
       + click any team to browse and animate its plays!
  4. [Tab 4: Master 16-Experiment Quantitative Benchmark Matrix]
     - Sortable master benchmark table linked directly to Tab 1 interactive inspection.

Run:
  /home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/noblitz_discovery_app.py --port 8510
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorly as tl
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tulca import TULCA


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
SUITE_DIR = BASE_DIR / "outputs/noblitz_suite"
STRICT_DIR = BASE_DIR / "outputs/strict_11p_nickel"
APP_NFL2018_PATH = BASE_DIR / "outputs/app_nfl2018/payload.json"
TACTIC_LABELED_DIR = BASE_DIR / "data/tactic_labeled"
STATIC_DIR = BASE_DIR / "static"

OFF_FORM_CHOICES = ["3x1_Trips", "2x2_Balanced", "Condensed_Bunch", "Other"]
DEF_SHELL_CHOICES = [
    "1High_Press (Cov1/P3)",
    "1High_Off (Cov3)",
    "2High_Press (Cov2)",
    "2High_Off (Cov4/T2)",
    "1-High",
    "2-High",
]

FIGURES_TAB6 = [
    {"key": "rpu_1", "group": "人数削減UMAP", "title": "No-Blitz 人数削減 UMAP (V=14→5)", "file": "outputs/reduced_players_umap/1_noblitz_reduced_players_umap_grid.png"},
    {"key": "rpu_2", "group": "人数削減UMAP", "title": "Strict 11p×Nickel 人数削減 UMAP", "file": "outputs/reduced_players_umap/2_strict_11p_nickel_reduced_umap.png"},
    {"key": "rpu_3", "group": "人数削減UMAP", "title": "片側陣営 SSL vs TULCA+UMAP", "file": "outputs/reduced_players_umap/3_single_side_ssl_vs_tulca_umap.png"},
    {"key": "core_1", "group": "コアサイズ", "title": "No-Blitz Full-14 コアサイズ CP vs UMAP", "file": "outputs/core_tensor_size_study/1_noblitz_full14_core_size_cp_vs_umap.png"},
    {"key": "core_2", "group": "コアサイズ", "title": "人数削減コアサイズ CP vs UMAP", "file": "outputs/core_tensor_size_study/2_reduced_players_core_size_cp_vs_umap.png"},
    {"key": "core_3", "group": "コアサイズ", "title": "コアサイズ定量トレードオフ (3×3×3/4×4×4最適)", "file": "outputs/core_tensor_size_study/3_core_size_quantitative_tradeoffs.png"},
    {"key": "man_1", "group": "9手法多様体", "title": "3段階×9手法多様体・分解ギャラリー", "file": "outputs/manifold_comparison/1_three_stage_8methods_noblitz.png"},
    {"key": "man_2", "group": "9手法多様体", "title": "人数削減後 9手法比較", "file": "outputs/manifold_comparison/2_reduced_players_8methods_post_tulca.png"},
    {"key": "man_3", "group": "9手法多様体", "title": "Out-of-Sample & t-SNE Perplexity解析", "file": "outputs/manifold_comparison/3_out_of_sample_and_tsne_analysis.png"},
    {"key": "ml_1", "group": "16種ラベル", "title": "12種バイナリラベル比較", "file": "outputs/tulca_multilabel_study/1_binary_12labels_benchmark.png"},
    {"key": "ml_2", "group": "16種ラベル", "title": "多クラス (K=3,4) TULCA 2Dギャラリー", "file": "outputs/tulca_multilabel_study/2_multiclass_tulca_2d_gallery.png"},
    {"key": "ml_3", "group": "16種ラベル", "title": "ラベル駆動 TULCA注意シフト", "file": "outputs/tulca_multilabel_study/3_tulca_label_driven_attention_shift.png"},
]

FIGURES_TAB7 = [
    {"key": "st_1", "group": "基準(凍結SSL)", "title": "同一戦術内 成功vs失敗 ベンチマーク", "file": "outputs/same_tactic_study/1_same_tactic_benchmark.png"},
    {"key": "st_2", "group": "基準(凍結SSL)", "title": "同一戦術の成否要因 (Cohen's d)", "file": "outputs/same_tactic_study/2_why_same_tactics_succeed_or_fail.png"},
    {"key": "st_3", "group": "基準(凍結SSL)", "title": "戦術ツイン実プレー軌跡比較", "file": "outputs/same_tactic_study/3_tactical_twin_real_plays.png"},
    {"key": "dr_1", "group": "再学習(Semantic)", "title": "Angle 1: 6パラダイム再学習比較", "file": "outputs/same_tactic_deep_retrain/1_retraining_paradigms_comparison.png"},
    {"key": "dr_2", "group": "再学習(Semantic)", "title": "Angle 2&3: 時間ホライズン & 部分テンソル", "file": "outputs/same_tactic_deep_retrain/2_horizon_and_entity_attribution.png"},
    {"key": "dr_3", "group": "再学習(Semantic)", "title": "Angle 4: 転移行列 & M_pos/M_time変化", "file": "outputs/same_tactic_deep_retrain/3_cross_tactic_transfer_and_attention.png"},
    {"key": "dr_4", "group": "再学習(Semantic)", "title": "Angle 5: マッチドツイン乖離 & 2D潜空間", "file": "outputs/same_tactic_deep_retrain/4_matched_twin_divergence_and_latent.png"},
    {"key": "orig_1", "group": "元SA-TDGFormer", "title": "Angle 1: 元SA-TDGFormer vs Semantic比較", "file": "outputs/same_tactic_orig_satdgformer/1_orig_vs_semantic_paradigms.png"},
    {"key": "orig_2", "group": "元SA-TDGFormer", "title": "Angle 2&3: 元モデル ホライズン & 部分テンソル", "file": "outputs/same_tactic_orig_satdgformer/2_orig_horizons_and_entities.png"},
    {"key": "orig_3", "group": "元SA-TDGFormer", "title": "Angle 4: 元モデル 転移行列 & 注意分布", "file": "outputs/same_tactic_orig_satdgformer/3_orig_transfer_and_attention.png"},
    {"key": "orig_4", "group": "元SA-TDGFormer", "title": "Angle 5: 元モデル ツイン乖離 & 2D潜空間", "file": "outputs/same_tactic_orig_satdgformer/4_orig_twins_and_latent.png"},
]

RAW_FEAT_NAMES = ["x_rel", "y_rel", "speed_s"]

EXP_CATALOG = [
    {
        "id": "full_14",
        "group": "基準・片側陣営",
        "title": "基準: フル14体 (攻6+守7+球, 75%マスク+未来予測)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "非ブリッツ標準モデル。全指標で生座標・ルールを上回り、空間圧力・遮蔽度・詰め速度をバランス良く抽出。",
    },
    {
        "id": "no_mask_dae_14",
        "group": "新発見① マスクの役割",
        "title": "比較: マスクなし簡易DAE (mask_ratio=0.0)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "【新発見①】ROC-AUC(0.710)・2D分離度(0.153)は維持するが、空間圧力(r=0.05)・クッション相関が消失しボール幾何距離(r=+0.78)依存へ逆戻りする。",
    },
    {
        "id": "no_future_14",
        "group": "新発見① マスクの役割",
        "title": "比較: 0.8秒先未来変化(Δ)予測なし",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "現在状態のマスク復元のみ。提案フルモデルより5-Fold ROC-AUC(-0.88pt)・未知2D分離度ともに低下。",
    },
    {
        "id": "prethrow_14",
        "group": "新発見② 早期予兆・球除外",
        "title": "削減②: 投球瞬間まで (snap→pass_forward, 中央2.7秒)",
        "visible_nodes": list(range(14)),
        "traj_source": "prethrow",
        "note": "【新発見②】ボール飛行中を完全カット。生座標(Fisher 0.016)が分離不能な中、提案手法は5.74倍(0.094)で分離し、遮蔽度(+0.84)・圧力(+0.74)・クッション(-0.65)を純度100%(幾何距離|r|≦0.07)で抽出！",
    },
    {
        "id": "players_only_13",
        "group": "新発見② 早期予兆・球除外",
        "title": "削減①: ボール完全除外・選手13名のみ (V=13)",
        "visible_nodes": list(range(1, 14)),
        "traj_source": "arrived",
        "note": "【新発見②】ボール座標・ボール特徴を100%除外しても未知2D Fisher 0.1596(生座標の2.05倍、フル14体以上)を達成し、遮蔽度(+0.69)・圧力(+0.43)が純化。",
    },
    {
        "id": "primitive_14",
        "group": "新発見② 早期予兆・球除外",
        "title": "削減④: 高次戦術2指標(圧力・遮蔽度)を入力から除外 (6ch)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "人間が設計した空間プレッシャー・パスコース遮蔽度を入力から隠しても、AIが事後的に遮蔽度と r=+0.40 の相関を創発的に再獲得。",
    },
    {
        "id": "completions_14",
        "group": "母集団純化",
        "title": "削減③: パス成功プレー限定 (passResult=='C', N=1,693)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "落球ノイズを除き「同じパス成功の中で小ゲイン阻止 vs 守備崩壊」を比較。5-Fold ROC 0.8083(ノイズ時0.8068)・未知2D Fisher 0.4633を達成！",
    },
    {
        "id": "inside_9",
        "group": "新発見③ 内外空間ロール",
        "title": "空間①: インサイド空間のみ (QB+内攻3+内守5, V=9, 球なし)",
        "visible_nodes": [1, 3, 4, 5, 8, 9, 10, 11, 12],
        "traj_source": "arrived",
        "note": "【新発見③】非ブリッツ7人カバー下では中央インサイドだけで ROC 0.7042(フル14体の99%水準)・遮蔽度 r=+0.701 に達し、崩壊の主戦場であることを実証。",
    },
    {
        "id": "outside_5",
        "group": "新発見③ 内外空間ロール",
        "title": "空間②: アウトサイド1対1のみ (QB+両外WR/DB, V=5, 球なし)",
        "visible_nodes": [1, 2, 6, 7, 13],
        "traj_source": "arrived",
        "note": "【新発見③】大外1対1空間は ROC 0.6324 に留まる一方、DBの詰め速度 opp_closing_speed (r=-0.457) が全実験中最大の支配要因となる。",
    },
    {
        "id": "defense_ball_8",
        "group": "新発見④ 片側陣営のみ",
        "title": "片側②: ディフェンス選手+ボールのみ (V=8, 攻撃座標ゼロ)",
        "visible_nodes": [0, 7, 8, 9, 10, 11, 12, 13],
        "traj_source": "arrived",
        "note": "【新発見④】攻撃選手の座標が一切なくても未知2D判別分離度 0.2085(生座標の1.68倍)を達成。崩壊の有無は守備側の詰め遅れと飛行コース遮蔽に刻まれる。",
    },
    {
        "id": "offense_ball_7",
        "group": "新発見④ 片側陣営のみ",
        "title": "片側①: オフェンス選手+ボールのみ (V=7, 守備座標ゼロ)",
        "visible_nodes": [0, 1, 2, 3, 4, 5, 6],
        "traj_source": "arrived",
        "note": "非ブリッツ下ではルート展開とボール収束から ROC 0.7229 を出すが、敵が見えないため TULCA軸はボール距離・縦展開速度依存になる。",
    },
    {
        "id": "gnet_only_14",
        "group": "ストリーム比較",
        "title": "モデル①: Gnet単体 (動的距離エッジ ST-GCN + TDCNのみ)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "局所グラフトポロジー単体。ROC 0.7078 / 未知2D Fisher 0.1415（2ストリーム融合で 0.1472 へ向上）。",
    },
    {
        "id": "tnet_only_14",
        "group": "ストリーム比較",
        "title": "モデル②: Tnet単体 (距離バイアス付き Transformerのみ)",
        "visible_nodes": list(range(14)),
        "traj_source": "arrived",
        "note": "大域Attentionにより ROC 0.7147 は高いが、局所GCNがないため2D判別分離度(全体0.1015 vs 融合0.2024)が低下。",
    },
]


def compute_fisher_2d(pts: np.ndarray, y: np.ndarray) -> float:
    p0 = pts[y == 0]
    p1 = pts[y == 1]
    if len(p0) < 2 or len(p1) < 2:
        return 0.0
    diff_sq = float(np.sum((p1.mean(axis=0) - p0.mean(axis=0)) ** 2))
    var_sum = float(np.var(p0, axis=0).sum() + np.var(p1, axis=0).sum() + 1e-9)
    return diff_sq / var_sum


def project_z_to_2d(Z: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    F_flat = tl.unfold(Z, 0)
    if F_flat.shape[1] == 1:
        pts = np.column_stack([F_flat[:, 0], np.zeros(len(F_flat))])
    elif method == "core01":
        pts = F_flat[:, :2].copy()
    elif method == "cp" and Z.ndim >= 3 and min(Z.shape[1:]) >= 2:
        try:
            _, factors = tl.decomposition.parafac(
                Z.astype(np.float32, copy=False), rank=2, init="svd", random_state=42, n_iter_max=25, tol=1e-4
            )
            pts = factors[0].copy()
        except Exception:
            pts = PCA(n_components=2, random_state=42).fit_transform(F_flat)
    else:
        pts = PCA(n_components=2, random_state=42).fit_transform(F_flat)

    pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)
    if (y == 1).any() and (y == 0).any():
        if pts[y == 1, 0].mean() < pts[y == 0, 0].mean():
            pts[:, 0] *= -1.0
        if pts[y == 1, 1].mean() < pts[y == 0, 1].mean():
            pts[:, 1] *= -1.0
    return pts


class LivePopulationBundle:
    def __init__(
        self,
        ds_id: str,
        label: str,
        plays_npz_path: Path,
        sem_npz_path: Path,
        plays_df: pd.DataFrame,
        games_df: pd.DataFrame,
        prethrow_npz_path: Optional[Path] = None,
    ):
        from noblitz_comprehensive_experiments import prepare_graph_tensors

        self.ds_id = ds_id
        p_npz = np.load(plays_npz_path)
        s_npz = np.load(sem_npz_path)
        g_bundle = prepare_graph_tensors(plays_npz_path, "full_14")

        self.game_ids = p_npz["game_ids"].astype(np.int64)
        self.play_ids = p_npz["play_ids"].astype(np.int64)
        self.key_to_idx = {(int(g), int(p)): i for i, (g, p) in enumerate(zip(self.game_ids, self.play_ids))}
        self.label = f"{label} (N={len(self.game_ids):,})"
        self.node_names = list(g_bundle["node_names"])
        self.tactical_names = list(g_bundle["feature_names"])

        self.origin_x0 = p_npz["origin_x0"].astype(np.float32)
        self.origin_y0 = p_npz["origin_y0"].astype(np.float32)
        self.orig_lengths = p_npz["orig_lengths"].astype(np.int32)

        xy_rms = float(p_npz["xy_rms"])
        s_mean = float(p_npz["s_mean"])
        s_std = float(p_npz["s_std"])
        raw_t64 = p_npz["data"].astype(np.float32).copy()
        raw_t64[:, 0:2] *= xy_rms
        raw_t64[:, 2] = raw_t64[:, 2] * s_std + s_mean
        self.traj_arrived = raw_t64  # (N, 3, 64, 14)

        self.prethrow_lengths = None
        self.traj_prethrow = None
        if prethrow_npz_path is not None and prethrow_npz_path.exists():
            pre = np.load(prethrow_npz_path)
            pr_t64 = pre["data"].astype(np.float32).copy()
            pr_t64[:, 0:2] *= float(pre["xy_rms"])
            pr_t64[:, 2] = pr_t64[:, 2] * float(pre["s_std"]) + float(pre["s_mean"])
            self.traj_prethrow = pr_t64
            self.prethrow_lengths = pre["orig_lengths"].astype(np.int32)

        self.X_raw = np.transpose(g_bundle["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
        self.X_tactical = np.transpose(g_bundle["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
        self.X_semantic = s_npz["X_semantic"].astype(np.float32)

        keys_df = pd.DataFrame({"gameId": self.game_ids, "playId": self.play_ids})
        meta = keys_df.merge(plays_df, on=["gameId", "playId"], how="left").merge(
            games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"]], on="gameId", how="left"
        )
        self.meta = meta
        self.off_team = meta["possessionTeam"].fillna("UNK").astype(str).to_numpy()
        self.def_team = np.where(
            meta["possessionTeam"] == meta["homeTeamAbbr"],
            meta["visitorTeamAbbr"],
            meta["homeTeamAbbr"],
        ).astype(str)

        epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy().astype(np.float32)
        yds = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy().astype(np.float32)
        rush = pd.to_numeric(meta["numberOfPassRushers"], errors="coerce").fillna(4.0).to_numpy()
        self.epa = epa
        self.yards = yds
        self.pass_result = meta["passResult"].fillna("U").astype(str).to_numpy()
        self.down = pd.to_numeric(meta["down"], errors="coerce").fillna(0).astype(int).to_numpy()
        self.yards_to_go = pd.to_numeric(meta["yardsToGo"], errors="coerce").fillna(10).astype(float).to_numpy()
        self.pers_o = meta["personnelO"].fillna("Other").astype(str).to_numpy()
        self.pers_d = meta["personnelD"].fillna("Other").astype(str).to_numpy()
        self.desc = meta["playDescription"].fillna("").astype(str).to_numpy()

        self.y_breakdown = ((epa >= 1.5) | (yds >= 20.0)).astype(np.int64)
        self.y_20yd = (yds >= 20.0).astype(np.int64)
        self.y_explosive = ((epa >= 1.5) & (yds >= 20.0)).astype(np.int64)
        self.y_complete = (self.pass_result == "C").astype(np.int64)
        self.y_blitz = (rush >= 5.0).astype(np.int64)

        sub = np.zeros(len(epa), dtype=np.int32)
        sub[(epa >= 1.5) & (yds < 20.0)] = 1
        sub[(epa < 1.5) & (yds >= 20.0)] = 2
        sub[(epa >= 1.5) & (yds >= 20.0)] = 3
        self.subtype_code = sub

        # Attach precomputed geometric tactic labels (instant lookup from CSV; fallback only if unmatched)
        t_cols = ["gameId", "playId", "off_form", "def_shell", "shell_2", "matchup_tactic", "route_cluster", "off_spread0_yd", "cb_depth0_yd"]
        t_csv = TACTIC_LABELED_DIR / ("play_tactic_labels_noblitz2492.csv" if ds_id == "noblitz" else "play_tactic_labels_all9941.csv")
        t_df = pd.read_csv(t_csv, usecols=t_cols) if t_csv.exists() else pd.DataFrame(columns=t_cols)
        t_merged = keys_df.merge(t_df, on=["gameId", "playId"], how="left")
        if t_merged["off_form"].isna().any():
            from same_tactic_success_vs_failure_study import classify_tactics

            fb = classify_tactics(plays_npz_path)
            fb["matchup_tactic"] = fb["off_form"].astype(str) + " x " + fb["shell_2"].astype(str)
            fb_idx = fb.set_index(["gameId", "playId"])
            for miss_i in np.flatnonzero(t_merged["off_form"].isna().to_numpy()):
                key = (int(self.game_ids[miss_i]), int(self.play_ids[miss_i]))
                if key in fb_idx.index:
                    row = fb_idx.loc[key]
                    for c in t_cols[2:]:
                        t_merged.at[miss_i, c] = row[c]

        self.off_form = t_merged["off_form"].fillna("Other").astype(str).to_numpy()
        self.def_shell = t_merged["def_shell"].fillna("1High_Press (Cov1/P3)").astype(str).to_numpy()
        self.shell_2 = t_merged["shell_2"].fillna("1-High").astype(str).to_numpy()
        self.matchup_tactic = t_merged["matchup_tactic"].fillna("").astype(str).to_numpy()
        self.route_cluster = t_merged["route_cluster"].fillna("").astype(str).to_numpy()
        self.off_spread0_yd = pd.to_numeric(t_merged["off_spread0_yd"], errors="coerce").fillna(0.0).to_numpy().astype(np.float32)
        self.cb_depth0_yd = pd.to_numeric(t_merged["cb_depth0_yd"], errors="coerce").fillna(0.0).to_numpy().astype(np.float32)


app = FastAPI(title="SA-TDGFormer × TULCA Discovery Studio")

STATE: Dict = {
    "master": {},
    "exp_data": {},
    "populations": {},
    "team_data": {},
    "nfl2018": {},
    "recent_studies": {},
    "figure_map": {},
}
TULCA_CACHE: OrderedDict = OrderedDict()
MAX_CACHE = 24


def startup_load() -> None:
    t0 = time.time()
    plays_cols = [
        "gameId",
        "playId",
        "playDescription",
        "down",
        "yardsToGo",
        "possessionTeam",
        "offenseFormation",
        "personnelO",
        "personnelD",
        "typeDropback",
        "numberOfPassRushers",
        "passResult",
        "playResult",
        "epa",
    ]
    plays_df = pd.read_csv(DATA_DIR / "plays.csv", usecols=plays_cols)
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])

    # 1. Load live 4D tensor populations
    STATE["populations"]["noblitz"] = LivePopulationBundle(
        ds_id="noblitz",
        label="非ブリッツ統制・ルート展開型パス (Rushers≦4)",
        plays_npz_path=BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz",
        sem_npz_path=SUITE_DIR / "full_14/semantic_4d_tensor.npz",
        plays_df=plays_df,
        games_df=games_df,
        prethrow_npz_path=BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz",
    )
    STATE["populations"]["developing_all"] = LivePopulationBundle(
        ds_id="developing_all",
        label="全ルート展開型パス (ブリッツ含む)",
        plays_npz_path=BASE_DIR / "data/nfl_plays_T64_developing_pass.npz",
        sem_npz_path=BASE_DIR / "outputs/developing_pass/semantic_4d_tensor.npz",
        plays_df=plays_df,
        games_df=games_df,
    )
    if (BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz").exists() and (STRICT_DIR / "strict_full_14/semantic_4d_tensor.npz").exists():
        STATE["populations"]["strict11p"] = LivePopulationBundle(
            ds_id="strict11p",
            label="人員固定 11p×4-2-5 Nickel 非ブリッツ",
            plays_npz_path=BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz",
            sem_npz_path=STRICT_DIR / "strict_full_14/semantic_4d_tensor.npz",
            plays_df=plays_df,
            games_df=games_df,
            prethrow_npz_path=BASE_DIR / "data/nfl_plays_T64_11p_nickel_prethrow.npz",
        )

    nb = STATE["populations"]["noblitz"]

    # 2. Load all 13 precomputed No-Blitz experiments for instant Tab-1 & Tab-4 inspection
    STATE["master"] = json.loads((SUITE_DIR / "master_noblitz_report.json").read_text())
    for item in EXP_CATALOG:
        eid = item["id"]
        rep = json.loads((SUITE_DIR / eid / "report.json").read_text())
        tres = np.load(SUITE_DIR / eid / "tulca_results.npz")
        gids = tres["game_ids"]
        pids = tres["play_ids"]
        nb_indices = [nb.key_to_idx[(int(g), int(p))] for g, p in zip(gids, pids)]

        STATE["exp_data"][eid] = {
            "meta": item,
            "report": rep,
            "y_breakdown": tres["y_breakdown"].tolist(),
            "pts_sem_disc_x": np.round(tres["pts_sem_disc"][:, 0], 4).tolist(),
            "pts_sem_disc_y": np.round(tres["pts_sem_disc"][:, 1], 4).tolist(),
            "pts_sem_cont_x": np.round(tres["pts_sem_cont"][:, 0], 4).tolist(),
            "pts_sem_cont_y": np.round(tres["pts_sem_cont"][:, 1], 4).tolist(),
            "pts_geom_disc_x": np.round(tres["pts_geom_disc"][:, 0], 4).tolist(),
            "pts_geom_disc_y": np.round(tres["pts_geom_disc"][:, 1], 4).tolist(),
            "M_pos": np.round(tres["M_pos"], 4).tolist(),
            "M_time": np.round(tres["M_time"], 4).tolist(),
            "node_names": [str(s) for s in tres["node_names"]],
            "nb_row_indices": nb_indices,
            "off_teams": [nb.off_team[i] for i in nb_indices],
            "def_teams": [nb.def_team[i] for i in nb_indices],
            "epa": [round(float(nb.epa[i]), 2) for i in nb_indices],
            "yards": [round(float(nb.yards[i]), 1) for i in nb_indices],
            "pass_result": [str(nb.pass_result[i]) for i in nb_indices],
        }

    # 3. Load Team Profiles & Precompute T1..T16 temporal curves per team (Developing Pass N=3,289 + No-Blitz ANOVA)
    tp_dir = BASE_DIR / "outputs/developing_pass/team_profiles"
    off_prof = pd.read_csv(tp_dir / "offense_32teams_profile.csv")
    def_prof = pd.read_csv(tp_dir / "defense_25teams_profile.csv")
    anova_dev = json.loads((tp_dir / "team_anova_summary.json").read_text())
    anova_nb = STATE["master"]["noblitz_team_anova"]

    dev_pop = STATE["populations"]["developing_all"]
    # dev_pop.X_tactical is (N, 14, 16, 8) -> receivers are nodes 2..6
    rec_tac = dev_pop.X_tactical[:, 2:7, :, :]  # (N, 5, 16, 8)
    press_t16 = rec_tac[:, :, :, 0].mean(axis=1)        # (N, 16)
    cush_t16 = rec_tac[:, :, :, 1].mean(axis=1) * 15.0  # (N, 16) yards
    occ_t16 = rec_tac[:, :, :, 3].mean(axis=1)          # (N, 16)
    space_t16 = rec_tac[:, :, :, 7].mean(axis=1) * 15.0 # (N, 16) yards

    off_curves = {}
    for tm in off_prof["team"]:
        m = dev_pop.off_team == tm
        off_curves[tm] = {
            "pressure": np.round(press_t16[m].mean(axis=0), 4).tolist(),
            "cushion_yd": np.round(cush_t16[m].mean(axis=0), 3).tolist(),
            "occlusion": np.round(occ_t16[m].mean(axis=0), 4).tolist(),
            "spacing_yd": np.round(space_t16[m].mean(axis=0), 3).tolist(),
            "sample_plays": [
                {
                    "row_idx": int(idx),
                    "def_team": str(dev_pop.def_team[idx]),
                    "yards": float(dev_pop.yards[idx]),
                    "epa": round(float(dev_pop.epa[idx]), 2),
                    "is_bd": int(dev_pop.y_breakdown[idx]),
                    "desc": str(dev_pop.desc[idx])[:110],
                }
                for idx in np.flatnonzero(m)[:24]
            ],
        }

    def_curves = {}
    for tm in def_prof["team"]:
        m = dev_pop.def_team == tm
        def_curves[tm] = {
            "pressure": np.round(press_t16[m].mean(axis=0), 4).tolist(),
            "cushion_yd": np.round(cush_t16[m].mean(axis=0), 3).tolist(),
            "occlusion": np.round(occ_t16[m].mean(axis=0), 4).tolist(),
            "spacing_yd": np.round(space_t16[m].mean(axis=0), 3).tolist(),
            "sample_plays": [
                {
                    "row_idx": int(idx),
                    "off_team": str(dev_pop.off_team[idx]),
                    "yards": float(dev_pop.yards[idx]),
                    "epa": round(float(dev_pop.epa[idx]), 2),
                    "is_bd": int(dev_pop.y_breakdown[idx]),
                    "desc": str(dev_pop.desc[idx])[:110],
                }
                for idx in np.flatnonzero(m)[:24]
            ],
        }

    STATE["team_data"] = {
        "offense_profiles": off_prof.to_dict(orient="records"),
        "defense_profiles": def_prof.to_dict(orient="records"),
        "offense_curves": off_curves,
        "defense_curves": def_curves,
        "anova_developing": anova_dev,
        "anova_noblitz": anova_nb,
    }

    # 4. Load precomputed 2018 NFL official stats & strict 11p-vs-Nickel payload
    if APP_NFL2018_PATH.exists():
        STATE["nfl2018"] = json.loads(APP_NFL2018_PATH.read_text(encoding="utf-8"))
        STATE["figure_map"] = {
            f["key"]: BASE_DIR / f["file"]
            for f in STATE["nfl2018"].get("figures", [])
        }

    # 5. Load all post-Tab-5 study reports & register 23 figures
    def _load_json(rel: str) -> dict:
        p = BASE_DIR / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    st_base = _load_json("outputs/same_tactic_study/same_tactic_report.json")
    for _, tw_obj in st_base.get("part4_tactical_twins", {}).items():
        for side_k in ("twin_success", "twin_failure"):
            side = tw_obj.get(side_k)
            if isinstance(side, dict) and "gameId" in side and "playId" in side:
                side["row_idx"] = nb.key_to_idx.get((int(side["gameId"]), int(side["playId"])))

    # Pre-index compact real plays per (off_form || def_shell) in No-Blitz for Tab 7D browser
    tactic_sample_plays: Dict[str, List] = {}
    for of in OFF_FORM_CHOICES:
        for ds in DEF_SHELL_CHOICES[:4]:
            idxs = np.flatnonzero((nb.off_form == of) & (nb.def_shell == ds))
            if len(idxs) == 0:
                continue
            order = sorted(
                idxs.tolist(),
                key=lambda i: (-int(nb.y_breakdown[i]), -abs(float(nb.epa[i]))),
            )[:30]
            tactic_sample_plays[f"{of}||{ds}"] = [
                [
                    int(i),
                    str(nb.off_team[i]),
                    str(nb.def_team[i]),
                    str(nb.pass_result[i]),
                    round(float(nb.yards[i]), 1),
                    round(float(nb.epa[i]), 2),
                    int(nb.y_breakdown[i]),
                    round(float(nb.off_spread0_yd[i]), 1),
                    round(float(nb.cb_depth0_yd[i]), 1),
                    str(nb.desc[i])[:105],
                ]
                for i in order
            ]

    STATE["recent_studies"] = {
        "reduced_players_umap": _load_json("outputs/reduced_players_umap/reduced_players_umap_report.json"),
        "core_tensor_size": _load_json("outputs/core_tensor_size_study/core_tensor_size_report.json"),
        "manifold_comparison": _load_json("outputs/manifold_comparison/manifold_comparison_report.json"),
        "tulca_multilabel": _load_json("outputs/tulca_multilabel_study/tulca_multilabel_report.json"),
        "same_tactic_baseline": st_base,
        "same_tactic_deep_retrain": _load_json("outputs/same_tactic_deep_retrain/deep_retrain_report.json"),
        "same_tactic_orig_satdgformer": _load_json("outputs/same_tactic_orig_satdgformer/orig_satdgformer_report.json"),
        "tactic_labeling": _load_json("data/tactic_labeled/tactic_labeling_summary.json"),
        "tactic_sample_plays": tactic_sample_plays,
        "figures_tab6": FIGURES_TAB6,
        "figures_tab7": FIGURES_TAB7,
    }
    for fg in FIGURES_TAB6 + FIGURES_TAB7:
        STATE["figure_map"][fg["key"]] = BASE_DIR / fg["file"]

    print(
        f"[Discovery Studio] Loaded 13 experiments, {len(STATE['populations'])} 4D populations, "
        f"32/25 team profiles, 2018 NFL payload, recent studies & {len(STATE['figure_map'])} figures in {time.time() - t0:.2f}s!"
    )


@app.on_event("startup")
def _on_startup() -> None:
    startup_load()


@app.get("/api/overview")
def get_overview() -> dict:
    pops_info = {}
    for pid, b in STATE["populations"].items():
        off_teams = sorted(list(set(b.off_team)))
        def_counts = pd.Series(b.def_team).value_counts()
        def_teams = sorted(def_counts[def_counts >= 20].index.tolist())
        pops_info[pid] = {
            "label": b.label,
            "num_plays": int(len(b.game_ids)),
            "node_names": b.node_names,
            "tactical_names": b.tactical_names,
            "raw_names": RAW_FEAT_NAMES,
            "off_teams": off_teams,
            "def_teams": def_teams,
            "off_forms": OFF_FORM_CHOICES,
            "def_shells": DEF_SHELL_CHOICES,
        }

    return {
        "experiments_catalog": EXP_CATALOG,
        "populations": pops_info,
        "master_summary": {
            "flattened_vs_4d_tulca": STATE["master"]["flattened_vs_4d_tulca"],
            "multitask_label_switching": STATE["master"]["multitask_label_switching"],
            "experiments_reports": {k: STATE["exp_data"][k]["report"] for k in STATE["exp_data"]},
        },
    }


@app.get("/api/experiment/{exp_id}")
def get_experiment_detail(exp_id: str) -> dict:
    if exp_id not in STATE["exp_data"]:
        raise HTTPException(status_code=404, detail=f"Unknown experiment: {exp_id}")
    return STATE["exp_data"][exp_id]


@app.get("/api/teams")
def get_team_explorer_data() -> dict:
    return STATE["team_data"]


@app.get("/api/nfl2018")
def get_nfl2018_data() -> dict:
    if not STATE["nfl2018"]:
        raise HTTPException(status_code=404, detail="2018 NFL payload not loaded")
    return STATE["nfl2018"]


@app.get("/api/recent_studies")
def get_recent_studies() -> dict:
    if not STATE["recent_studies"]:
        raise HTTPException(status_code=404, detail="Recent studies payload not loaded")
    return STATE["recent_studies"]


@app.get("/api/figure/{fig_key}")
def get_report_figure(fig_key: str):
    fpath = STATE["figure_map"].get(fig_key)
    if fpath is None or not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Unknown figure key: {fig_key}")
    return FileResponse(fpath, media_type="image/png")


class LiveTulcaRequest(BaseModel):
    dataset: str = "noblitz"
    tensor_type: str = "semantic"  # "semantic" | "tactical" | "raw"
    target_mode: str = "breakdown"  # "breakdown" | "yards20" | "scheme_man_vs_zone" | "sit_3rd_vs_1st" | "off_team_vs_rest" | "def_team_vs_rest" | "complete"
    focus_team: str = "LA"

    off_team_filter: str = "ALL"
    def_team_filter: str = "ALL"
    off_form_filter: str = "ALL"
    def_shell_filter: str = "ALL"
    down_filter: int = 0
    completions_only: bool = False

    pos_indices: List[int] = Field(default_factory=lambda: list(range(14)))
    time_start: int = 1
    time_end: int = 16
    feat_indices: Optional[List[int]] = None

    w_tg_0: float = 0.0
    w_tg_1: float = 0.0
    w_bg_0: float = 1.0
    w_bg_1: float = 1.0
    w_bw: float = 1.0
    gamma_b_frac: float = 0.30
    n_comp_pos: int = 3
    n_comp_time: int = 3
    n_comp_feat: int = 3
    proj_method: str = "cp"


@app.post("/api/live_tulca")
def compute_live_tulca(req: LiveTulcaRequest) -> dict:
    t0 = time.perf_counter()
    if req.dataset not in STATE["populations"]:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {req.dataset}")
    b: LivePopulationBundle = STATE["populations"][req.dataset]

    mask = np.ones(len(b.game_ids), dtype=bool)
    if req.down_filter in (1, 2, 3, 4):
        mask &= b.down == req.down_filter
    if req.completions_only:
        mask &= b.pass_result == "C"
    if req.off_team_filter != "ALL":
        mask &= b.off_team == req.off_team_filter
    if req.def_team_filter != "ALL":
        mask &= b.def_team == req.def_team_filter
    if req.off_form_filter != "ALL":
        mask &= b.off_form == req.off_form_filter
    if req.def_shell_filter != "ALL":
        if req.def_shell_filter in ("1-High", "2-High"):
            mask &= b.shell_2 == req.def_shell_filter
        else:
            mask &= b.def_shell == req.def_shell_filter

    # Build target vector & task-specific subsetting
    if req.target_mode == "breakdown":
        y_full = b.y_breakdown
        c0_name, c1_name = "通常守備 (Normal)", "守備崩壊 (Breakdown)"
    elif req.target_mode == "yards20":
        y_full = b.y_20yd
        c0_name, c1_name = "20yd未満 (<20yd)", "20yd以上爆発 (≧20yd)"
    elif req.target_mode == "complete":
        y_full = b.y_complete
        c0_name, c1_name = "パス不成功/INT", "パス成功 (Complete)"
    elif req.target_mode == "scheme_man_vs_zone":
        man_teams = {"NE", "DEN", "KC"}
        zone_teams = {"IND", "LAC", "PHI"}
        mask &= np.isin(b.def_team, list(man_teams | zone_teams))
        y_full = np.isin(b.def_team, list(man_teams)).astype(np.int64)
        c0_name, c1_name = "ソフトゾーン/Dime (IND/LAC/PHI)", "プレスマン主体 (NE/DEN/KC)"
    elif req.target_mode == "sit_3rd_vs_1st":
        is_1st = b.down == 1
        is_3rd_long = (b.down == 3) & (b.yards_to_go >= 6)
        mask &= is_1st | is_3rd_long
        y_full = is_3rd_long.astype(np.int64)
        c0_name, c1_name = "1st Down 通常局面", "3rd & 6+ パス警戒局面"
    elif req.target_mode == "off_team_vs_rest":
        y_full = (b.off_team == req.focus_team).astype(np.int64)
        c0_name, c1_name = "他31チーム攻撃", f"{req.focus_team} 攻撃"
    elif req.target_mode == "def_team_vs_rest":
        y_full = (b.def_team == req.focus_team).astype(np.int64)
        c0_name, c1_name = "他チーム守備", f"{req.focus_team} 守備"
    elif req.target_mode == "shell_2high_vs_1high":
        y_full = (b.shell_2 == "2-High").astype(np.int64)
        c0_name, c1_name = "1-High 守備殻 (Cov1/3)", "2-High 守備殻 (Cov2/4)"
    elif req.target_mode == "off_trips_vs_2x2":
        mask &= np.isin(b.off_form, ["3x1_Trips", "2x2_Balanced"])
        y_full = (b.off_form == "3x1_Trips").astype(np.int64)
        c0_name, c1_name = "2x2_Balanced", "3x1_Trips"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown target_mode: {req.target_mode}")

    play_idx = np.flatnonzero(mask)
    if len(play_idx) < 30:
        raise HTTPException(status_code=400, detail=f"フィルタ後のプレー数が少なすぎます ({len(play_idx)} < 30)。")
    y_sub = y_full[play_idx]
    if int((y_sub == 0).sum()) < 5 or int((y_sub == 1).sum()) < 5:
        raise HTTPException(status_code=400, detail="両クラスともに最低5プレー以上必要です（フィルタ条件を緩めてください）。")

    if req.tensor_type == "semantic":
        X_base = b.X_semantic
        all_feat_names = [f"Sem_{i}" for i in range(X_base.shape[3])]
    elif req.tensor_type == "tactical":
        X_base = b.X_tactical
        all_feat_names = b.tactical_names
    elif req.tensor_type == "raw":
        X_base = b.X_raw
        all_feat_names = RAW_FEAT_NAMES
    else:
        raise HTTPException(status_code=400, detail="Invalid tensor_type")

    pos_idx = sorted({i for i in req.pos_indices if 0 <= i < 14})
    if len(pos_idx) < 2:
        raise HTTPException(status_code=400, detail="位置ノード (Mode 1) を2つ以上選択してください。")
    t_s = max(1, min(15, req.time_start))
    t_e = max(t_s + 1, min(16, req.time_end))
    time_idx = list(range(t_s - 1, t_e))

    max_d = X_base.shape[3]
    feat_idx = list(range(max_d)) if not req.feat_indices else sorted({i for i in req.feat_indices if 0 <= i < max_d})
    if len(feat_idx) < 2:
        feat_idx = list(range(max_d))

    n_comps = (
        max(1, min(len(pos_idx), req.n_comp_pos)),
        max(1, min(len(time_idx), req.n_comp_time)),
        max(1, min(len(feat_idx), req.n_comp_feat)),
    )

    cache_key = (
        req.dataset,
        req.tensor_type,
        req.target_mode,
        req.focus_team,
        req.off_team_filter,
        req.def_team_filter,
        req.off_form_filter,
        req.def_shell_filter,
        req.down_filter,
        req.completions_only,
        tuple(pos_idx),
        tuple(time_idx),
        tuple(feat_idx),
        n_comps,
    )
    gb_frac = max(0.01, float(req.gamma_b_frac))

    if cache_key in TULCA_CACHE:
        cache_hit = True
        tulca_model, X_std = TULCA_CACHE.pop(cache_key)
        TULCA_CACHE[cache_key] = (tulca_model, X_std)
        gb_val = gb_frac * (X_std.size / max(X_std.shape[1:]))
        tulca_model.alphas_ = [None] * 3
        tulca_model.fit_with_new_weights(
            w_tg=np.array([req.w_tg_0, req.w_tg_1], dtype=np.float64),
            w_bg=np.array([req.w_bg_0, req.w_bg_1], dtype=np.float64),
            w_bw=np.array([req.w_bw, req.w_bw], dtype=np.float64),
            gamma_a=1e-3 * gb_val,
            gamma_b=gb_val,
        )
    else:
        cache_hit = False
        X_sub = X_base[np.ix_(play_idx, pos_idx, time_idx, feat_idx)]
        X_std_f64 = tl.fold(StandardScaler().fit_transform(tl.unfold(X_sub, 0)), 0, X_sub.shape).astype(np.float64)
        X_std = X_std_f64.astype(np.float32)
        gb_val = gb_frac * (X_std_f64.size / max(X_std_f64.shape[1:]))
        tulca_model = TULCA(
            n_components=np.array(n_comps),
            w_tg=np.array([req.w_tg_0, req.w_tg_1], dtype=np.float64),
            w_bg=np.array([req.w_bg_0, req.w_bg_1], dtype=np.float64),
            w_bw=np.array([req.w_bw, req.w_bw], dtype=np.float64),
            gamma_a=1e-3 * gb_val,
            gamma_b=gb_val,
        )
        tulca_model.fit(X_std_f64, y_sub)
        TULCA_CACHE[cache_key] = (tulca_model, X_std)
        if len(TULCA_CACHE) > MAX_CACHE:
            TULCA_CACHE.popitem(last=False)

    Z = X_std
    for mi, M in enumerate(tulca_model.Ms_):
        Z = tl.tenalg.mode_dot(Z, M.astype(np.float32).T, mi + 1)

    pts_2d = project_z_to_2d(Z, y_sub, req.proj_method)
    fisher_2d = compute_fisher_2d(pts_2d, y_sub)

    F_core = tl.unfold(Z, 0).astype(np.float64)
    mu0, mu1 = F_core[y_sub == 0].mean(axis=0), F_core[y_sub == 1].mean(axis=0)
    cov_p = np.cov(F_core, rowvar=False) + 1e-2 * np.eye(F_core.shape[1])
    scores = F_core[:, 0] * np.sign(mu1[0] - mu0[0]) if cov_p.ndim == 0 else F_core @ np.linalg.solve(cov_p, mu1 - mu0)
    roc_auc = float(roc_auc_score(y_sub, scores))
    pr_auc = float(average_precision_score(y_sub, scores))

    M_pos = tulca_model.Ms_[0].copy()
    M_time = tulca_model.Ms_[1].copy()
    M_feat = tulca_model.Ms_[2].copy()

    sem_st = np.tensordot(X_std, M_feat[:, 0].astype(np.float32), axes=([3], [0]))
    if sem_st[y_sub == 1].mean() < sem_st[y_sub == 0].mean():
        sem_st = -sem_st
        M_feat[:, 0] = -M_feat[:, 0]
    st_diff = sem_st[y_sub == 1].mean(axis=0) - sem_st[y_sub == 0].mean(axis=0)

    tac_sub = b.X_tactical[np.ix_(play_idx, pos_idx, time_idx, list(range(8)))]
    non_ball = [li for li, ov in enumerate(pos_idx) if ov != 0]
    use_v = non_ball if non_ball else list(range(len(pos_idx)))
    w_vt = np.abs(M_pos[use_v, 0:1]).astype(np.float32) * np.abs(M_time[None, :, 0]).astype(np.float32)
    w_vt = w_vt / (float(w_vt.sum()) + 1e-12)
    tac_play = np.tensordot(tac_sub[:, use_v, :, :], w_vt, axes=([1, 2], [0, 1]))

    ax1 = pts_2d[:, 0].astype(np.float64)
    ax1_c = ax1 - ax1.mean()
    ax1_n = float(np.sqrt(np.sum(ax1_c ** 2)) + 1e-12)
    tac_corrs = []
    for ch in range(8):
        tc = tac_play[:, ch].astype(np.float64) - float(tac_play[:, ch].mean())
        r = float(np.sum(ax1_c * tc) / (ax1_n * float(np.sqrt(np.sum(tc ** 2)) + 1e-12)))
        tac_corrs.append({"name": b.tactical_names[ch], "r": round(r, 4)})

    c0 = pts_2d[y_sub == 0].mean(axis=0).tolist()
    c1 = pts_2d[y_sub == 1].mean(axis=0).tolist()

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cache_hit": cache_hit,
        "class_names": [c0_name, c1_name],
        "num_class0": int((y_sub == 0).sum()),
        "num_class1": int((y_sub == 1).sum()),
        "subtensor_shape": [int(len(play_idx)), len(pos_idx), len(time_idx), len(feat_idx)],
        "metrics": {
            "fisher_2d": round(fisher_2d, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
        },
        "scatter": {
            "x": np.round(pts_2d[:, 0], 4).tolist(),
            "y": np.round(pts_2d[:, 1], 4).tolist(),
            "target": y_sub.tolist(),
            "play_row_idx": play_idx.tolist(),
            "off_team": b.off_team[play_idx].tolist(),
            "def_team": b.def_team[play_idx].tolist(),
            "epa": np.round(b.epa[play_idx], 2).tolist(),
            "yards": np.round(b.yards[play_idx], 1).tolist(),
            "pass_result": b.pass_result[play_idx].tolist(),
            "centroid_0": [round(c0[0], 4), round(c0[1], 4)],
            "centroid_1": [round(c1[0], 4), round(c1[1], 4)],
        },
        "factors": {
            "pos_labels": [b.node_names[i] for i in pos_idx],
            "M_pos": np.round(M_pos, 4).tolist(),
            "time_labels": [f"T{i+1}" for i in time_idx],
            "M_time": np.round(M_time, 4).tolist(),
            "tactical_correlations": tac_corrs,
            "st_diff_heatmap": np.round(st_diff, 4).tolist(),
        },
    }


@app.get("/api/play/{dataset}/{row_idx}")
def get_play_trajectory(dataset: str, row_idx: int, traj_mode: str = "arrived") -> dict:
    if dataset not in STATE["populations"]:
        raise HTTPException(status_code=400, detail="Unknown dataset")
    b: LivePopulationBundle = STATE["populations"][dataset]
    if row_idx < 0 or row_idx >= len(b.game_ids):
        raise HTTPException(status_code=404, detail="Play index out of range")

    use_pre = (traj_mode == "prethrow") and (b.traj_prethrow is not None)
    traj = b.traj_prethrow[row_idx] if use_pre else b.traj_arrived[row_idx]
    dur_sec = round(float((b.prethrow_lengths[row_idx] if use_pre else b.orig_lengths[row_idx]) * 0.1), 1)

    # Estimate normalized frame index (0..63) where pass_forward happened when viewing full `arrived` trajectory
    throw_norm_frame = 63
    if not use_pre and b.prethrow_lengths is not None:
        ratio = float(b.prethrow_lengths[row_idx]) / max(1.0, float(b.orig_lengths[row_idx]))
        throw_norm_frame = int(np.clip(round(ratio * 63.0), 1, 63))

    ox0 = float(b.origin_x0[row_idx])
    oy0 = float(b.origin_y0[row_idx])
    tac = b.X_tactical[row_idx]  # (14, 16, 8)

    return {
        "dataset": dataset,
        "traj_mode": "prethrow" if use_pre else "arrived",
        "duration_sec": dur_sec,
        "throw_frame_idx": throw_norm_frame,
        "gameId": int(b.game_ids[row_idx]),
        "playId": int(b.play_ids[row_idx]),
        "offTeam": str(b.off_team[row_idx]),
        "defTeam": str(b.def_team[row_idx]),
        "down": int(b.down[row_idx]),
        "yardsToGo": float(b.yards_to_go[row_idx]),
        "personnelO": str(b.pers_o[row_idx]),
        "personnelD": str(b.pers_d[row_idx]),
        "passResult": str(b.pass_result[row_idx]),
        "yards": float(b.yards[row_idx]),
        "epa": round(float(b.epa[row_idx]), 2),
        "isBreakdown": int(b.y_breakdown[row_idx]),
        "offForm": str(b.off_form[row_idx]),
        "defShell": str(b.def_shell[row_idx]),
        "shell2": str(b.shell_2[row_idx]),
        "matchupTactic": str(b.matchup_tactic[row_idx]),
        "routeCluster": str(b.route_cluster[row_idx]),
        "offSpreadYd": round(float(b.off_spread0_yd[row_idx]), 1),
        "cbDepthYd": round(float(b.cb_depth0_yd[row_idx]), 1),
        "description": str(b.desc[row_idx]),
        "sideline_bottom_y": round(-oy0, 2),
        "sideline_top_y": round(53.3 - oy0, 2),
        "node_names": b.node_names,
        "x": np.round(traj[0], 2).tolist(),  # (64, 14)
        "y": np.round(traj[1], 2).tolist(),  # (64, 14)
        "s": np.round(traj[2], 2).tolist(),  # (64, 14)
        "pressure_vt": np.round(tac[:, :, 0], 3).tolist(),
        "occlusion_vt": np.round(tac[:, :, 3], 3).tolist(),
    }


@app.get("/")
def serve_root():
    html_path = STATIC_DIR / "discovery.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Building frontend...</h1>")
    return FileResponse(html_path)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SA-TDGFormer x TULCA Discovery Studio.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8510)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
