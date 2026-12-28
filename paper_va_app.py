"""
Paper-Focused Visual Analytics Studio (`paper_va_app.py`, Port 8525).

Strictly scoped to the paper's Tier S experiments on the controlled NFL 2018
No-Blitz shotgun pass cohort (N = 2,492; 2,482 with 0.0000 yd snap-aligned
official NFL NGS 5-receiver route tags):

  View 1 — Bias Removal & Rally-Trap Completion Discovery (11 Tactics)
  View 2 — Route Concept (RC1..RC6) × Coverage Disguise × Exact Spatio-Temporal Attribution
  View 3 — Interactive Live 4D TULCA Lab (Node / Phase / Target / Contrastive Weight)
  View 4 — Paper Benchmarks & Curated 10 Paper Figures (Fig. 1 – Fig. 10)
  Persistent Right Dock — 1:1 Canonical NFL Field + Interactive 13×16 Exact Attribution Map
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tensorly as tl
import umap
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from noblitz_comprehensive_experiments import prepare_graph_tensors


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
HTML_PATH = BASE_DIR / "static/paper_va_studio.html"

# Curated strictly to the 10 Tier S Paper Figures
PAPER_FIGURES: List[Dict] = [
    {
        "key": "fig1_umap_bias",
        "num": "Fig. 1",
        "section": "R-1",
        "title": "左右反転バイアス除去と段階別 UMAP アブレーション",
        "caption": "Raw Direct UMAP は 99.9% が左右ミラー配置で2島に分裂（F_BD=0.000）するが、4D TULCA 導入で左右バイアスが 99.9% 除去（F: 11.93→0.007）される。",
        "file": "outputs/per_tactic_studio/umap_study/umap_fig1_stage_ablation_6tactics.png",
    },
    {
        "key": "fig2_ablation",
        "num": "Fig. 2",
        "section": "R-2",
        "title": "4階テンソル保持・マスク SSL・戦術相関創発アブレーション",
        "caption": "同一特徴で平坦化 PCA/LDA は未知分離度が 30%〜1/4.64 に劣化。マスクなし DAE はボール距離（r=+0.781）へ退化し、投球前 2.7s でも遮蔽度 r=+0.841 を維持。",
        "file": "outputs/noblitz_suite/2_noblitz_architecture_and_emergent_correlations.png",
    },
    {
        "key": "fig3_11tactics",
        "num": "Fig. 3",
        "section": "R-3",
        "title": "全11戦術 Original (D=512) vs Semantic (32d) 5軸直接比較",
        "caption": "Orig は識別力（ROC 0.689）とジッター耐性（0.661）、Sem は完全並進不変（劣化0）・解釈純度（max|r|=0.575）・UMAP忠実度（T_15=0.898）で優位。",
        "file": "outputs/per_tactic_studio/figures/fig1_11tactics_head_to_head_and_5axis.png",
    },
    {
        "key": "fig4_routes",
        "num": "Fig. 4",
        "section": "R-3",
        "title": "公式10ルート固定ベンチマーク & 6×4 戦術相性マトリクス",
        "caption": "5人の公式ルート構成を固定すると幾何ルール（Rule 0.594）が低下し、SSL 2変種（Sem 0.646 / Orig 0.640）が優位に立つ。",
        "file": "outputs/per_tactic_studio/route_combo_study/route_fig1_10cohorts_benchmark_and_matchup_matrix.png",
    },
    {
        "key": "fig5_12cond",
        "num": "Fig. 5",
        "section": "R-4",
        "title": "12戦術条件横断リーダーボードと適用境界",
        "caption": "多選手相互作用・偽装の8条件で SSL が勝利する一方、クリーン時の単純パス成否は1次幾何ルール（0.753）が優位となる適用境界を明示。",
        "file": "outputs/per_tactic_studio/beyond_conditions_study/beyond_fig1_12conditions_grand_leaderboard.png",
    },
    {
        "key": "fig6_clusters",
        "num": "Fig. 6",
        "section": "R-5",
        "title": "公式6ルート内 C1〜C4 アトラスと罠パス分離・ターゲット階層",
        "caption": "同一ルート概念内でも C1（平均罠パス35.7%・負EPA）から C4（崩壊39.7%・高EPA）への連続スペクトラムが再現される。",
        "file": "outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig1_6concepts_c1_to_c4_atlas_and_target_selection.png",
    },
    {
        "key": "fig7_twins",
        "num": "Fig. 7",
        "section": "R-6",
        "title": "同一5ルート双子ペア 1:1 NFL フィールド比較",
        "caption": "同一試合・完全一致5ルート（W17 JAX vs HOU, Sim=0.994）を含む双子ペア比較により、縦レバレッジ（VLev）等の決定的要因を可視化。",
        "file": "outputs/per_tactic_studio/route_combo_study/route_fig4_twin_route_field_comparisons.png",
    },
    {
        "key": "fig8_disguise",
        "num": "Fig. 8",
        "section": "R-4/R-6",
        "title": "6ルート × 4カバレッジ偽装 相性・影響度・5-Fold 検証",
        "caption": "Four Verts は両偽装に脆弱（ΔEPA -0.45/-0.39）。Slant-Flat は 1H→2H Invert で C1 罠へ +19.9% 押し込まれ、偽装方向検出は Orig が 0.811/0.794。",
        "file": "outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig3_route_x_coverage_disguise_interaction.png",
    },
    {
        "key": "fig9_st_map",
        "num": "Fig. 9",
        "section": "時空間寄与",
        "title": "公式6ルート概念別 役割(10)×時間(T1-16) 厳密寄与マップ",
        "caption": "ボール除外13選手の 4D TULCA 厳密逆射影（加法保存誤差 <2e-14）。ルート概念ごとに成否を決める役割・時間フェーズが明確に分離。",
        "file": "outputs/per_tactic_studio/spatiotemporal_attribution_study/st_attr_fig1_6concepts_role_time_heatmaps.png",
    },
    {
        "key": "fig10_st_field",
        "num": "Fig. 10",
        "section": "時空間寄与",
        "title": "決定的な選手・瞬間の 1:1 NFL フィールド軌跡ハイライト",
        "caption": "各プレーで投球前の最大寄与区間（黄）と全体2位の決定打（緑）を軌跡上に発光表示し、戦術的根拠を直感的に検証可能。",
        "file": "outputs/per_tactic_studio/spatiotemporal_attribution_study/st_attr_fig3_decisive_player_moment_field_highlights.png",
    },
]

app = FastAPI(title="SA-TDGFormer × 4D TULCA Paper Visual Analytics Studio")

STATE: Dict = {
    "plays": {},
    "df": None,
    "masters": {},
    "tactics": {"orig": {}, "sem": {}},
    "multi_metrics": {},
    "umap_study": {},
    "cluster_study": {},
    "noblitz_report": {},
    "beyond_report": {},
    "route_report": {},
    "route_bundles": {"orig": {}, "sem": {}},
    "disguise_report": {},
    "st_report": {},
    "st_arrays": None,
    "figure_map": {},
    "live_cache": OrderedDict(),
}
MAX_LIVE_CACHE = 48


def compute_fisher_2d(pts: np.ndarray, y: np.ndarray) -> float:
    p0, p1 = pts[y == 0], pts[y == 1]
    if len(p0) < 2 or len(p1) < 2:
        return 0.0
    diff_sq = float(np.sum((p1.mean(axis=0) - p0.mean(axis=0)) ** 2))
    var_sum = float(np.var(p0, axis=0).sum() + np.var(p1, axis=0).sum() + 1e-9)
    return diff_sq / var_sum


def project_z_2d(Z: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    F_flat = tl.unfold(Z, 0).astype(np.float32)
    if F_flat.shape[1] < 2:
        pts = np.column_stack([F_flat[:, 0], np.zeros(len(F_flat))])
    elif method == "umap":
        F_n = F_flat / (np.linalg.norm(F_flat, axis=1, keepdims=True) + 1e-8)
        n_nb = min(20, max(6, len(F_n) // 10))
        pts = umap.UMAP(
            n_components=2, n_neighbors=n_nb, min_dist=0.20, metric="euclidean", random_state=42
        ).fit_transform(F_n)
    else:
        pts = PCA(n_components=2, random_state=42).fit_transform(F_flat)
    pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-8)
    if (y == 1).any() and (y == 0).any():
        if pts[y == 1, 0].mean() < pts[y == 0, 0].mean():
            pts[:, 0] *= -1.0
        if pts[y == 1, 1].mean() < pts[y == 0, 1].mean():
            pts[:, 1] *= -1.0
    return pts.astype(np.float32)


def startup_load() -> None:
    t0 = time.time()
    z = np.load(LABELED_NPZ, allow_pickle=False)
    xy_rms = float(z["xy_rms"])
    traj_arr = (z["data"][:, :2, :, :].astype(np.float32) * xy_rms)  # (N, 2, 64, 14), 100% left->right
    spd_arr = z["data"][:, 2:3, :, :].astype(np.float32) * float(z["s_std"]) + float(z["s_mean"])
    traj_all = np.concatenate([traj_arr, spd_arr], axis=1)

    g_bundle = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    X_raw = np.transpose(g_bundle["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_tac = np.transpose(g_bundle["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    df = pd.read_csv(STUDIO_DIR / "route_disguise_cluster_study/noblitz2482_route_cluster_disguise.csv")
    STATE["df"] = df
    STATE["plays"] = {
        "game_ids": z["game_ids"].astype(np.int64),
        "play_ids": z["play_ids"].astype(np.int64),
        "origin_y0": z["origin_y0"].astype(np.float32),
        "orig_lengths": z["orig_lengths"].astype(np.int32),
        "off_form": z["off_form"].astype(str),
        "def_shell": z["def_shell"].astype(str),
        "shell_2": z["shell_2"].astype(str),
        "is_bd": z["is_breakdown"].astype(np.int64),
        "traj": traj_all,
        "X_raw": X_raw,
        "X_tactical": X_tac,
        "node_names": list(g_bundle["node_names"]),
        "tactical_names": list(g_bundle["feature_names"]),
    }

    for arch, mfile, mdir in [
        ("orig", STUDIO_DIR / "master_tactic_studio_report.json", STUDIO_DIR / "models"),
        ("sem", STUDIO_DIR / "master_semantic_studio_report.json", STUDIO_DIR / "models_semantic"),
    ]:
        master = json.loads(mfile.read_text(encoding="utf-8"))
        STATE["masters"][arch] = master
        STATE["tactics"][arch] = {}
        for ts in master["tactics"]:
            tid = ts["id"]
            sp = mdir / tid / "summary.json"
            cur_sum = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else ts
            with np.load(mdir / tid / "tulca_bundle.npz", allow_pickle=False) as bz:
                STATE["tactics"][arch][tid] = {"summary": cur_sum, "arrays": {k: bz[k] for k in bz.files}}

    STATE["multi_metrics"] = json.loads((STUDIO_DIR / "multi_metrics_11tactics.json").read_text(encoding="utf-8"))
    STATE["umap_study"] = json.loads((STUDIO_DIR / "umap_study/per_tactic_umap_report.json").read_text(encoding="utf-8"))
    STATE["cluster_study"] = json.loads((STUDIO_DIR / "cluster_study/umap_cluster_characteristics_report.json").read_text(encoding="utf-8"))
    STATE["noblitz_report"] = json.loads((BASE_DIR / "outputs/noblitz_suite/master_noblitz_report.json").read_text(encoding="utf-8"))
    STATE["beyond_report"] = json.loads((STUDIO_DIR / "beyond_conditions_study/beyond_conditions_report.json").read_text(encoding="utf-8"))
    STATE["route_report"] = json.loads((STUDIO_DIR / "route_combo_study/route_combo_report.json").read_text(encoding="utf-8"))
    STATE["disguise_report"] = json.loads((STUDIO_DIR / "route_disguise_cluster_study/route_clusters_and_disguise_report.json").read_text(encoding="utf-8"))
    STATE["st_report"] = json.loads((STUDIO_DIR / "spatiotemporal_attribution_study/route_spatiotemporal_attribution_report.json").read_text(encoding="utf-8"))

    with np.load(STUDIO_DIR / "spatiotemporal_attribution_study/play_st_attribution_2492.npz", allow_pickle=False) as bz:
        STATE["st_arrays"] = {k: bz[k] for k in bz.files}

    # Strictly load the 6 official NFL route concepts (RC1..RC6)
    rc_ids = [c["id"] for c in STATE["route_report"]["cohorts"] if c["group"] == "concept"]
    for arch, bdir in [
        ("orig", STUDIO_DIR / "route_combo_study/bundles_orig"),
        ("sem", STUDIO_DIR / "route_combo_study/bundles_sem"),
    ]:
        for cid in rc_ids:
            with np.load(bdir / f"{cid}.npz", allow_pickle=False) as bz:
                arrs = {k: bz[k] for k in bz.files}
            sum_obj = json.loads(str(arrs["summary_json"][0])) if "summary_json" in arrs else {"models": {}}
            STATE["route_bundles"][arch][cid] = {"summary": sum_obj, "arrays": arrs}

    STATE["figure_map"] = {fg["key"]: BASE_DIR / fg["file"] for fg in PAPER_FIGURES}
    print(f"[Paper VA Studio] Ready on port 8525! N={len(df)}, tactics=11, concepts={len(rc_ids)}, figs={len(PAPER_FIGURES)} ({time.time()-t0:.2f}s)")


@app.on_event("startup")
def _on_startup() -> None:
    startup_load()


@app.get("/")
def serve_root():
    if not HTML_PATH.exists():
        return HTMLResponse("<h1>paper_va_studio.html not found</h1>")
    return FileResponse(HTML_PATH)


@app.get("/api/figure/{fig_key}")
def get_figure(fig_key: str):
    fp = STATE["figure_map"].get(fig_key)
    if fp is None or not fp.exists():
        raise HTTPException(status_code=404, detail=f"Unknown paper figure: {fig_key}")
    return FileResponse(fp, media_type="image/png")


@app.get("/api/catalog")
def get_catalog() -> dict:
    tactics_list = [
        {
            "id": t["id"],
            "group": t["group"],
            "short_label": t["short_label"],
            "title": t["title"],
            "n_plays": t["n_plays"],
            "n_breakdowns": t["n_breakdowns"],
        }
        for t in STATE["masters"]["orig"]["tactics"]
    ]
    concepts = [c for c in STATE["route_report"]["cohorts"] if c["group"] == "concept"]

    # Concise Tier S benchmark summaries for View 4
    nb_exps = STATE["noblitz_report"].get("experiments", {})
    ablation_rows = []
    for ek, elbl in [
        ("full_14", "基準: Full-14 (到達まで)"),
        ("players_only_13", "ボール除外: Players-13"),
        ("prethrow_14", "投球前2.7sのみ: Pre-Throw"),
        ("no_mask_dae_14", "マスクなし簡易DAE"),
    ]:
        if ek in nb_exps:
            ev = nb_exps[ek]
            ablation_rows.append({
                "id": ek,
                "label": elbl,
                "raw_roc": ev.get("raw", {}).get("roc_auc_mean"),
                "sem_roc": ev.get("proposed_sem", {}).get("roc_auc_mean"),
                "raw_f": ev.get("raw", {}).get("fisher_2d_mean"),
                "sem_f": ev.get("proposed_sem", {}).get("fisher_2d_mean"),
            })

    # Compute 10-route cohort average breakdown ROC
    rc_per = STATE["route_report"]["per_cohort"]
    cids_all = [c["id"] for c in STATE["route_report"]["cohorts"]]
    route_macro = {
        "raw": round(float(np.mean([rc_per[c]["targets"]["breakdown"]["raw"]["roc_auc"] for c in cids_all])), 3),
        "rule": round(float(np.mean([rc_per[c]["targets"]["breakdown"]["rule"]["roc_auc"] for c in cids_all])), 3),
        "sem_best": round(float(np.mean([max(rc_per[c]["targets"]["breakdown"][k]["roc_auc"] for k in ("sem_global", "sem_route_warm")) for c in cids_all])), 3),
        "orig_best": round(float(np.mean([max(rc_per[c]["targets"]["breakdown"][k]["roc_auc"] for k in ("orig_global", "orig_route_warm")) for c in cids_all])), 3),
    }

    # Per-strategy trained variant tables for View 4 (11 tactics & 10 route cohorts)
    mm_per = STATE["multi_metrics"].get("per_tactic", {})
    per_tactic_variants = []
    for t in tactics_list:
        tid = t["id"]
        mt = mm_per.get(tid, {})
        models_row = {}
        for mk in ("raw", "rule", "sem_global", "sem_scratch", "sem_warmstart", "orig_global", "orig_scratch", "orig_warmstart"):
            mv = mt.get(mk, {})
            models_row[mk] = {
                "roc_auc": mv.get("roc_auc"),
                "lift_top10": mv.get("lift_top10"),
                "mcc": mv.get("mcc"),
                "shift_only_roc": mv.get("shift_only_roc"),
                "jitter_roc": mv.get("jitter_roc"),
                "umap_trustworthiness_k15": mv.get("umap_trustworthiness_k15"),
                "process_max_abs_r": mv.get("process_max_abs_r"),
                "p_vs_raw": mv.get("p_vs_raw"),
            }
        per_tactic_variants.append({**t, "models": models_row})

    per_route_variants = []
    for co in STATE["route_report"]["cohorts"]:
        cid = co["id"]
        bd = rc_per[cid]["targets"]["breakdown"]
        per_route_variants.append({
            "id": cid,
            "group": co["group"],
            "short": co["short"],
            "n": co["n"],
            "bd": co["bd"],
            "models": {
                mk: {
                    "roc_auc": bd[mk]["roc_auc"],
                    "shift_jitter_roc": bd[mk]["shift_jitter_roc"],
                }
                for mk in ("raw", "rule", "sem_global", "sem_route_warm", "orig_global", "orig_route_warm")
            },
        })

    return {
        "meta": {
            "n_plays": len(STATE["df"]),
            "n_breakdowns": int(STATE["plays"]["is_bd"].sum()),
            "n_route_tagged": int((STATE["df"]["route_family_id"] != "Other").sum()),
            "disguise_rate": STATE["disguise_report"]["meta"]["disguise_rate"],
            "conservation_err_orig": STATE["st_report"]["meta"]["max_err_orig"],
            "conservation_err_sem": STATE["st_report"]["meta"]["max_err_sem"],
        },
        "tactics": tactics_list,
        "concepts": concepts,
        "per_tactic_variants": per_tactic_variants,
        "per_route_variants": per_route_variants,
        "node_names": STATE["plays"]["node_names"],
        "tactical_names": STATE["plays"]["tactical_names"],
        "role_labels": STATE["st_report"]["role_labels"],
        "disguise_labels": STATE["disguise_report"]["disguise_labels"],
        "disguise_matrix_6x4": STATE["disguise_report"]["disguise_matrix_6x4"],
        "task_d2_pooled": {
            "robber_2h_to_1h": STATE["disguise_report"]["disguise_detection_cv"]["pooled_d2_2h_to_1h"],
            "invert_1h_to_2h": STATE["disguise_report"]["disguise_detection_cv"]["pooled_d2_1h_to_2h"],
        },
        "grand_12_leaderboard": STATE["beyond_report"]["grand_12_leaderboard"],
        "flattened_vs_4d": STATE["noblitz_report"].get("flattened_vs_4d_tulca", {}),
        "ablation_rows": ablation_rows,
        "route_macro_10": route_macro,
        "multi_metrics_macro": STATE["multi_metrics"].get("macro_summary", {}),
        "paper_figures": PAPER_FIGURES,
    }


@app.get("/api/tactic/{tactic_id}")
def get_tactic_view(tactic_id: str, arch: str = "orig") -> dict:
    use_arch = arch if arch in ("orig", "sem") else "orig"
    if tactic_id not in STATE["tactics"][use_arch]:
        raise HTTPException(status_code=404, detail=f"Unknown tactic: {tactic_id}")

    entry = STATE["tactics"][use_arch][tactic_id]
    a = entry["arrays"]
    df = STATE["df"]
    ridx = a["row_idx"].astype(int)
    sub = df.iloc[ridx]

    # Pick best variant by 5-Fold ROC-AUC and ALSO expose ALL 3 variants (scratch / warmstart / global)
    mm_t = STATE["multi_metrics"].get("per_tactic", {}).get(tactic_id, {})
    best_vk = max(("global", "scratch", "warmstart"), key=lambda vk: mm_t.get(f"{use_arch}_{vk}", {}).get("roc_auc", 0.0))
    kpi = mm_t.get(f"{use_arch}_{best_vk}", {})
    raw_kpi = mm_t.get("raw", {})
    rule_kpi = mm_t.get("rule", {})
    cl_prof = STATE["cluster_study"].get(use_arch, {}).get("per_tactic", {}).get(tactic_id, {})
    c4_arr = a["cluster_c4_euc"].astype(int).tolist() if "cluster_c4_euc" in a else [0] * len(ridx)
    sm_best = entry["summary"]["models"][best_vk]
    sm_raw = entry["summary"]["models"]["raw"]

    variants_out = {}
    for vk in ("scratch", "warmstart", "global"):
        sm_v = entry["summary"]["models"][vk]
        variants_out[vk] = {
            "kpi": mm_t.get(f"{use_arch}_{vk}", {}),
            "umap_euc_x": np.round(a[f"{vk}_disc_umap_euc"][:, 0], 4).tolist(),
            "umap_euc_y": np.round(a[f"{vk}_disc_umap_euc"][:, 1], 4).tolist(),
            "pre_umap_x": np.round(a[f"{vk}_pre_umap"][:, 0], 4).tolist() if f"{vk}_pre_umap" in a else [],
            "pre_umap_y": np.round(a[f"{vk}_pre_umap"][:, 1], 4).tolist() if f"{vk}_pre_umap" in a else [],
            "fisher": sm_v["full_disc_2d"].get("umap_euc", {}).get("fisher_2d", 0.0),
            "knn15_lift": sm_v["full_disc_2d"].get("umap_euc", {}).get("knn15_lift", 1.0),
            "e_pos": sm_v.get("e_pos", []),
            "e_time": sm_v.get("e_time", []),
            "physical_correlations": sm_v.get("physical_correlations", []),
        }

    return {
        "arch": use_arch,
        "best_variant": best_vk,
        "summary": {
            "id": tactic_id,
            "short_label": entry["summary"]["short_label"],
            "title": entry["summary"]["title"],
            "n_plays": int(len(ridx)),
            "n_breakdowns": int(a["y_bd"].sum()),
        },
        "kpi": kpi,
        "raw_kpi": raw_kpi,
        "rule_kpi": rule_kpi,
        "variants": variants_out,
        "model_2d": {
            "umap_euc_x": np.round(a[f"{best_vk}_disc_umap_euc"][:, 0], 4).tolist(),
            "umap_euc_y": np.round(a[f"{best_vk}_disc_umap_euc"][:, 1], 4).tolist(),
            "fisher": sm_best["full_disc_2d"].get("umap_euc", {}).get("fisher_2d", 0.0),
            "knn15_lift": sm_best["full_disc_2d"].get("umap_euc", {}).get("knn15_lift", 1.0),
        },
        "raw_2d": {
            "pre_umap_x": np.round(a["raw_pre_umap"][:, 0], 4).tolist(),
            "pre_umap_y": np.round(a["raw_pre_umap"][:, 1], 4).tolist(),
            "disc_umap_euc_x": np.round(a["raw_disc_umap_euc"][:, 0], 4).tolist(),
            "disc_umap_euc_y": np.round(a["raw_disc_umap_euc"][:, 1], 4).tolist(),
            "pre_fisher": sm_raw["full_disc_2d"].get("pre_umap", {}).get("fisher_2d", 0.0),
            "disc_fisher": sm_raw["full_disc_2d"].get("umap_euc", {}).get("fisher_2d", 0.0),
        },
        "cluster_profile": cl_prof,
        "plays": {
            "row_idx": ridx.tolist(),
            "y_bd": a["y_bd"].astype(int).tolist(),
            "cluster_c4": c4_arr,
            "outcome_4way": sub["outcome_4way"].astype(int).tolist(),
            "disguise_4way": sub["disguise_id"].astype(int).tolist(),
            "off_team": sub["off_team"].astype(str).tolist(),
            "def_team": sub["def_team"].astype(str).tolist(),
            "off_form": sub["off_form"].astype(str).tolist(),
            "yards": np.round(sub["yards"].to_numpy(float), 1).tolist(),
            "epa": np.round(sub["epa"].to_numpy(float), 2).tolist(),
            "pass_result": sub["pass_result"].astype(str).tolist(),
            "air_yards": np.round(sub["air_yards"].to_numpy(float), 1).tolist(),
            "vlev_throw_yd": np.round(sub["vlev_throw_yd"].to_numpy(float), 1).tolist(),
            "target_route": sub["target_route"].astype(str).tolist(),
        },
    }


@app.get("/api/route/{rc_id}")
def get_route_view(rc_id: str, arch: str = "orig") -> dict:
    use_arch = arch if arch in ("orig", "sem") else "orig"
    if rc_id not in STATE["route_bundles"][use_arch]:
        raise HTTPException(status_code=404, detail=f"Unknown route concept: {rc_id}")

    ent = STATE["route_bundles"][use_arch][rc_id]
    a = ent["arrays"]
    ridx = a["row_idx"].astype(int)
    sub = STATE["df"].iloc[ridx]

    cl_prof = STATE["disguise_report"]["within_route_clusters"][use_arch][rc_id]
    best_vk = cl_prof["best_variant"]
    co_meta = next(c for c in STATE["route_report"]["cohorts"] if c["id"] == rc_id)
    co_bd = STATE["route_report"]["per_cohort"][rc_id]["targets"]["breakdown"]
    twins = STATE["route_report"]["twin_route_analysis"]["top_pairs_by_family"].get(rc_id, [])
    st_rt = STATE["st_report"]["per_concept"][use_arch][rc_id]
    sm_best = ent["summary"]["models"][best_vk]
    rc_variants = {}
    for vk in ("warmstart", "global"):
        sm_v = ent["summary"]["models"][vk]
        mk_rep = f"{use_arch}_{'global' if vk == 'global' else 'route_warm'}"
        rc_variants[vk] = {
            "x": np.round(a[f"{vk}_disc_umap_euc"][:, 0], 4).tolist(),
            "y": np.round(a[f"{vk}_disc_umap_euc"][:, 1], 4).tolist(),
            "fisher": sm_v["umap_euc"]["fisher_2d"],
            "knn15_lift": sm_v["umap_euc"]["knn15_lift"],
            "roc_auc": co_bd[mk_rep]["roc_auc"],
            "shift_jitter_roc": co_bd[mk_rep]["shift_jitter_roc"],
        }

    return {
        "arch": use_arch,
        "best_variant": best_vk,
        "cohort": co_meta,
        "variants": rc_variants,
        "metrics_bd": {
            "raw": co_bd["raw"]["roc_auc"],
            "rule": co_bd["rule"]["roc_auc"],
            "model": co_bd[f"{use_arch}_{'global' if best_vk == 'global' else 'route_warm'}"]["roc_auc"],
        },
        "model_2d": {
            "x": np.round(a[f"{best_vk}_disc_umap_euc"][:, 0], 4).tolist(),
            "y": np.round(a[f"{best_vk}_disc_umap_euc"][:, 1], 4).tolist(),
            "fisher": sm_best["umap_euc"]["fisher_2d"],
            "knn15_lift": sm_best["umap_euc"]["knn15_lift"],
        },
        "cluster_profile": cl_prof,
        "st_role_time": st_rt,
        "twin_pairs": twins[:12],
        "plays": {
            "row_idx": ridx.tolist(),
            "y_bd": a["y_bd"].astype(int).tolist(),
            "cluster_c4": a["cluster_c4_euc"].astype(int).tolist(),
            "disguise_4way": sub["disguise_id"].astype(int).tolist(),
            "target_route": sub["target_route"].astype(str).tolist(),
            "off_team": sub["off_team"].astype(str).tolist(),
            "def_team": sub["def_team"].astype(str).tolist(),
            "yards": np.round(sub["yards"].to_numpy(float), 1).tolist(),
            "epa": np.round(sub["epa"].to_numpy(float), 2).tolist(),
            "pass_result": sub["pass_result"].astype(str).tolist(),
            "air_yards": np.round(sub["air_yards"].to_numpy(float), 1).tolist(),
            "vlev_throw_yd": np.round(sub["vlev_throw_yd"].to_numpy(float), 1).tolist(),
        },
    }


class LiveTulcaReq(BaseModel):
    tactic_id: str = "off_3x1_Trips"
    arch: str = "sem"
    model_variant: str = "warmstart"
    target_mode: str = "breakdown"   # breakdown | productive_comp | coverage_disguise | vertical_stack | complete
    pos_indices: List[int] = list(range(14))
    time_start: int = 1
    time_end: int = 16
    mode: str = "disc"               # disc | cont
    proj_method: str = "pca"         # pca | umap


@app.post("/api/live_tulca")
def compute_live_tulca(req: LiveTulcaReq) -> dict:
    t0 = time.perf_counter()
    use_arch = req.arch if req.arch in ("orig", "sem") else "sem"
    if req.tactic_id not in STATE["tactics"][use_arch]:
        raise HTTPException(status_code=404, detail=f"Unknown tactic: {req.tactic_id}")

    entry = STATE["tactics"][use_arch][req.tactic_id]
    a = entry["arrays"]
    ridx = a["row_idx"].astype(int)
    sub = STATE["df"].iloc[ridx]

    local_mask = np.ones(len(ridx), dtype=bool)
    if req.target_mode == "breakdown":
        y_full = a["y_bd"].astype(np.int64)
        c0_lbl, c1_lbl = "通常守備", "守備崩壊 (BD)"
    elif req.target_mode == "productive_comp":
        local_mask &= (sub["is_complete"].to_numpy(int) == 1)
        y_full = (sub["epa"].to_numpy(float) > 0.0).astype(np.int64)
        c0_lbl, c1_lbl = "罠パス成功 (EPA≦0)", "有効パス成功 (EPA>0)"
    elif req.target_mode == "coverage_disguise":
        y_full = sub["is_disguised"].to_numpy(dtype=np.int64)
        c0_lbl, c1_lbl = "正直シェル維持", "カバレッジ偽装・回転"
    elif req.target_mode == "vertical_stack":
        y_full = (sub["vlev_throw_yd"].to_numpy(float) < 0.0).astype(np.int64)
        c0_lbl, c1_lbl = "上から蓋 (VLev≧0)", "縦スタック突破 (VLev<0)"
    elif req.target_mode == "complete":
        y_full = sub["is_complete"].to_numpy(dtype=np.int64)
        c0_lbl, c1_lbl = "不成功 / INT", "パス成功 (C)"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown target_mode: {req.target_mode}")

    lidx = np.flatnonzero(local_mask)
    y_sub = y_full[lidx]
    if len(lidx) < 30 or y_sub.sum() < 5 or (len(y_sub) - y_sub.sum()) < 5:
        raise HTTPException(status_code=400, detail="選択条件のサンプル数が不足しています。")

    if req.model_variant in ("scratch", "warmstart", "global"):
        X_base = a[f"{req.model_variant}_X_live"].astype(np.float32)
    else:
        X_base = STATE["plays"]["X_raw"][ridx]

    pos_idx = sorted({i for i in req.pos_indices if 0 <= i < 14})
    if len(pos_idx) < 2:
        raise HTTPException(status_code=400, detail="位置ノードを2つ以上選択してください。")
    t_s = max(1, min(15, req.time_start))
    t_e = max(t_s + 1, min(16, req.time_end))
    time_idx = list(range(t_s - 1, t_e))

    w_tg = np.array([0.0, 1.0] if req.mode == "cont" else [0.0, 0.0], dtype=np.float64)
    w_bg = np.array([1.0, 0.0] if req.mode == "cont" else [1.0, 1.0], dtype=np.float64)
    n_comps = (min(4, len(pos_idx)), min(4, len(time_idx)), min(4, X_base.shape[3]))

    ckey = (use_arch, req.tactic_id, req.model_variant, req.target_mode, tuple(pos_idx), tuple(time_idx), n_comps)
    cache: OrderedDict = STATE["live_cache"]
    if ckey in cache:
        tm, X_std = cache.pop(ckey)
        cache[ckey] = (tm, X_std)
        gb = 0.30 * (X_std.size / max(X_std.shape[1:]))
        tm.alphas_ = [None] * 3
        tm.fit_with_new_weights(w_tg=w_tg, w_bg=w_bg, w_bw=np.array([1.0, 1.0]), gamma_a=1e-3 * gb, gamma_b=gb)
    else:
        X_sub = X_base[np.ix_(lidx, pos_idx, time_idx, list(range(X_base.shape[3])))]
        X_std_f64 = tl.fold(StandardScaler().fit_transform(tl.unfold(X_sub, 0)), 0, X_sub.shape).astype(np.float64)
        X_std = X_std_f64.astype(np.float32)
        gb = 0.30 * (X_std_f64.size / max(X_std_f64.shape[1:]))
        tm = TULCA(n_components=np.array(n_comps), w_tg=w_tg, w_bg=w_bg, w_bw=np.array([1.0, 1.0]), gamma_a=1e-3 * gb, gamma_b=gb)
        tm.fit(X_std_f64, y_sub)
        cache[ckey] = (tm, X_std)
        if len(cache) > MAX_LIVE_CACHE:
            cache.popitem(last=False)

    Z = X_std
    for mi, M in enumerate(tm.Ms_):
        Z = tl.tenalg.mode_dot(Z, M.astype(np.float32).T, mi + 1)

    pts = project_z_2d(Z, y_sub, req.proj_method)
    f2d = compute_fisher_2d(pts, y_sub)
    F_core = tl.unfold(Z, 0).astype(np.float64)
    mu0, mu1 = F_core[y_sub == 0].mean(axis=0), F_core[y_sub == 1].mean(axis=0)
    cov_p = np.cov(F_core, rowvar=False) + 1e-2 * np.eye(F_core.shape[1])
    sc = F_core @ np.linalg.solve(cov_p, mu1 - mu0)

    M_pos, M_time = tm.Ms_[0], tm.Ms_[1]
    ep = np.sum(M_pos ** 2, axis=1)
    et = np.sum(M_time ** 2, axis=1)
    e_pos_full = np.zeros(14, dtype=np.float32)
    e_time_full = np.zeros(16, dtype=np.float32)
    for li, pv in enumerate(pos_idx):
        e_pos_full[pv] = float(ep[li] / max(ep.sum(), 1e-12))
    for li, tv in enumerate(time_idx):
        e_time_full[tv] = float(et[li] / max(et.sum(), 1e-12))

    # Weighted physical correlations
    g_ridx = ridx[lidx]
    tac_sub = STATE["plays"]["X_tactical"][np.ix_(g_ridx, pos_idx, time_idx, list(range(8)))]
    non_ball = [li for li, ov in enumerate(pos_idx) if ov != 0] or list(range(len(pos_idx)))
    w_vt = np.abs(M_pos[non_ball, 0:1]).astype(np.float32) * np.abs(M_time[None, :, 0]).astype(np.float32)
    w_vt /= float(w_vt.sum()) + 1e-12
    tac_play = np.tensordot(tac_sub[:, non_ball, :, :], w_vt, axes=([1, 2], [0, 1]))
    ax1 = pts[:, 0].astype(np.float64) - float(pts[:, 0].mean())
    ax1_n = float(np.sqrt(np.sum(ax1 ** 2)) + 1e-12)
    corrs = []
    for ch, nm in enumerate(STATE["plays"]["tactical_names"]):
        tc = tac_play[:, ch].astype(np.float64) - float(tac_play[:, ch].mean())
        r = float(np.sum(ax1 * tc) / (ax1_n * float(np.sqrt(np.sum(tc ** 2)) + 1e-12)))
        corrs.append({"name": nm, "r": round(r, 3)})

    sub_l = STATE["df"].iloc[g_ridx]
    return {
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "n_plays": int(len(g_ridx)),
        "n_pos": int(y_sub.sum()),
        "c0_label": c0_lbl,
        "c1_label": c1_lbl,
        "fisher_2d": round(f2d, 4),
        "roc_auc": round(float(roc_auc_score(y_sub, sc)), 4),
        "pr_auc": round(float(average_precision_score(y_sub, sc)), 4),
        "x": np.round(pts[:, 0], 4).tolist(),
        "y": np.round(pts[:, 1], 4).tolist(),
        "y_bin": y_sub.tolist(),
        "row_idx": g_ridx.tolist(),
        "off_team": sub_l["off_team"].astype(str).tolist(),
        "def_team": sub_l["def_team"].astype(str).tolist(),
        "yards": np.round(sub_l["yards"].to_numpy(float), 1).tolist(),
        "epa": np.round(sub_l["epa"].to_numpy(float), 2).tolist(),
        "pass_result": sub_l["pass_result"].astype(str).tolist(),
        "e_pos": np.round(e_pos_full, 4).tolist(),
        "e_time": np.round(e_time_full, 4).tolist(),
        "physical_correlations": corrs,
    }


@app.get("/api/play/{row_idx}")
def get_play(row_idx: int) -> dict:
    p = STATE["plays"]
    df = STATE["df"]
    if row_idx < 0 or row_idx >= len(df):
        raise HTTPException(status_code=404, detail="Play index out of range")

    r = df.iloc[row_idx]
    traj = p["traj"][row_idx]
    oy0 = float(p["origin_y0"][row_idx])
    off_routes = ["", "QB", str(r["off1_route"]), str(r["off2_route"]), str(r["off3_route"]), str(r["off4_route"]), str(r["off5_route"])]
    disg_mode = str(r["disguise_key"])
    disg_ja = str(STATE["disguise_report"]["disguise_labels"]["ja"].get(disg_mode, disg_mode))

    sa = STATE["st_arrays"]
    s_o = sa["S_orig"][row_idx].astype(np.float32)
    s_s = sa["S_sem"][row_idx].astype(np.float32)
    tau_thr = int(sa["tau_thr"][row_idx])
    r_ids = sa["role_id"][row_idx].astype(int).tolist()
    r_shorts = STATE["st_report"]["role_labels"]["short"]

    def _dec(mat: np.ndarray) -> dict:
        pre = mat[:, : tau_thr + 1]
        def _e(idx):
            pi, ti = int(idx[0]), int(idx[1])
            return {"v": pi + 1, "p": pi, "tau": ti, "val": round(float(mat[pi, ti]), 3), "role": r_shorts[r_ids[pi]]}
        return {
            "pre_pos": _e(np.unravel_index(np.argmax(pre), pre.shape)),
            "all_pos": _e(np.unravel_index(np.argmax(mat), mat.shape)),
            "pre_neg": _e(np.unravel_index(np.argmin(pre), pre.shape)),
            "all_neg": _e(np.unravel_index(np.argmin(mat), mat.shape)),
        }

    return {
        "row_idx": row_idx,
        "gameId": int(p["game_ids"][row_idx]),
        "playId": int(p["play_ids"][row_idx]),
        "week": int(r["week"]),
        "down": int(r["down"]),
        "yardsToGo": float(r["yards_to_go"]),
        "offTeam": str(r["off_team"]),
        "defTeam": str(r["def_team"]),
        "passResult": str(r["pass_result"]),
        "yards": round(float(r["yards"]), 1),
        "epa": round(float(r["epa"]), 2),
        "isBreakdown": int(r["is_breakdown"]),
        "offForm": str(r["off_form"]),
        "defShell": str(r["def_shell"]),
        "routeFamily": str(r["route_family_id"]),
        "routeCombo": str(r["route_combo_sorted"]),
        "targetRoute": str(r["target_route"]),
        "offRoutes": off_routes,
        "disguiseMode": disg_mode,
        "disguiseLabelJa": disg_ja,
        "safetyRotYd": round(float(r["safety_rot_disp_yd"]), 1),
        "durationSec": round(float(p["orig_lengths"][row_idx] * 0.1), 1),
        "sidelineBottomY": round(-oy0, 2),
        "sidelineTopY": round(53.3 - oy0, 2),
        "description": str(r["description"]),
        "x": np.round(traj[0], 2).tolist(),
        "y": np.round(traj[1], 2).tolist(),
        "s": np.round(traj[2], 2).tolist(),
        "stAttr": {
            "s_orig": np.round(s_o, 3).tolist(),
            "s_sem": np.round(s_s, 3).tolist(),
            "tau_thr": tau_thr,
            "t_throw_idx": int(r["t_throw_idx"]),
            "role_ids": r_ids,
            "role_shorts": r_shorts,
            "oof_logit_orig": round(float(sa["oof_logit_orig"][row_idx]), 3),
            "oof_logit_sem": round(float(sa["oof_logit_sem"][row_idx]), 3),
            "decisive_orig": _dec(s_o),
            "decisive_sem": _dec(s_s),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SA-TDGFormer × 4D TULCA Paper Visual Analytics Studio")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8525)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
