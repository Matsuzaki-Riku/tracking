"""
Dual-Architecture Per-Tactic SA-TDGFormer × 4D TULCA Studio (`tactic_tulca_app.py`).

Dedicated FastAPI web application for exploring, comparing, and live-recomputing
4th-order TULCA across 11 No-Blitz tactics (N=2,492):
  - 3 Offense Tactics: 3x1_Trips, 2x2_Balanced, Condensed_Bunch
  - 4 Defense Tactics: 1High_Press (Cov1/P3), 1High_Off (Cov3), 2High_Press (Cov2), 2High_Off (Cov4/T2)
  - 4 Exact Matchups : 3x1×1-High, 3x1×2-High, 2x2×1-High, 2x2×2-High

Supports BOTH architectures side-by-side:
  - `sem`  : Proposed Semantic SA-TDGFormer (8ch tactical + 4ch dynamic edges + future delta, 32d)
  - `orig` : Original SA-TDGFormer (raw x,y,s input, AGCN+TDCN 256d + ST-Transformer 256d, Direct D=512)

Also serves the unified 5-Axis / 14-Metric Evaluation Suite (`multi_metrics_11tactics.json`)
and 3 comparative figures via `/api/figure/{fig_key}`.

Run:
  /home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/tactic_tulca_app.py --port 8520
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import tensorly as tl
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tulca import TULCA
import umap

from noblitz_comprehensive_experiments import prepare_graph_tensors


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
PRETHROW_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz"
STUDIO_DIR = BASE_DIR / "outputs/per_tactic_studio"
ORIG_MODELS_DIR = STUDIO_DIR / "models"
SEM_MODELS_DIR = STUDIO_DIR / "models_semantic"
ORIG_MASTER = STUDIO_DIR / "master_tactic_studio_report.json"
SEM_MASTER = STUDIO_DIR / "master_semantic_studio_report.json"
MULTI_METRICS_PATH = STUDIO_DIR / "multi_metrics_11tactics.json"
HTML_PATH = BASE_DIR / "static/tactic_studio.html"

app = FastAPI(title="Dual-Architecture Per-Tactic SA-TDGFormer × TULCA Studio")

STATE: Dict = {
    "masters": {},       # "orig" / "sem"
    "tactics": {},       # "orig" / "sem" -> tid -> {"summary", "arrays"}
    "multi_metrics": {},
    "umap_study": {},
    "cluster_study": {},
    "cluster_df": None,
    "pcomp": {"metrics": {}, "clusters": {}, "bundles": {"orig": {}, "sem": {}}},
    "beyond_conditions": {},
    "route_study": {"report": {}, "df": None, "bundles": {"orig": {}, "sem": {}}},
    "route_disguise": {"report": {}, "df": None},
    "st_attr": {"report": {}, "arrays": None},
    "figure_map": {},
    "plays": {},
    "live_cache": OrderedDict(),
}
MAX_LIVE_CACHE = 48


def compute_fisher_2d(pts: np.ndarray, y: np.ndarray) -> float:
    p0 = pts[y == 0]
    p1 = pts[y == 1]
    if len(p0) < 2 or len(p1) < 2:
        return 0.0
    diff_sq = float(np.sum((p1.mean(axis=0) - p0.mean(axis=0)) ** 2))
    var_sum = float(np.var(p0, axis=0).sum() + np.var(p1, axis=0).sum() + 1e-9)
    return diff_sq / var_sum


def project_z_2d(Z: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    F_flat = tl.unfold(Z, 0).astype(np.float32)
    if F_flat.shape[1] < 2:
        pts = np.column_stack([F_flat[:, 0], np.zeros(len(F_flat))])
    elif method == "cp" and min(Z.shape[1:]) >= 2:
        try:
            _, factors = tl.decomposition.parafac(
                Z.astype(np.float32, copy=False), rank=2, init="svd", random_state=42, n_iter_max=25, tol=1e-4
            )
            pts = factors[0].copy()
        except Exception:
            pts = PCA(n_components=2, random_state=42).fit_transform(F_flat)
    elif method == "umap":
        try:
            n_nb = min(20, max(8, len(y) // 8))
            pts = umap.UMAP(n_components=2, n_neighbors=n_nb, min_dist=0.25, metric="cosine", random_state=42).fit_transform(F_flat)
        except Exception:
            pts = PCA(n_components=2, random_state=42).fit_transform(F_flat)
    elif method == "umap_euc":
        try:
            n_nb = min(20, max(8, len(y) // 8))
            pts = umap.UMAP(n_components=2, n_neighbors=n_nb, min_dist=0.20, metric="euclidean", random_state=42).fit_transform(F_flat)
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
    return pts.astype(np.float32)


def startup_load() -> None:
    t0 = time.time()
    z = np.load(LABELED_NPZ, allow_pickle=False)
    plays_df = pd.read_csv(
        DATA_DIR / "plays.csv",
        usecols=["gameId", "playId", "possessionTeam", "down", "yardsToGo", "playDescription"],
    )
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])

    game_ids = z["game_ids"].astype(np.int64)
    play_ids = z["play_ids"].astype(np.int64)
    meta = (
        pd.DataFrame({"gameId": game_ids, "playId": play_ids})
        .merge(plays_df, on=["gameId", "playId"], how="left")
        .merge(games_df, on="gameId", how="left")
    )
    off_team = meta["possessionTeam"].fillna("UNK").astype(str).to_numpy()
    def_team = np.where(meta["possessionTeam"] == meta["homeTeamAbbr"], meta["visitorTeamAbbr"], meta["homeTeamAbbr"]).astype(str)

    xy_rms, s_mean, s_std = float(z["xy_rms"]), float(z["s_mean"]), float(z["s_std"])
    traj_arr = z["data"].astype(np.float32).copy()
    traj_arr[:, 0:2] *= xy_rms
    traj_arr[:, 2] = traj_arr[:, 2] * s_std + s_mean

    traj_pre, pre_lens = None, None
    if PRETHROW_NPZ.exists():
        zp = np.load(PRETHROW_NPZ)
        pr = zp["data"].astype(np.float32).copy()
        pr[:, 0:2] *= float(zp["xy_rms"])
        pr[:, 2] = pr[:, 2] * float(zp["s_std"]) + float(zp["s_mean"])
        traj_pre = pr
        pre_lens = zp["orig_lengths"].astype(np.int32)

    g_bundle = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    X_raw = np.transpose(g_bundle["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_tac = np.transpose(g_bundle["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    epa = np.where(np.isnan(z["epa"]), 0.0, z["epa"]).astype(np.float32)
    yards = np.where(np.isnan(z["playResult"]), 0.0, z["playResult"]).astype(np.float32)

    STATE["plays"] = {
        "game_ids": game_ids,
        "play_ids": play_ids,
        "off_team": off_team,
        "def_team": def_team,
        "week": pd.to_numeric(meta["week"], errors="coerce").fillna(0).astype(int).to_numpy(),
        "down": pd.to_numeric(meta["down"], errors="coerce").fillna(0).astype(int).to_numpy(),
        "yards_to_go": pd.to_numeric(meta["yardsToGo"], errors="coerce").fillna(10.0).to_numpy(dtype=np.float32),
        "desc": meta["playDescription"].fillna("").astype(str).to_numpy(),
        "off_form": z["off_form"].astype(str),
        "def_shell": z["def_shell"].astype(str),
        "shell_2": z["shell_2"].astype(str),
        "personnel_o": z["personnelO"].astype(str),
        "off_spread0_yd": z["off_spread0_yd"].astype(np.float32),
        "cb_depth0_yd": z["cb_depth0_yd"].astype(np.float32),
        "pass_result": z["passResult"].astype(str),
        "yards": yards,
        "epa": epa,
        "is_bd": z["is_breakdown"].astype(np.int64),
        "origin_y0": z["origin_y0"].astype(np.float32),
        "orig_lengths": z["orig_lengths"].astype(np.int32),
        "pre_lengths": pre_lens,
        "traj_arrived": traj_arr,
        "traj_prethrow": traj_pre,
        "X_raw": X_raw,
        "X_tactical": X_tac,
        "node_names": list(g_bundle["node_names"]),
        "tactical_names": list(g_bundle["feature_names"]),
    }

    STATE["masters"] = {}
    STATE["tactics"] = {}
    for arch, mpath, mdir in [
        ("orig", ORIG_MASTER, ORIG_MODELS_DIR),
        ("sem", SEM_MASTER, SEM_MODELS_DIR),
    ]:
        if not mpath.exists():
            continue
        STATE["masters"][arch] = json.loads(mpath.read_text(encoding="utf-8"))
        STATE["tactics"][arch] = {}
        for tsum in STATE["masters"][arch]["tactics"]:
            tid = tsum["id"]
            # Always read latest per-tactic summary.json (includes trustworthiness!)
            sp = mdir / tid / "summary.json"
            cur_sum = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else tsum
            bz = np.load(mdir / tid / "tulca_bundle.npz")
            STATE["tactics"][arch][tid] = {"summary": cur_sum, "arrays": {k: bz[k] for k in bz.files}}

    if MULTI_METRICS_PATH.exists():
        mm = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
        STATE["multi_metrics"] = mm
        STATE["figure_map"] = {fg["key"]: BASE_DIR / fg["file"] for fg in mm.get("figures", [])}

    umap_rep_path = STUDIO_DIR / "umap_study/per_tactic_umap_report.json"
    if umap_rep_path.exists():
        STATE["umap_study"] = json.loads(umap_rep_path.read_text(encoding="utf-8"))

    cl_rep_path = STUDIO_DIR / "cluster_study/umap_cluster_characteristics_report.json"
    cl_csv_path = STUDIO_DIR / "cluster_study/noblitz2492_physical_and_cluster_profiles.csv"
    if cl_rep_path.exists():
        STATE["cluster_study"] = json.loads(cl_rep_path.read_text(encoding="utf-8"))
    if cl_csv_path.exists():
        STATE["cluster_df"] = pd.read_csv(cl_csv_path)

    pc_dir = STUDIO_DIR / "pass_completion_study"
    pc_met_p = pc_dir / "pass_comp_metrics_and_umap_report.json"
    pc_cl_p = pc_dir / "pass_comp_cluster_report.json"
    if pc_met_p.exists() and pc_cl_p.exists():
        STATE["pcomp"]["metrics"] = json.loads(pc_met_p.read_text(encoding="utf-8"))
        STATE["pcomp"]["clusters"] = json.loads(pc_cl_p.read_text(encoding="utf-8"))
        for arch, bdir in [("orig", pc_dir / "bundles_orig"), ("sem", pc_dir / "bundles_sem")]:
            STATE["pcomp"]["bundles"][arch] = {}
            if bdir.exists():
                for npzf in bdir.glob("*.npz"):
                    bz = np.load(npzf, allow_pickle=False)
                    arrs = {k: bz[k] for k in bz.files}
                    sum_obj = json.loads(str(arrs["summary_json"][0])) if "summary_json" in arrs else {"models": {}}
                    STATE["pcomp"]["bundles"][arch][npzf.stem] = {"summary": sum_obj, "arrays": arrs}

    bc_path = STUDIO_DIR / "beyond_conditions_study/beyond_conditions_report.json"
    if bc_path.exists():
        STATE["beyond_conditions"] = json.loads(bc_path.read_text(encoding="utf-8"))

    rc_csv = BASE_DIR / "data/tactic_labeled/noblitz2492_official_route_combinations.csv"
    rc_dir = STUDIO_DIR / "route_combo_study"
    rc_rep = rc_dir / "route_combo_report.json"
    if rc_csv.exists():
        STATE["route_study"]["df"] = pd.read_csv(rc_csv)
    if rc_rep.exists():
        STATE["route_study"]["report"] = json.loads(rc_rep.read_text(encoding="utf-8"))
        for arch, bdir in [("orig", rc_dir / "bundles_orig"), ("sem", rc_dir / "bundles_sem")]:
            STATE["route_study"]["bundles"][arch] = {}
            if bdir.exists():
                for npzf in bdir.glob("*.npz"):
                    bz = np.load(npzf, allow_pickle=False)
                    arrs = {k: bz[k] for k in bz.files}
                    sum_obj = json.loads(str(arrs["summary_json"][0])) if "summary_json" in arrs else {"models": {}}
                    STATE["route_study"]["bundles"][arch][npzf.stem] = {"summary": sum_obj, "arrays": arrs}

    rd_dir = STUDIO_DIR / "route_disguise_cluster_study"
    rd_rep = rd_dir / "route_clusters_and_disguise_report.json"
    rd_csv = rd_dir / "noblitz2482_route_cluster_disguise.csv"
    if rd_rep.exists():
        STATE["route_disguise"]["report"] = json.loads(rd_rep.read_text(encoding="utf-8"))
    if rd_csv.exists():
        STATE["route_disguise"]["df"] = pd.read_csv(rd_csv)

    sa_dir = STUDIO_DIR / "spatiotemporal_attribution_study"
    sa_rep = sa_dir / "route_spatiotemporal_attribution_report.json"
    sa_npz = sa_dir / "play_st_attribution_2492.npz"
    if sa_rep.exists():
        STATE["st_attr"]["report"] = json.loads(sa_rep.read_text(encoding="utf-8"))
    if sa_npz.exists():
        with np.load(sa_npz, allow_pickle=False) as bz:
            STATE["st_attr"]["arrays"] = {k: bz[k] for k in bz.files}

    print(
        f"[Dual-Arch Tactic Studio] Loaded archs={list(STATE['tactics'].keys())}, "
        f"multi_metrics={bool(STATE['multi_metrics'])}, figs={len(STATE['figure_map'])} in {time.time() - t0:.2f}s!"
    )


@app.on_event("startup")
def _on_startup() -> None:
    startup_load()


@app.get("/")
def serve_root():
    if not HTML_PATH.exists():
        return HTMLResponse("<h1>Building tactic_studio.html...</h1>")
    return FileResponse(HTML_PATH)


@app.get("/api/catalog")
def get_catalog() -> dict:
    base_arch = "sem" if "sem" in STATE["masters"] else "orig"
    return {
        "available_archs": list(STATE["tactics"].keys()),
        "meta": STATE["masters"][base_arch]["meta"],
        "tactics_by_arch": {
            arch: [STATE["tactics"][arch][t["id"]]["summary"] for t in STATE["masters"][arch]["tactics"]]
            for arch in STATE["tactics"]
        },
        "tactics": [STATE["tactics"][base_arch][t["id"]]["summary"] for t in STATE["masters"][base_arch]["tactics"]],
        "multi_metrics": STATE["multi_metrics"],
        "umap_study_summary": STATE.get("umap_study", {}).get("macro_summary", {}),
        "cluster_study_pooled": {
            arch: STATE.get("cluster_study", {}).get(arch, {}).get("pooled_defense_4", {})
            for arch in ("orig", "sem")
        },
        "cluster_meta": STATE.get("cluster_study", {}).get("meta", {}).get("cluster_meta", []),
        "pcomp_metrics": STATE.get("pcomp", {}).get("metrics", {}),
        "pcomp_cluster_pooled": {
            arch: STATE.get("pcomp", {}).get("clusters", {}).get(arch, {}).get("pooled_defense_4", {})
            for arch in ("orig", "sem")
        },
        "beyond_conditions": STATE.get("beyond_conditions", {}),
        "route_combo_summary": STATE.get("route_study", {}).get("report", {}),
        "route_disguise_summary": {
            "meta": STATE.get("route_disguise", {}).get("report", {}).get("meta", {}),
            "disguise_labels": STATE.get("route_disguise", {}).get("report", {}).get("disguise_labels", {}),
            "pooled_disguise_stats": STATE.get("route_disguise", {}).get("report", {}).get("pooled_disguise_stats", {}),
            "disguise_matrix_6x4": STATE.get("route_disguise", {}).get("report", {}).get("disguise_matrix_6x4", {}),
            "disguise_impact_by_concept": STATE.get("route_disguise", {}).get("report", {}).get("disguise_impact_by_concept", {}),
            "disguise_detection_cv": STATE.get("route_disguise", {}).get("report", {}).get("disguise_detection_cv", {}),
        },
        "st_attribution_summary": {
            "meta": STATE.get("st_attr", {}).get("report", {}).get("meta", {}),
            "role_labels": STATE.get("st_attr", {}).get("report", {}).get("role_labels", {}),
            "phase_groups": STATE.get("st_attr", {}).get("report", {}).get("phase_groups", []),
        },
        "node_names": STATE["plays"]["node_names"],
        "tactical_names": STATE["plays"]["tactical_names"],
    }


@app.get("/api/figure/{fig_key}")
def get_figure(fig_key: str):
    fpath = STATE["figure_map"].get(fig_key)
    if fpath is None or not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Unknown figure key: {fig_key}")
    return FileResponse(fpath, media_type="image/png")


@app.get("/api/tactic/{tactic_id}")
def get_tactic_detail(tactic_id: str, arch: str = "sem", target: str = "breakdown") -> dict:
    use_arch = arch if arch in STATE["tactics"] else ("orig" if "orig" in STATE["tactics"] else "sem")
    if tactic_id not in STATE["tactics"][use_arch]:
        raise HTTPException(status_code=404, detail=f"Unknown tactic: {tactic_id}")
    p = STATE["plays"]

    if target == "complete" and tactic_id in STATE.get("pcomp", {}).get("bundles", {}).get(use_arch, {}):
        pe = STATE["pcomp"]["bundles"][use_arch][tactic_id]
        a = pe["arrays"]
        ridx = a["row_idx"].astype(int)
        base_sum = STATE["tactics"][use_arch][tactic_id]["summary"]
        models_out = {}
        for mk in ("scratch", "warmstart", "global", "raw"):
            models_out[mk] = {
                "disc_pca_x": np.round(a[f"{mk}_disc_pca"][:, 0], 4).tolist(),
                "disc_pca_y": np.round(a[f"{mk}_disc_pca"][:, 1], 4).tolist(),
                "disc_cp_x": [], "disc_cp_y": [], "disc_tsne_x": [], "disc_tsne_y": [],
                "disc_umap_x": np.round(a[f"{mk}_disc_umap"][:, 0], 4).tolist(),
                "disc_umap_y": np.round(a[f"{mk}_disc_umap"][:, 1], 4).tolist(),
                "disc_umap_euc_x": np.round(a[f"{mk}_disc_umap_euc"][:, 0], 4).tolist(),
                "disc_umap_euc_y": np.round(a[f"{mk}_disc_umap_euc"][:, 1], 4).tolist(),
                "pre_umap_x": np.round(a[f"{mk}_pre_umap"][:, 0], 4).tolist(),
                "pre_umap_y": np.round(a[f"{mk}_pre_umap"][:, 1], 4).tolist(),
                "cont_pca_x": np.round(a[f"{mk}_cont_pca"][:, 0], 4).tolist(),
                "cont_pca_y": np.round(a[f"{mk}_cont_pca"][:, 1], 4).tolist(),
                "cont_umap_x": np.round(a[f"{mk}_cont_umap"][:, 0], 4).tolist(),
                "cont_umap_y": np.round(a[f"{mk}_cont_umap"][:, 1], 4).tolist(),
                "axis1_score": np.round(a[f"{mk}_axis1_score"], 4).tolist(),
            }
        cl_prof = STATE["pcomp"]["clusters"].get(use_arch, {}).get("per_tactic", {}).get(tactic_id, {})
        c4_arr = a["cluster_c4_euc"].astype(int).tolist() if "cluster_c4_euc" in a else ([0] * len(ridx))
        cdf = STATE.get("cluster_df")
        extra_plays = {}
        if cdf is not None:
            sub_c = cdf.iloc[ridx]
            extra_plays = {
                "outcome_4way": sub_c["outcome_4way"].astype(int).tolist(),
                "air_yards": np.round(sub_c["air_yards"].to_numpy(), 1).tolist(),
                "vlev_throw_yd": np.round(sub_c["vlev_throw_yd"].to_numpy(), 1).tolist(),
                "sep_throw_yd": np.round(sub_c["sep_throw_yd"].to_numpy(), 1).tolist(),
                "sep_arrival_yd": np.round(sub_c["sep_arrival_yd"].to_numpy(), 1).tolist(),
                "db_closing_yd": np.round(sub_c["db_closing_yd"].to_numpy(), 1).tolist(),
                "time_to_throw_s": np.round(sub_c["time_to_throw_s"].to_numpy(), 2).tolist(),
            }
        merged_sum = {
            **base_sum,
            "n_complete": int(a["y_comp"].sum()),
            "models": pe["summary"]["models"],
        }
        return {
            "arch": use_arch,
            "target": "complete",
            "summary": merged_sum,
            "models_coords": models_out,
            "cluster_profile": cl_prof,
            "plays": {
                "row_idx": ridx.tolist(),
                "y_bd": a["y_comp"].astype(int).tolist(),
                "cluster_c4": c4_arr,
                **extra_plays,
                "off_team": p["off_team"][ridx].tolist(),
                "def_team": p["def_team"][ridx].tolist(),
                "week": p["week"][ridx].tolist(),
                "pass_result": p["pass_result"][ridx].tolist(),
                "yards": np.round(p["yards"][ridx], 1).tolist(),
                "epa": np.round(p["epa"][ridx], 2).tolist(),
                "off_form": p["off_form"][ridx].tolist(),
                "def_shell": p["def_shell"][ridx].tolist(),
                "off_spread_yd": np.round(p["off_spread0_yd"][ridx], 1).tolist(),
                "cb_depth_yd": np.round(p["cb_depth0_yd"][ridx], 1).tolist(),
                "desc": [str(s)[:115] for s in p["desc"][ridx]],
            },
            "node_names": p["node_names"],
            "tactical_names": p["tactical_names"],
        }

    entry = STATE["tactics"][use_arch][tactic_id]
    a = entry["arrays"]
    ridx = a["row_idx"].astype(int)

    models_out = {}
    for mk in ("scratch", "warmstart", "global", "raw"):
        models_out[mk] = {
            "disc_pca_x": np.round(a[f"{mk}_disc_pca"][:, 0], 4).tolist(),
            "disc_pca_y": np.round(a[f"{mk}_disc_pca"][:, 1], 4).tolist(),
            "disc_cp_x": np.round(a[f"{mk}_disc_cp"][:, 0], 4).tolist(),
            "disc_cp_y": np.round(a[f"{mk}_disc_cp"][:, 1], 4).tolist(),
            "disc_umap_x": np.round(a[f"{mk}_disc_umap"][:, 0], 4).tolist(),
            "disc_umap_y": np.round(a[f"{mk}_disc_umap"][:, 1], 4).tolist(),
            "disc_umap_euc_x": np.round(a[f"{mk}_disc_umap_euc"][:, 0], 4).tolist() if f"{mk}_disc_umap_euc" in a else [],
            "disc_umap_euc_y": np.round(a[f"{mk}_disc_umap_euc"][:, 1], 4).tolist() if f"{mk}_disc_umap_euc" in a else [],
            "pre_umap_x": np.round(a[f"{mk}_pre_umap"][:, 0], 4).tolist() if f"{mk}_pre_umap" in a else [],
            "pre_umap_y": np.round(a[f"{mk}_pre_umap"][:, 1], 4).tolist() if f"{mk}_pre_umap" in a else [],
            "disc_tsne_x": np.round(a[f"{mk}_disc_tsne"][:, 0], 4).tolist(),
            "disc_tsne_y": np.round(a[f"{mk}_disc_tsne"][:, 1], 4).tolist(),
            "cont_pca_x": np.round(a[f"{mk}_cont_pca"][:, 0], 4).tolist(),
            "cont_pca_y": np.round(a[f"{mk}_cont_pca"][:, 1], 4).tolist(),
            "cont_umap_x": np.round(a[f"{mk}_cont_umap"][:, 0], 4).tolist(),
            "cont_umap_y": np.round(a[f"{mk}_cont_umap"][:, 1], 4).tolist(),
            "axis1_score": np.round(a[f"{mk}_axis1_score"], 4).tolist(),
        }

    cl_prof = STATE.get("cluster_study", {}).get(use_arch, {}).get("per_tactic", {}).get(tactic_id, {})
    cdf = STATE.get("cluster_df")
    c4_arr = a["cluster_c4_euc"].astype(int).tolist() if "cluster_c4_euc" in a else ([0] * len(ridx))
    extra_plays = {}
    if cdf is not None:
        sub_c = cdf.iloc[ridx]
        extra_plays = {
            "outcome_4way": sub_c["outcome_4way"].astype(int).tolist(),
            "air_yards": np.round(sub_c["air_yards"].to_numpy(), 1).tolist(),
            "vlev_throw_yd": np.round(sub_c["vlev_throw_yd"].to_numpy(), 1).tolist(),
            "sep_throw_yd": np.round(sub_c["sep_throw_yd"].to_numpy(), 1).tolist(),
            "sep_arrival_yd": np.round(sub_c["sep_arrival_yd"].to_numpy(), 1).tolist(),
            "db_closing_yd": np.round(sub_c["db_closing_yd"].to_numpy(), 1).tolist(),
            "time_to_throw_s": np.round(sub_c["time_to_throw_s"].to_numpy(), 2).tolist(),
        }

    return {
        "arch": use_arch,
        "summary": entry["summary"],
        "models_coords": models_out,
        "cluster_profile": cl_prof,
        "plays": {
            "row_idx": ridx.tolist(),
            "y_bd": a["y_bd"].astype(int).tolist(),
            "cluster_c4": c4_arr,
            **extra_plays,
            "off_team": p["off_team"][ridx].tolist(),
            "def_team": p["def_team"][ridx].tolist(),
            "week": p["week"][ridx].tolist(),
            "pass_result": p["pass_result"][ridx].tolist(),
            "yards": np.round(p["yards"][ridx], 1).tolist(),
            "epa": np.round(p["epa"][ridx], 2).tolist(),
            "off_form": p["off_form"][ridx].tolist(),
            "def_shell": p["def_shell"][ridx].tolist(),
            "off_spread_yd": np.round(p["off_spread0_yd"][ridx], 1).tolist(),
            "cb_depth_yd": np.round(p["cb_depth0_yd"][ridx], 1).tolist(),
            "desc": [str(s)[:115] for s in p["desc"][ridx]],
        },
        "node_names": p["node_names"],
        "tactical_names": p["tactical_names"],
    }


class LiveTacticTulcaRequest(BaseModel):
    tactic_id: str = "off_3x1_Trips"
    arch: str = "sem"                   # "sem" | "orig"
    model_variant: str = "scratch"      # "scratch" | "warmstart" | "global" | "raw"
    target_mode: str = "breakdown"      # "breakdown" | "yards20" | "complete" | "epa_pos" | "opponent_tactic"
    pos_indices: List[int] = list(range(14))
    time_start: int = 1
    time_end: int = 16
    w_tg_0: float = 0.0
    w_tg_1: float = 0.0
    w_bg_0: float = 1.0
    w_bg_1: float = 1.0
    gamma_b_frac: float = 0.30
    n_comp: int = 4
    proj_method: str = "pca"


@app.post("/api/live_tactic_tulca")
def compute_live_tactic_tulca(req: LiveTacticTulcaRequest) -> dict:
    t0 = time.perf_counter()
    use_arch = req.arch if req.arch in STATE["tactics"] else "orig"
    if req.tactic_id not in STATE["tactics"][use_arch]:
        raise HTTPException(status_code=404, detail=f"Unknown tactic: {req.tactic_id}")
    entry = STATE["tactics"][use_arch][req.tactic_id]
    grp = entry["summary"]["group"]
    a = entry["arrays"]
    p = STATE["plays"]
    ridx = a["row_idx"].astype(int)

    local_mask = np.ones(len(ridx), dtype=bool)
    if req.target_mode == "breakdown":
        y_full = a["y_bd"].astype(np.int64)
        c0_name, c1_name = "通常守備 (Normal)", "守備崩壊 (Breakdown)"
    elif req.target_mode == "yards20":
        y_full = (p["yards"][ridx] >= 20.0).astype(np.int64)
        c0_name, c1_name = "20yd未満", "20yd以上爆発"
    elif req.target_mode == "complete":
        y_full = (p["pass_result"][ridx] == "C").astype(np.int64)
        c0_name, c1_name = "不成功 / INT", "パス成功 (Complete)"
    elif req.target_mode == "epa_pos":
        y_full = (p["epa"][ridx] > 0.0).astype(np.int64)
        c0_name, c1_name = "失敗 (EPA ≦ 0)", "成功 (EPA > 0)"
    elif req.target_mode == "productive_comp":
        local_mask &= (p["pass_result"][ridx] == "C")
        y_full = (p["epa"][ridx] > 0.0).astype(np.int64)
        c0_name, c1_name = "罠パス成功 (EPA ≦ 0)", "有効パス成功 (EPA > 0)"
    elif req.target_mode == "first_down":
        y_full = (p["yards"][ridx] >= p["yards_to_go"][ridx]).astype(np.int64)
        c0_name, c1_name = "更新失敗", "1st Down 更新"
    elif req.target_mode == "high_yac":
        cdf = STATE.get("cluster_df")
        if cdf is None:
            raise HTTPException(status_code=500, detail="cluster_df not loaded")
        sub_c = cdf.iloc[ridx]
        local_mask &= (p["pass_result"][ridx] == "C")
        yac = sub_c["yards"].to_numpy() - sub_c["air_yards"].to_numpy()
        y_full = (yac >= 5.0).astype(np.int64)
        c0_name, c1_name = "YAC < 5yd", "YAC ≧ 5yd 創出"
    elif req.target_mode == "safety_rotation":
        cdf = STATE.get("cluster_df")
        if cdf is None:
            raise HTTPException(status_code=500, detail="cluster_df not loaded")
        t_thr = cdf["t_throw_idx"].to_numpy(dtype=np.int64)[ridx]
        xa = p["traj_arrived"][ridx, 0]  # (N_c, 64, 14)
        n_d0 = (xa[:, 0, 7:14] >= 10.0).sum(axis=1)
        n_dt = (xa[np.arange(len(ridx)), t_thr, 7:14] >= 12.0).sum(axis=1)
        y_full = (n_d0 != np.clip(n_dt, 1, 2)).astype(np.int64)
        c0_name, c1_name = "固定シェル (Static)", "スナップ後回転 (Rotated)"
    elif req.target_mode == "vertical_stack":
        cdf = STATE.get("cluster_df")
        if cdf is None:
            raise HTTPException(status_code=500, detail="cluster_df not loaded")
        y_full = (cdf["vlev_throw_yd"].to_numpy()[ridx] < 0.0).astype(np.int64)
        c0_name, c1_name = "上から蓋 (VLev ≧ 0)", "縦スタック突破 (VLev < 0)"
    elif req.target_mode == "downfield_10":
        cdf = STATE.get("cluster_df")
        if cdf is None:
            raise HTTPException(status_code=500, detail="cluster_df not loaded")
        y_full = (cdf["air_yards"].to_numpy()[ridx] >= 10.0).astype(np.int64)
        c0_name, c1_name = "浅層 (Air < 10yd)", "中深層 (Air ≧ 10yd)"
    elif req.target_mode == "extended_pocket":
        cdf = STATE.get("cluster_df")
        if cdf is None:
            raise HTTPException(status_code=500, detail="cluster_df not loaded")
        sc = cdf.iloc[ridx]
        y_full = ((sc["time_to_throw_s"].to_numpy() >= 3.0) | (sc["qb_lat_move_yd"].to_numpy() >= 2.0)).astype(np.int64)
        c0_name, c1_name = "通常リズム (<3s)", "ポケット延長・スクランブル"
    elif req.target_mode == "heavy_personnel":
        y_full = (p["personnel_o"][ridx] != "1 RB, 1 TE, 3 WR").astype(np.int64)
        c0_name, c1_name = "11 Personnel", "重厚編成 (12/21等)"
    elif req.target_mode == "third_down":
        y_full = (p["down"][ridx] == 3).astype(np.int64)
        c0_name, c1_name = "1st/2nd Down", "3rd Down 勝負"
    elif req.target_mode == "opponent_tactic":
        if grp == "offense":
            y_full = (p["shell_2"][ridx] == "2-High").astype(np.int64)
            c0_name, c1_name = "相手守備: 1-High", "相手守備: 2-High"
        elif grp == "defense":
            of_sub = p["off_form"][ridx]
            local_mask &= np.isin(of_sub, ["3x1_Trips", "2x2_Balanced"])
            y_full = (of_sub == "3x1_Trips").astype(np.int64)
            c0_name, c1_name = "相手攻撃: 2x2_Balanced", "相手攻撃: 3x1_Trips"
        else:
            y_full = (p["pass_result"][ridx] == "C").astype(np.int64)
            c0_name, c1_name = "不成功 / INT", "パス成功 (Complete)"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown target_mode: {req.target_mode}")

    lidx = np.flatnonzero(local_mask)
    y_sub = y_full[lidx]
    if len(lidx) < 30 or int((y_sub == 0).sum()) < 5 or int((y_sub == 1).sum()) < 5:
        raise HTTPException(status_code=400, detail="選択条件でのサンプル数が不足しています。")

    if req.model_variant in ("scratch", "warmstart", "global"):
        X_base = a[f"{req.model_variant}_X_live"].astype(np.float32)
    elif req.model_variant == "raw":
        X_base = p["X_raw"][ridx]
    else:
        raise HTTPException(status_code=400, detail=f"Unknown model_variant: {req.model_variant}")

    pos_idx = sorted({i for i in req.pos_indices if 0 <= i < 14})
    if len(pos_idx) < 2:
        raise HTTPException(status_code=400, detail="位置ノードを2つ以上選択してください。")
    t_s = max(1, min(15, req.time_start))
    t_e = max(t_s + 1, min(16, req.time_end))
    time_idx = list(range(t_s - 1, t_e))

    nc = max(2, min(4, req.n_comp))
    n_comps = (max(1, min(len(pos_idx), nc)), max(1, min(len(time_idx), nc)), max(1, min(X_base.shape[3], nc)))
    gb_frac = max(0.02, float(req.gamma_b_frac))

    ckey = (use_arch, req.tactic_id, req.model_variant, req.target_mode, tuple(pos_idx), tuple(time_idx), n_comps)
    cache: OrderedDict = STATE["live_cache"]
    if ckey in cache:
        cache_hit = True
        tm, X_std = cache.pop(ckey)
        cache[ckey] = (tm, X_std)
        gb_val = gb_frac * (X_std.size / max(X_std.shape[1:]))
        tm.alphas_ = [None] * 3
        tm.fit_with_new_weights(
            w_tg=np.array([req.w_tg_0, req.w_tg_1], dtype=np.float64),
            w_bg=np.array([req.w_bg_0, req.w_bg_1], dtype=np.float64),
            w_bw=np.array([1.0, 1.0], dtype=np.float64),
            gamma_a=1e-3 * gb_val,
            gamma_b=gb_val,
        )
    else:
        cache_hit = False
        X_sub = X_base[np.ix_(lidx, pos_idx, time_idx, list(range(X_base.shape[3])))]
        X_std_f64 = tl.fold(StandardScaler().fit_transform(tl.unfold(X_sub, 0)), 0, X_sub.shape).astype(np.float64)
        X_std = X_std_f64.astype(np.float32)
        gb_val = gb_frac * (X_std_f64.size / max(X_std_f64.shape[1:]))
        tm = TULCA(
            n_components=np.array(n_comps),
            w_tg=np.array([req.w_tg_0, req.w_tg_1], dtype=np.float64),
            w_bg=np.array([req.w_bg_0, req.w_bg_1], dtype=np.float64),
            w_bw=np.array([1.0, 1.0], dtype=np.float64),
            gamma_a=1e-3 * gb_val,
            gamma_b=gb_val,
        )
        tm.fit(X_std_f64, y_sub)
        cache[ckey] = (tm, X_std)
        if len(cache) > MAX_LIVE_CACHE:
            cache.popitem(last=False)

    Z = X_std
    for mi, M in enumerate(tm.Ms_):
        Z = tl.tenalg.mode_dot(Z, M.astype(np.float32).T, mi + 1)

    pts_2d = project_z_2d(Z, y_sub, req.proj_method)
    fisher_2d = compute_fisher_2d(pts_2d, y_sub)

    F_core = tl.unfold(Z, 0).astype(np.float64)
    mu0, mu1 = F_core[y_sub == 0].mean(axis=0), F_core[y_sub == 1].mean(axis=0)
    cov_p = np.cov(F_core, rowvar=False) + 1e-2 * np.eye(F_core.shape[1])
    scores = F_core @ np.linalg.solve(cov_p, mu1 - mu0)
    roc_auc = float(roc_auc_score(y_sub, scores))
    pr_auc = float(average_precision_score(y_sub, scores))

    M_pos, M_time, M_feat = tm.Ms_[0].copy(), tm.Ms_[1].copy(), tm.Ms_[2].copy()
    sem_st = np.tensordot(X_std, M_feat[:, 0].astype(np.float32), axes=([3], [0]))
    if sem_st[y_sub == 1].mean() < sem_st[y_sub == 0].mean():
        sem_st = -sem_st
    st_diff = sem_st[y_sub == 1].mean(axis=0) - sem_st[y_sub == 0].mean(axis=0)

    g_ridx = ridx[lidx]
    tac_sub = p["X_tactical"][np.ix_(g_ridx, pos_idx, time_idx, list(range(8)))]
    non_ball = [li for li, ov in enumerate(pos_idx) if ov != 0]
    use_v = non_ball if non_ball else list(range(len(pos_idx)))
    w_vt = np.abs(M_pos[use_v, 0:1]).astype(np.float32) * np.abs(M_time[None, :, 0]).astype(np.float32)
    w_vt = w_vt / (float(w_vt.sum()) + 1e-12)
    tac_play = np.tensordot(tac_sub[:, use_v, :, :], w_vt, axes=([1, 2], [0, 1]))

    ax1 = pts_2d[:, 0].astype(np.float64) - float(pts_2d[:, 0].mean())
    ax1_n = float(np.sqrt(np.sum(ax1 ** 2)) + 1e-12)
    tac_corrs = []
    for ch, nm in enumerate(p["tactical_names"]):
        tc = tac_play[:, ch].astype(np.float64) - float(tac_play[:, ch].mean())
        r = float(np.sum(ax1 * tc) / (ax1_n * float(np.sqrt(np.sum(tc ** 2)) + 1e-12)))
        tac_corrs.append({"name": nm, "r": round(r, 4)})

    ep = np.sum(M_pos ** 2, axis=1)
    et = np.sum(M_time ** 2, axis=1)

    return {
        "arch": use_arch,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cache_hit": cache_hit,
        "class_names": [c0_name, c1_name],
        "num_class0": int((y_sub == 0).sum()),
        "num_class1": int((y_sub == 1).sum()),
        "subtensor_shape": [int(len(lidx)), len(pos_idx), len(time_idx), int(X_base.shape[3])],
        "metrics": {"fisher_2d": round(fisher_2d, 4), "roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4)},
        "scatter": {
            "x": np.round(pts_2d[:, 0], 4).tolist(),
            "y": np.round(pts_2d[:, 1], 4).tolist(),
            "target": y_sub.tolist(),
            "row_idx": g_ridx.tolist(),
            "off_team": p["off_team"][g_ridx].tolist(),
            "def_team": p["def_team"][g_ridx].tolist(),
            "yards": np.round(p["yards"][g_ridx], 1).tolist(),
            "epa": np.round(p["epa"][g_ridx], 2).tolist(),
            "pass_result": p["pass_result"][g_ridx].tolist(),
        },
        "factors": {
            "pos_labels": [p["node_names"][i] for i in pos_idx],
            "e_pos": np.round(ep / max(ep.sum(), 1e-12), 4).tolist(),
            "time_labels": [f"T{i+1}" for i in time_idx],
            "e_time": np.round(et / max(et.sum(), 1e-12), 4).tolist(),
            "tactical_correlations": tac_corrs,
            "st_diff_heatmap": np.round(st_diff, 4).tolist(),
        },
    }


@app.get("/api/route_cohort/{cohort_id}")
def get_route_cohort(cohort_id: str, arch: str = "orig") -> dict:
    use_arch = arch if arch in ("orig", "sem") else "orig"
    bmap = STATE.get("route_study", {}).get("bundles", {}).get(use_arch, {})
    if cohort_id not in bmap:
        raise HTTPException(status_code=404, detail=f"Unknown route cohort: {cohort_id}")
    ent = bmap[cohort_id]
    a = ent["arrays"]
    p = STATE["plays"]
    ridx = a["row_idx"].astype(int)
    rc_df = STATE.get("route_study", {}).get("df")
    rep = STATE.get("route_study", {}).get("report", {})
    co_meta = next((c for c in rep.get("cohorts", []) if c["id"] == cohort_id), {"id": cohort_id, "short": cohort_id, "title_ja": cohort_id})
    co_rep = rep.get("per_cohort", {}).get(cohort_id, {})
    prc = co_meta.get("parent_rc", cohort_id)
    twins = rep.get("twin_route_analysis", {}).get("top_pairs_by_family", {}).get(prc, [])
    rd_rep = STATE.get("route_disguise", {}).get("report", {})
    rd_df = STATE.get("route_disguise", {}).get("df")
    cl_prof = rd_rep.get("within_route_clusters", {}).get(use_arch, {}).get(cohort_id, {})
    dlabels = rd_rep.get("disguise_labels", {})
    dkeys = dlabels.get("keys", ["Static_1H", "Static_2H", "Disguise_2H_to_1H", "Disguise_1H_to_2H"])

    disg_prof = {}
    extra_plays: Dict = {}
    if rd_df is not None:
        sub_rd = rd_df.iloc[ridx]
        disg_4 = sub_rd["disguise_id"].to_numpy(dtype=int)
        extra_plays = {
            "disguise_4way": disg_4.tolist(),
            "is_disguised": sub_rd["is_disguised"].to_numpy(dtype=int).tolist(),
            "target_route": sub_rd["target_route"].astype(str).tolist(),
            "vlev_throw_yd": np.round(sub_rd["vlev_throw_yd"].to_numpy(dtype=float), 1).tolist(),
            "air_yards": np.round(sub_rd["air_yards"].to_numpy(dtype=float), 1).tolist(),
            "time_to_throw_s": np.round(sub_rd["time_to_throw_s"].to_numpy(dtype=float), 2).tolist(),
            "safety_rot_disp_yd": np.round(sub_rd["safety_rot_disp_yd"].to_numpy(dtype=float), 1).tolist(),
        }
        for k_i, dk in enumerate(dkeys):
            m = disg_4 == k_i
            sc = sub_rd.iloc[np.flatnonzero(m)]
            disg_prof[dk] = {
                "n": int(len(sc)),
                "bd_rate": round(float(sc["is_breakdown"].mean()) if len(sc) else 0.0, 4),
                "trap_comp_rate": round(float((sc["outcome_4way"] == 1).mean()) if len(sc) else 0.0, 4),
                "mean_epa": round(float(sc["epa"].mean()) if len(sc) else 0.0, 3),
            }
    c4_arr = a["cluster_c4_euc"].astype(int).tolist() if "cluster_c4_euc" in a else ([0] * len(ridx))

    coords = {}
    for mk in ("raw", "global", "warmstart"):
        if f"{mk}_disc_umap_euc" in a:
            coords[mk] = {
                "umap_euc_x": np.round(a[f"{mk}_disc_umap_euc"][:, 0], 4).tolist(),
                "umap_euc_y": np.round(a[f"{mk}_disc_umap_euc"][:, 1], 4).tolist(),
                "umap_x": np.round(a[f"{mk}_disc_umap"][:, 0], 4).tolist(),
                "umap_y": np.round(a[f"{mk}_disc_umap"][:, 1], 4).tolist(),
                "pre_umap_x": np.round(a[f"{mk}_pre_umap"][:, 0], 4).tolist(),
                "pre_umap_y": np.round(a[f"{mk}_pre_umap"][:, 1], 4).tolist(),
            }
    return {
        "arch": use_arch,
        "cohort": co_meta,
        "summary": ent["summary"],
        "metrics": co_rep.get("targets", {}),
        "oof_umap_bd": co_rep.get("oof_umap_bd", {}),
        "cluster_profile": cl_prof,
        "disguise_profile": disg_prof,
        "st_role_time": STATE.get("st_attr", {}).get("report", {}).get("per_concept", {}).get(use_arch, {}).get(prc, {}),
        "coords": coords,
        "twin_pairs": twins,
        "plays": {
            "row_idx": ridx.tolist(),
            "y_bd": a["y_bd"].astype(int).tolist(),
            "cluster_c4": c4_arr,
            **extra_plays,
            "off_team": p["off_team"][ridx].tolist(),
            "def_team": p["def_team"][ridx].tolist(),
            "yards": np.round(p["yards"][ridx], 1).tolist(),
            "epa": np.round(p["epa"][ridx], 2).tolist(),
            "pass_result": p["pass_result"][ridx].tolist(),
            "route_combo": rc_df["route_combo_sorted"].iloc[ridx].tolist() if rc_df is not None else [],
        },
    }


@app.get("/api/play/{row_idx}")
def get_play_trajectory(row_idx: int, traj_mode: str = "arrived") -> dict:
    p = STATE["plays"]
    if row_idx < 0 or row_idx >= len(p["game_ids"]):
        raise HTTPException(status_code=404, detail="Play index out of range")

    use_pre = (traj_mode == "prethrow") and (p["traj_prethrow"] is not None)
    traj = p["traj_prethrow"][row_idx] if use_pre else p["traj_arrived"][row_idx]
    dur_sec = round(float((p["pre_lengths"][row_idx] if use_pre else p["orig_lengths"][row_idx]) * 0.1), 1)
    oy0 = float(p["origin_y0"][row_idx])

    rc_df = STATE.get("route_study", {}).get("df")
    off_routes = ["", "QB", "", "", "", "", ""]
    rc_fam, rc_combo = "", ""
    if rc_df is not None:
        rr = rc_df.iloc[row_idx]
        rc_fam = str(rr["route_family_id"])
        rc_combo = str(rr["route_combo_sorted"])
        off_routes = ["", "QB", str(rr["off1_route"]), str(rr["off2_route"]), str(rr["off3_route"]), str(rr["off4_route"]), str(rr["off5_route"])]

    rd_df = STATE.get("route_disguise", {}).get("df")
    rd_rep = STATE.get("route_disguise", {}).get("report", {})
    disg_mode, disg_label_ja, targ_rt, saf_rot_yd = "", "", "", 0.0
    if rd_df is not None:
        dr = rd_df.iloc[row_idx]
        disg_mode = str(dr["disguise_key"])
        disg_label_ja = str(rd_rep.get("disguise_labels", {}).get("ja", {}).get(disg_mode, disg_mode))
        targ_rt = str(dr["target_route"])
        saf_rot_yd = round(float(dr["safety_rot_disp_yd"]), 1)

    sa_arrs = STATE.get("st_attr", {}).get("arrays")
    sa_rep = STATE.get("st_attr", {}).get("report", {})
    st_attr_payload = None
    if sa_arrs is not None and row_idx < sa_arrs["S_orig"].shape[0]:
        s_o = sa_arrs["S_orig"][row_idx].astype(np.float32)
        s_s = sa_arrs["S_sem"][row_idx].astype(np.float32)
        tau_thr = int(sa_arrs["tau_thr"][row_idx])
        r_ids = sa_arrs["role_id"][row_idx].astype(int).tolist()
        t_thr_idx = int(rd_df.iloc[row_idx]["t_throw_idx"]) if rd_df is not None else min(63, tau_thr * 4 + 2)
        role_shorts = sa_rep.get("role_labels", {}).get("short", [f"R{i}" for i in range(10)])

        def _decisive(mat: np.ndarray) -> dict:
            pre = mat[:, : tau_thr + 1]
            p_pp, t_pp = np.unravel_index(np.argmax(pre), pre.shape)
            p_po, t_po = np.unravel_index(np.argmax(mat), mat.shape)
            p_np, t_np = np.unravel_index(np.argmin(pre), pre.shape)
            p_no, t_no = np.unravel_index(np.argmin(mat), mat.shape)
            def _e(p_i, t_i):
                return {"v": int(p_i) + 1, "p": int(p_i), "tau": int(t_i), "val": round(float(mat[p_i, t_i]), 3), "role": role_shorts[r_ids[int(p_i)]]}
            return {
                "pre_pos": _e(p_pp, t_pp),
                "all_pos": _e(p_po, t_po),
                "pre_neg": _e(p_np, t_np),
                "all_neg": _e(p_no, t_no),
            }

        st_attr_payload = {
            "s_orig": np.round(s_o, 3).tolist(),
            "s_sem": np.round(s_s, 3).tolist(),
            "tau_thr": tau_thr,
            "t_throw_idx": t_thr_idx,
            "role_ids": r_ids,
            "role_shorts": role_shorts,
            "oof_logit_orig": round(float(sa_arrs["oof_logit_orig"][row_idx]), 3),
            "oof_logit_sem": round(float(sa_arrs["oof_logit_sem"][row_idx]), 3),
            "decisive_orig": _decisive(s_o),
            "decisive_sem": _decisive(s_s),
        }

    return {
        "traj_mode": "prethrow" if use_pre else "arrived",
        "duration_sec": dur_sec,
        "gameId": int(p["game_ids"][row_idx]),
        "playId": int(p["play_ids"][row_idx]),
        "offTeam": str(p["off_team"][row_idx]),
        "defTeam": str(p["def_team"][row_idx]),
        "week": int(p["week"][row_idx]),
        "down": int(p["down"][row_idx]),
        "yardsToGo": float(p["yards_to_go"][row_idx]),
        "passResult": str(p["pass_result"][row_idx]),
        "yards": float(p["yards"][row_idx]),
        "epa": round(float(p["epa"][row_idx]), 2),
        "isBreakdown": int(p["is_bd"][row_idx]),
        "offForm": str(p["off_form"][row_idx]),
        "defShell": str(p["def_shell"][row_idx]),
        "shell2": str(p["shell_2"][row_idx]),
        "routeFamily": rc_fam,
        "routeCombo": rc_combo,
        "offRoutes": off_routes,
        "disguiseMode": disg_mode,
        "disguiseLabelJa": disg_label_ja,
        "targetRoute": targ_rt,
        "safetyRotYd": saf_rot_yd,
        "stAttr": st_attr_payload,
        "offSpreadYd": round(float(p["off_spread0_yd"][row_idx]), 1),
        "cbDepthYd": round(float(p["cb_depth0_yd"][row_idx]), 1),
        "description": str(p["desc"][row_idx]),
        "sideline_bottom_y": round(-oy0, 2),
        "sideline_top_y": round(53.3 - oy0, 2),
        "node_names": p["node_names"],
        "x": np.round(traj[0], 2).tolist(),
        "y": np.round(traj[1], 2).tolist(),
        "s": np.round(traj[2], 2).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dual-Architecture Per-Tactic SA-TDGFormer Studio.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8520)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
