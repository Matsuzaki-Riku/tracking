"""
Interactive Real-Time 4th-Order Subtensor TULCA Visual Analytics Server (`tulca_va_app.py`).

Features:
  - Supports switching datasets (`openfield_pass` N=4163, `shotgun_traditional` N=5205, `all_plays` N=9985)
  - Supports switching 4th-order tensor representations:
      * `semantic` : Distance-Edge Semantic SA-TDGFormer (N, 14, 16, 32)
      * `tactical` : Physical Tactical Relational Indicators (N, 14, 16, 8)
      * `raw`      : Raw Geometric Coordinates [x, y, s] (N, 14, 16, 3)
  - Arbitrary 4-mode subtensor slicing:
      * Mode 0 (Plays)    : Filter by Down, Offense Personnel, Defense Personnel
      * Mode 1 (Position) : Any subset of the 14 canonical player/ball nodes
      * Mode 2 (Time)     : Any post-snap phase sub-interval / subset of T1..T16
      * Mode 3 (Features) : Any subset of feature channels
  - Real-time TULCA parameter tuning (`w_tg`, `w_bg`, `w_bw`, `gamma_b`, `n_components`, 2D projection method)
    accelerated by in-memory covariance caching (`fit_with_new_weights` in ~10-20ms!).
  - Click-to-inspect play endpoint returning full 64-frame (x, y, s) trajectories & play metadata.

Run:
  /home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/tulca_va_app.py --port 8505
"""

from __future__ import annotations

import argparse
import copy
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tulca import TULCA


BASE_DIR = Path("/home/riku/SA_TDGFormer")
PLAYS_CSV = Path("/home/riku/data/nfl/plays.csv")

DATASET_CONFIGS = {
    "developing_pass": {
        "label_tpl": "Developing Pass (N={n:,} | No Quick-Short TTT<=2.2s & Air<=5yd, Snap→Arrived)",
        "plays_npz": BASE_DIR / "data/nfl_plays_T64_developing_pass.npz",
        "graph_npz": BASE_DIR / "data/nfl_tactical_graph_developing_pass.npz",
        "sem_npz": BASE_DIR / "outputs/developing_pass/semantic_4d_tensor.npz",
    },
    "openfield_pass": {
        "label_tpl": "Open-Field Thrown Pass (N={n:,} | Shotgun+Trad, No Sack/Pen/RZ, Snap→Arrived)",
        "plays_npz": BASE_DIR / "data/nfl_plays_T64_openfield_pass.npz",
        "graph_npz": BASE_DIR / "data/nfl_tactical_graph_openfield_pass.npz",
        "sem_npz": BASE_DIR / "outputs/openfield_pass/semantic_4d_tensor.npz",
    },
    "shotgun_traditional": {
        "label_tpl": "Shotgun + Traditional (N={n:,} | Snap→Arrived)",
        "plays_npz": BASE_DIR / "data/nfl_plays_T64_shotgun_trad.npz",
        "graph_npz": BASE_DIR / "data/nfl_tactical_graph_shotgun_trad.npz",
        "sem_npz": BASE_DIR / "outputs/shotgun_traditional/semantic_4d_tensor.npz",
    },
    "all_plays": {
        "label_tpl": "All Formations (N={n:,} | Snap→End of Play)",
        "plays_npz": BASE_DIR / "data/nfl_plays_T64.npz",
        "graph_npz": BASE_DIR / "data/nfl_tactical_graph.npz",
        "sem_npz": BASE_DIR / "outputs/semantic_4d_tensor.npz",
    },
}

RAW_FEAT_NAMES = ["x_rel", "y_rel", "speed_s"]


class DatasetBundle:
    def __init__(self, ds_id: str, cfg: dict, plays_df: pd.DataFrame):
        self.ds_id = ds_id

        p_npz = np.load(cfg["plays_npz"])
        g_npz = np.load(cfg["graph_npz"])
        s_npz = np.load(cfg["sem_npz"])

        self.game_ids = g_npz["game_ids"].astype(np.int64)
        self.play_ids = g_npz["play_ids"].astype(np.int64)
        self.label = cfg["label_tpl"].format(n=len(self.game_ids))
        self.node_names = [str(s) for s in g_npz["node_names"]]
        self.tactical_names = [str(s) for s in g_npz["feature_names"]]

        # Reference snap origin in standardized [0..120] x [0..53.3] field coordinates (for exact sideline rendering)
        if "origin_x0" in p_npz and "origin_y0" in p_npz:
            self.origin_x0 = p_npz["origin_x0"].astype(np.float32)
            self.origin_y0 = p_npz["origin_y0"].astype(np.float32)
        else:
            self.origin_x0 = np.full(len(self.game_ids), 60.0, dtype=np.float32)
            self.origin_y0 = np.full(len(self.game_ids), 26.65, dtype=np.float32)

        # Full 64-frame trajectories in physical yards relative to ball_snap for field viewer
        xy_rms = float(p_npz["xy_rms"])
        s_mean = float(p_npz["s_mean"])
        s_std = float(p_npz["s_std"])
        raw_t64 = p_npz["data"].astype(np.float32).copy()  # (N, 3, 64, 14)
        raw_t64[:, 0:2, :, :] *= xy_rms
        raw_t64[:, 2, :, :] = raw_t64[:, 2, :, :] * s_std + s_mean
        self.traj_t64 = raw_t64  # (N, 3, 64, 14) in yards & yd/s

        # Matched 4th-order tensors: (N, V=14, T=16, D)
        self.X_raw = np.transpose(g_npz["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)       # (N, 14, 16, 3)
        self.x_rel_phys_nvt = np.transpose(g_npz["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)  # (N, 14, 16, 8)
        self.X_semantic = s_npz["X_semantic"].astype(np.float32)                              # (N, 14, 16, 32)

        keys = pd.DataFrame({"gameId": self.game_ids, "playId": self.play_ids})
        self.meta = keys.merge(plays_df, on=["gameId", "playId"], how="left")

        epa = pd.to_numeric(self.meta["epa"], errors="coerce").fillna(0.0).to_numpy()
        yds = pd.to_numeric(self.meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
        rushers = pd.to_numeric(self.meta["numberOfPassRushers"], errors="coerce").fillna(4.0).to_numpy()

        self.epa = epa.astype(np.float32)
        self.yards = yds.astype(np.float32)
        self.pass_result = self.meta["passResult"].fillna("Unknown").astype(str).to_numpy()
        self.down = pd.to_numeric(self.meta["down"], errors="coerce").fillna(0).astype(int).to_numpy()
        self.pers_o = self.meta["personnelO"].fillna("Other").astype(str).to_numpy()
        self.pers_d = self.meta["personnelD"].fillna("Other").astype(str).to_numpy()
        self.formation = self.meta["offenseFormation"].fillna("Unknown").astype(str).to_numpy()
        self.dropback = self.meta["typeDropback"].fillna("Unknown").astype(str).to_numpy()
        self.desc = self.meta["playDescription"].fillna("").astype(str).to_numpy()

        # Precomputed binary target candidates
        self.targets = {
            "breakdown": ((epa >= 1.5) | (yds >= 20.0)).astype(np.int64),
            "yards20": (yds >= 20.0).astype(np.int64),
            "explosive": ((epa >= 1.5) & (yds >= 20.0)).astype(np.int64),
            "complete": (self.pass_result == "C").astype(np.int64),
            "blitz": (rushers >= 5.0).astype(np.int64),
        }

        # Subtype code for scatter coloring: 0=Normal, 1=HighEPA(<20yd), 2=20+yd(<1.5EPA), 3=Explosive(both)
        sub = np.zeros(len(epa), dtype=np.int32)
        sub[(epa >= 1.5) & (yds < 20.0)] = 1
        sub[(epa < 1.5) & (yds >= 20.0)] = 2
        sub[(epa >= 1.5) & (yds >= 20.0)] = 3
        self.subtype_code = sub


class RecomputeRequest(BaseModel):
    dataset: str = "developing_pass"
    tensor_type: str = "semantic"  # "semantic" | "tactical" | "raw"
    target_mode: str = "breakdown"  # "breakdown" | "explosive" | "complete" | "blitz"

    # Mode 0 (Play subset filters)
    down_filter: int = 0  # 0 = All, 1..4 = specific down
    pers_o_filter: str = "ALL"
    pers_d_filter: str = "ALL"

    # Mode 1..3 subtensor indices
    pos_indices: List[int] = Field(default_factory=lambda: list(range(14)))
    time_start: int = 1   # 1-indexed inclusive (1..16)
    time_end: int = 16    # 1-indexed inclusive (1..16)
    feat_indices: Optional[List[int]] = None  # None = all features of selected tensor

    # TULCA parameters
    w_tg_0: float = 0.0
    w_tg_1: float = 0.0
    w_bg_0: float = 1.0
    w_bg_1: float = 1.0
    w_bw: float = 1.0
    gamma_b_frac: float = 0.30
    n_comp_pos: int = 3
    n_comp_time: int = 3
    n_comp_feat: int = 3

    # 2D projection method: "cp" | "pca" | "core01"
    proj_method: str = "cp"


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
                Z.astype(np.float32, copy=False), rank=2, init="svd", random_state=42, n_iter_max=20, tol=1e-4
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


app = FastAPI(title="TULCA 4th-Order Subtensor Visual Analytics")
BUNDLES: Dict[str, DatasetBundle] = {}
TULCA_CACHE: OrderedDict[Tuple, Tuple[TULCA, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
MAX_CACHE_ITEMS = 24


def load_all_bundles() -> None:
    t0 = time.time()
    plays_cols = [
        "gameId",
        "playId",
        "playDescription",
        "down",
        "yardsToGo",
        "offenseFormation",
        "personnelO",
        "personnelD",
        "typeDropback",
        "numberOfPassRushers",
        "passResult",
        "playResult",
        "epa",
    ]
    plays_df = pd.read_csv(PLAYS_CSV, usecols=plays_cols)
    for ds_id, cfg in DATASET_CONFIGS.items():
        if cfg["plays_npz"].exists() and cfg["graph_npz"].exists() and cfg["sem_npz"].exists():
            BUNDLES[ds_id] = DatasetBundle(ds_id, cfg, plays_df)
            print(f"[startup] Loaded dataset '{ds_id}': N={len(BUNDLES[ds_id].game_ids):,}")
    print(f"[startup] Ready in {time.time() - t0:.2f}s!")


@app.on_event("startup")
def _on_startup() -> None:
    load_all_bundles()


@app.get("/api/metadata")
def get_metadata() -> dict:
    datasets_info = {}
    for ds_id, b in BUNDLES.items():
        top_po = list(pd.Series(b.pers_o).value_counts().head(5).index)
        top_pd = list(pd.Series(b.pers_d).value_counts().head(5).index)
        datasets_info[ds_id] = {
            "label": b.label,
            "num_plays": int(len(b.game_ids)),
            "node_names": b.node_names,
            "tactical_names": b.tactical_names,
            "raw_names": RAW_FEAT_NAMES,
            "top_personnel_o": top_po,
            "top_personnel_d": top_pd,
        }
    return {"datasets": datasets_info}


@app.post("/api/recompute")
def recompute_tulca(req: RecomputeRequest) -> dict:
    t0 = time.perf_counter()
    if req.dataset not in BUNDLES:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {req.dataset}")
    b = BUNDLES[req.dataset]

    # 1. Mode 0 (Play subset filter)
    play_mask = np.ones(len(b.game_ids), dtype=bool)
    if req.down_filter in (1, 2, 3, 4):
        play_mask &= b.down == req.down_filter
    if req.pers_o_filter != "ALL":
        play_mask &= b.pers_o == req.pers_o_filter
    if req.pers_d_filter != "ALL":
        play_mask &= b.pers_d == req.pers_d_filter

    play_idx = np.flatnonzero(play_mask)
    if len(play_idx) < 30:
        raise HTTPException(status_code=400, detail=f"Selected filter leaves too few plays ({len(play_idx)} < 30).")

    y_sub = b.targets.get(req.target_mode, b.targets["breakdown"])[play_idx]
    if int((y_sub == 0).sum()) < 5 or int((y_sub == 1).sum()) < 5:
        raise HTTPException(status_code=400, detail="Both classes need at least 5 plays in the selected subset.")

    # 2. Select base tensor & Mode 1..3 subtensor indices
    if req.tensor_type == "semantic":
        X_base = b.X_semantic
        all_feat_names = [f"Sem_{i}" for i in range(X_base.shape[3])]
    elif req.tensor_type == "tactical":
        X_base = b.x_rel_phys_nvt
        all_feat_names = b.tactical_names
    elif req.tensor_type == "raw":
        X_base = b.X_raw
        all_feat_names = RAW_FEAT_NAMES
    else:
        raise HTTPException(status_code=400, detail=f"Unknown tensor_type: {req.tensor_type}")

    pos_idx = sorted({i for i in req.pos_indices if 0 <= i < 14})
    if len(pos_idx) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 positions/nodes (Mode 1).")

    t_s = max(1, min(16, req.time_start))
    t_e = max(t_s + 1, min(16, req.time_end))
    time_idx = list(range(t_s - 1, t_e))
    if len(time_idx) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 time phases (Mode 2).")

    max_d = X_base.shape[3]
    if req.feat_indices is None or len(req.feat_indices) == 0:
        feat_idx = list(range(max_d))
    else:
        feat_idx = sorted({i for i in req.feat_indices if 0 <= i < max_d})
    if len(feat_idx) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 feature channels (Mode 3).")

    c_pos = max(1, min(len(pos_idx), req.n_comp_pos))
    c_time = max(1, min(len(time_idx), req.n_comp_time))
    c_feat = max(1, min(len(feat_idx), req.n_comp_feat))
    n_comps = (c_pos, c_time, c_feat)

    # 3. Check Covariance Cache for instant (~12ms) weight updates!
    cache_key = (
        req.dataset,
        req.tensor_type,
        req.target_mode,
        req.down_filter,
        req.pers_o_filter,
        req.pers_d_filter,
        tuple(pos_idx),
        tuple(time_idx),
        tuple(feat_idx),
        n_comps,
    )

    gb_frac = max(0.001, float(req.gamma_b_frac))

    if cache_key in TULCA_CACHE:
        cache_hit = True
        tulca_model, X_std, _, _ = TULCA_CACHE.pop(cache_key)
        TULCA_CACHE[cache_key] = (tulca_model, X_std, play_idx, y_sub)
        gb_val = gb_frac * (X_std.size / max(X_std.shape[1:]))
        # Reset alphas_ to None so TULCA genuinely re-optimizes alpha for the new weights!
        tulca_model.alphas_ = [None] * len(n_comps)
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
        unfolded = tl.unfold(X_sub, 0)
        X_std_f64 = tl.fold(StandardScaler().fit_transform(unfolded), 0, X_sub.shape).astype(np.float64)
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
        TULCA_CACHE[cache_key] = (tulca_model, X_std, play_idx, y_sub)
        if len(TULCA_CACHE) > MAX_CACHE_ITEMS:
            TULCA_CACHE.popitem(last=False)

    # 4. Fast float32 Tucker transform & metrics
    Z = X_std
    for mode_i, M in enumerate(tulca_model.Ms_):
        Z = tl.tenalg.mode_dot(Z, M.astype(np.float32).T, mode_i + 1)

    pts_2d = project_z_to_2d(Z, y_sub, req.proj_method)
    fisher_2d = compute_fisher_2d(pts_2d, y_sub)

    F_core = tl.unfold(Z, 0).astype(np.float64)
    # Closed-form regularized Fisher/LDA linear discriminant score (~0.3ms vs 150ms L-BFGS)
    mu0 = F_core[y_sub == 0].mean(axis=0)
    mu1 = F_core[y_sub == 1].mean(axis=0)
    cov_pool = np.cov(F_core, rowvar=False) + 1e-2 * np.eye(F_core.shape[1])
    if cov_pool.ndim == 0:
        scores = F_core[:, 0] * np.sign(mu1[0] - mu0[0])
    else:
        w_lda = np.linalg.solve(cov_pool, mu1 - mu0)
        scores = F_core @ w_lda
    roc_auc = float(roc_auc_score(y_sub, scores))
    pr_auc = float(average_precision_score(y_sub, scores))

    M_pos = tulca_model.Ms_[0].copy()   # (V_sub, c_pos)
    M_time = tulca_model.Ms_[1].copy()  # (T_sub, c_time)
    M_feat = tulca_model.Ms_[2].copy()  # (D_sub, c_feat)
    alphas = [round(float(a), 5) for a in tulca_model.alphas_]

    # Spatio-temporal projection onto M_feat[:, 0]: (N_sub, V_sub, T_sub)
    sem_st = np.tensordot(X_std, M_feat[:, 0].astype(np.float32), axes=([3], [0]))
    if sem_st[y_sub == 1].mean() < sem_st[y_sub == 0].mean():
        sem_st = -sem_st
        M_feat[:, 0] = -M_feat[:, 0]

    st_diff = (sem_st[y_sub == 1].mean(axis=0) - sem_st[y_sub == 0].mean(axis=0))  # (V_sub, T_sub)

    # Multilinearly consistent correlation of TULCA Axis 1 (pts_2d[:, 0]) with the 8 physical tactical indicators
    # weighted by the active (|M_pos[:, 0]| x |M_time[:, 0]|) spatio-temporal salience map on the selected subtensor!
    tac_sub = b.x_rel_phys_nvt[np.ix_(play_idx, pos_idx, time_idx, list(range(8)))]  # (N_sub, V_sub, T_sub, 8)
    non_ball_local = [idx_loc for idx_loc, orig_v in enumerate(pos_idx) if orig_v != 0]
    use_v = non_ball_local if len(non_ball_local) >= 1 else list(range(len(pos_idx)))

    w_pos = np.abs(M_pos[use_v, 0]).astype(np.float32)
    w_time = np.abs(M_time[:, 0]).astype(np.float32)
    w_vt = w_pos[:, None] * w_time[None, :]
    w_sum = float(w_vt.sum())
    if w_sum > 1e-12:
        w_vt /= w_sum
    else:
        w_vt = np.full((len(use_v), len(time_idx)), 1.0 / max(1, len(use_v) * len(time_idx)), dtype=np.float32)

    tac_play = np.tensordot(tac_sub[:, use_v, :, :], w_vt, axes=([1, 2], [0, 1]))  # (N_sub, 8)
    ax1 = pts_2d[:, 0].astype(np.float64)
    ax1_c = ax1 - ax1.mean()
    ax1_norm = float(np.sqrt(np.sum(ax1_c ** 2)) + 1e-12)

    tac_corrs = []
    for ch in range(8):
        tc = tac_play[:, ch].astype(np.float64) - float(tac_play[:, ch].mean())
        r = float(np.sum(ax1_c * tc) / (ax1_norm * float(np.sqrt(np.sum(tc ** 2)) + 1e-12)))
        tac_corrs.append({"name": b.tactical_names[ch], "r": round(r, 4)})

    c0 = pts_2d[y_sub == 0].mean(axis=0).tolist()
    c1 = pts_2d[y_sub == 1].mean(axis=0).tolist()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "elapsed_ms": elapsed_ms,
        "cache_hit": cache_hit,
        "subtensor_shape": [int(len(play_idx)), len(pos_idx), len(time_idx), len(feat_idx)],
        "core_shape": [int(len(play_idx)), c_pos, c_time, c_feat],
        "num_class0": int((y_sub == 0).sum()),
        "num_class1": int((y_sub == 1).sum()),
        "metrics": {
            "fisher_2d": round(fisher_2d, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "alphas": alphas,
        },
        "scatter": {
            "x": np.round(pts_2d[:, 0], 4).tolist(),
            "y": np.round(pts_2d[:, 1], 4).tolist(),
            "target": y_sub.tolist(),
            "subtype": b.subtype_code[play_idx].tolist(),
            "pass_result": b.pass_result[play_idx].tolist(),
            "epa": np.round(b.epa[play_idx], 2).tolist(),
            "yards": np.round(b.yards[play_idx], 1).tolist(),
            "play_row_idx": play_idx.tolist(),
            "centroid_0": [round(c0[0], 4), round(c0[1], 4)],
            "centroid_1": [round(c1[0], 4), round(c1[1], 4)],
        },
        "factors": {
            "pos_labels": [b.node_names[i] for i in pos_idx],
            "M_pos": np.round(M_pos, 4).tolist(),
            "time_labels": [f"T{i+1}" for i in time_idx],
            "M_time": np.round(M_time, 4).tolist(),
            "feat_labels": [all_feat_names[i] for i in feat_idx],
            "M_feat": np.round(M_feat, 4).tolist(),
            "tactical_correlations": tac_corrs,
            "st_diff_heatmap": np.round(st_diff, 4).tolist(),
        },
    }


@app.get("/api/play/{dataset}/{row_idx}")
def get_play_detail(dataset: str, row_idx: int) -> dict:
    if dataset not in BUNDLES:
        raise HTTPException(status_code=400, detail="Unknown dataset")
    b = BUNDLES[dataset]
    if row_idx < 0 or row_idx >= len(b.game_ids):
        raise HTTPException(status_code=404, detail="Play index out of range")

    traj = b.traj_t64[row_idx]  # (3, 64, 14) -> x, y in yards relative to snap, s in yd/s
    tac = b.x_rel_phys_nvt[row_idx]  # (14, 16, 8)
    ox0 = float(b.origin_x0[row_idx])
    oy0 = float(b.origin_y0[row_idx])

    return {
        "gameId": int(b.game_ids[row_idx]),
        "playId": int(b.play_ids[row_idx]),
        "description": str(b.desc[row_idx]),
        "formation": str(b.formation[row_idx]),
        "dropback": str(b.dropback[row_idx]),
        "personnelO": str(b.pers_o[row_idx]),
        "personnelD": str(b.pers_d[row_idx]),
        "down": int(b.down[row_idx]),
        "passResult": str(b.pass_result[row_idx]),
        "yards": float(b.yards[row_idx]),
        "epa": round(float(b.epa[row_idx]), 3),
        "origin_x0": round(ox0, 2),
        "origin_y0": round(oy0, 2),
        "sideline_bottom_y": round(-oy0, 2),
        "sideline_top_y": round(53.3 - oy0, 2),
        "node_names": b.node_names,
        "x": np.round(traj[0], 2).tolist(),      # (64, 14)
        "y": np.round(traj[1], 2).tolist(),      # (64, 14)
        "s": np.round(traj[2], 2).tolist(),      # (64, 14)
        "pressure_vt": np.round(tac[:, :, 0], 3).tolist(),   # (14, 16)
        "occlusion_vt": np.round(tac[:, :, 3], 3).tolist(),  # (14, 16)
    }


STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def serve_index():
    idx_file = STATIC_DIR / "index.html"
    if not idx_file.exists():
        return HTMLResponse("<h1>Frontend not built yet</h1>")
    return FileResponse(idx_file)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TULCA Interactive Visual Analytics App.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8505)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
