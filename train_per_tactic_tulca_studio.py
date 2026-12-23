"""
Per-Tactic Original SA-TDGFormer SSL Training + Direct D=512 4D TULCA Pipeline
(`train_per_tactic_tulca_studio.py`).

Trains authentic Original SA-TDGFormer (raw (x,y,s) input, Gnet AGCN+TDCN 256d,
Tnet ST-Transformer 256d, weak/strong augmentations, 80% masking, InfoNCE + EMA + MMP)
separately for 11 No-Blitz tactics (3 Offense + 4 Defense + 4 Exact Matchups) under BOTH:
  - Tactic-Scratch SSL (independent encoder trained strictly on that tactic)
  - Warm-Start Tactic SSL (domain-adapted from Global No-Blitz SSL checkpoint)
(Reuses the 4 already-trained tactics from `outputs/same_tactic_orig_satdgformer/`.)

Applies Direct D=512 4D TULCA (core 4x4x4, ZERO PCA32 bottleneck) for both:
  - Discriminative TULCA (`w_tg=[0,0], w_bg=[1,1], w_bw=[1,1]`)
  - Contrastive TULCA    (`w_tg=[0,1], w_bg=[1,0], w_bw=[1,1]`)
Precomputes 2D projections (PCA, CP Rank-2, UMAP, t-SNE), mode energies (M_pos, M_time),
weighted physical correlations, 5-Fold Out-of-Sample CV (Direct D=512 & Flat 512d LR),
and a compact 32d hybrid-basis Live-TULCA tensor (`4 disc + 4 cont + 24 orthogonal PCA`)
for instant (<100ms) interactive exploration in `tactic_tulca_app.py` (port 8520).

Outputs in `outputs/per_tactic_studio/`:
  - `checkpoints/{tactic_id}_{scratch|warmstart}.pt`
  - `models/{tactic_id}/summary.json`
  - `models/{tactic_id}/tulca_bundle.npz`
  - `master_tactic_studio_report.json`
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorly as tl
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap

from noblitz_comprehensive_experiments import prepare_graph_tensors
from same_tactic_deep_retrain_study import fit_tulca
from same_tactic_orig_satdgformer_study import (
    extract_orig_4d_and_flat,
    get_device,
    make_orig_model,
    train_orig_ssl,
)
from tulca_analysis import compute_fisher_ratio_2d


BASE_DIR = Path("/home/riku/SA_TDGFormer")
LABELED_NPZ = BASE_DIR / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
RAW_NB_NPZ = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
PREV_ORIG_DIR = BASE_DIR / "outputs/same_tactic_orig_satdgformer"
PREV_GLOBAL_CKPT = PREV_ORIG_DIR / "checkpoints/orig_global_noblitz_ssl.pt"
PREV_GLOBAL_CACHE = PREV_ORIG_DIR / "cache/orig_global_noblitz.npz"

OUT_DIR = BASE_DIR / "outputs/per_tactic_studio"
CKPT_DIR = OUT_DIR / "checkpoints"
MODELS_DIR = OUT_DIR / "models"


def define_tactics(z: np.lib.npyio.NpzFile) -> List[Dict]:
    off_form = z["off_form"].astype(str)
    def_shell = z["def_shell"].astype(str)
    shell_2 = z["shell_2"].astype(str)

    defs = [
        # 3 Offense Tactics
        ("off_3x1_Trips", "offense", "3x1 Trips", "3x1_Trips (片側3枚)", off_form == "3x1_Trips", "3x1_Trips"),
        ("off_2x2_Balanced", "offense", "2x2 Balanced", "2x2_Balanced (左右均等)", off_form == "2x2_Balanced", None),
        ("off_Condensed_Bunch", "offense", "Condensed Bunch", "Condensed_Bunch (密集隊形)", off_form == "Condensed_Bunch", None),
        # 4 Defense Tactics
        ("def_1High_Press", "defense", "1H-Press (Cov1/P3)", "1High_Press (1セーフティ・プレス)", def_shell == "1High_Press (Cov1/P3)", "1High_Press"),
        ("def_1High_Off", "defense", "1H-Off (Cov3)", "1High_Off (1セーフティ・オフ)", def_shell == "1High_Off (Cov3)", None),
        ("def_2High_Press", "defense", "2H-Press (Cov2)", "2High_Press (2セーフティ・プレス)", def_shell == "2High_Press (Cov2)", None),
        ("def_2High_Off", "defense", "2H-Off (Cov4/T2)", "2High_Off (2セーフティ・オフ)", def_shell == "2High_Off (Cov4/T2)", "2High_Off"),
        # 4 Exact Matchups
        ("match_3x1_x_1High", "matchup", "3x1 × 1-High", "3x1_Trips × 1-High", (off_form == "3x1_Trips") & (shell_2 == "1-High"), None),
        ("match_3x1_x_2High", "matchup", "3x1 × 2-High", "3x1_Trips × 2-High", (off_form == "3x1_Trips") & (shell_2 == "2-High"), "3x1_Trips_x_2High"),
        ("match_2x2_x_1High", "matchup", "2x2 × 1-High", "2x2_Balanced × 1-High", (off_form == "2x2_Balanced") & (shell_2 == "1-High"), None),
        ("match_2x2_x_2High", "matchup", "2x2 × 2-High", "2x2_Balanced × 2-High", (off_form == "2x2_Balanced") & (shell_2 == "2-High"), None),
    ]

    out = []
    for tid, group, short_lbl, title, mask, reuse_key in defs:
        out.append(
            {
                "id": tid,
                "group": group,
                "short_label": short_lbl,
                "title": title,
                "idxs": np.flatnonzero(mask),
                "reuse_key": reuse_key,
            }
        )
    return out


def standardize_mode0_stats(X_tr: np.ndarray, X_te: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_tr_s = (X_tr - mu) / sd
    X_te_s = None if X_te is None else (X_te - mu) / sd
    return X_tr_s, X_te_s, mu, sd


def fit_tulca_weighted(
    X_std: np.ndarray,
    y: np.ndarray,
    w_tg: Tuple[float, float],
    w_bg: Tuple[float, float],
    w_bw: Tuple[float, float] = (1.0, 1.0),
    core_max: int = 4,
):
    from tulca import TULCA

    X_use = np.asarray(X_std, dtype=np.float64)
    eff_cs = np.array([min(core_max, s) for s in X_use.shape[1:]], dtype=int)
    gb = 0.30 * (X_use.size / max(X_use.shape[1:]))
    ga = 1e-3 * gb
    tm = TULCA(
        n_components=eff_cs,
        w_tg=np.array(w_tg, dtype=np.float64),
        w_bg=np.array(w_bg, dtype=np.float64),
        w_bw=np.array(w_bw, dtype=np.float64),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    try:
        tm.fit(X_use, y)
    except np.linalg.LinAlgError:
        rng = np.random.default_rng(0)
        tm.fit(X_use + rng.normal(0.0, 1e-5, size=X_use.shape), y)
    return tm


def orient_and_norm_2d(pts: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).copy()
    if p.shape[1] < 2:
        p = np.column_stack([p[:, 0], np.zeros(len(p))])
    p = (p - p.mean(axis=0)) / (p.std(axis=0) + 1e-8)
    if (y == 1).any() and (y == 0).any():
        if p[y == 1, 0].mean() < p[y == 0, 0].mean():
            p[:, 0] *= -1.0
        if p[y == 1, 1].mean() < p[y == 0, 1].mean():
            p[:, 1] *= -1.0
    return p.astype(np.float32)


def eval_2d_metrics(pts: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    fisher = float(compute_fisher_ratio_2d(pts, y))
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(pts, y)
    roc2d = float(roc_auc_score(y, clf.predict_proba(pts)[:, 1]))

    k = min(15, max(5, len(y) // 15))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pts)
    _, neigh = nn.kneighbors(pts)
    # Exclude self (index 0)
    purity = float(y[neigh[:, 1:]].mean())
    base = float(y.mean()) + 1e-9
    return {
        "fisher_2d": round(fisher, 4),
        "roc_2d": round(roc2d, 4),
        "knn15_purity": round(purity, 4),
        "knn15_lift": round(purity / base, 3),
    }


def compute_4_projections(Z: np.ndarray, y: np.ndarray, seed: int = 42, do_all_4: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    F_flat = tl.unfold(Z, 0).astype(np.float32)
    N = len(y)
    projs: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    # 1. PCA
    p_pca = orient_and_norm_2d(PCA(n_components=2, random_state=seed).fit_transform(F_flat), y)
    projs["pca"] = p_pca
    metrics["pca"] = eval_2d_metrics(p_pca, y)

    # 2. UMAP
    n_nb = min(20, max(8, N // 8))
    try:
        um = umap.UMAP(n_components=2, n_neighbors=n_nb, min_dist=0.25, metric="cosine", random_state=seed)
        p_umap = orient_and_norm_2d(um.fit_transform(F_flat), y)
    except Exception:
        p_umap = p_pca.copy()
    projs["umap"] = p_umap
    metrics["umap"] = eval_2d_metrics(p_umap, y)

    if do_all_4:
        # 3. CP Rank-2
        try:
            _, factors = tl.decomposition.parafac(
                Z.astype(np.float32, copy=False), rank=2, init="svd", random_state=seed, n_iter_max=30, tol=1e-4
            )
            p_cp = orient_and_norm_2d(factors[0], y)
        except Exception:
            p_cp = p_pca.copy()
        projs["cp"] = p_cp
        metrics["cp"] = eval_2d_metrics(p_cp, y)

        # 4. t-SNE
        perp = min(35, max(10, N // 12))
        try:
            ts = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed, max_iter=600)
            p_tsne = orient_and_norm_2d(ts.fit_transform(F_flat), y)
        except Exception:
            p_tsne = p_pca.copy()
        projs["tsne"] = p_tsne
        metrics["tsne"] = eval_2d_metrics(p_tsne, y)

    return projs, metrics


def build_hybrid_live_tensor_32d(
    X_std: np.ndarray,
    M_feat_disc: np.ndarray,
    M_feat_cont: np.ndarray,
    target_dim: int = 32,
) -> np.ndarray:
    """
    Build a compact (N, V, T, 32) tensor spanning:
      [M_feat_disc (4d), M_feat_cont (4d), top-24 orthogonal residual PCA directions]
    so live TULCA in the web app preserves 100% of the exact Direct D=512 subspace!
    """
    N, V, T, D = X_std.shape
    if D <= target_dim:
        return X_std.astype(np.float16)

    # Orthonormalize [M_feat_disc, M_feat_cont] via QR
    B_init = np.concatenate([M_feat_disc, M_feat_cont], axis=1).astype(np.float64)
    Q_init, _ = np.linalg.qr(B_init)
    k_init = min(Q_init.shape[1], target_dim)
    Q_init = Q_init[:, :k_init]
    k_res = target_dim - k_init

    if k_res > 0:
        flat = X_std.astype(np.float32).reshape(-1, D)
        if torch.cuda.is_available():
            with torch.no_grad():
                tf = torch.from_numpy(flat).cuda()
                tf = tf - tf.mean(dim=0, keepdim=True)
                tq = torch.from_numpy(Q_init.astype(np.float32)).cuda()
                # Project out Q_init subspace
                tf_res = tf - (tf @ tq) @ tq.T
                cov = (tf_res.T @ tf_res) / max(1, tf_res.shape[0] - 1)
                _, evecs = torch.linalg.eigh(cov.double())
                Q_res = evecs[:, -k_res:].flip(dims=[1]).cpu().numpy()
                del tf, tf_res, cov, evecs
        else:
            xc = (flat - flat.mean(axis=0, keepdims=True)).astype(np.float64)
            xc_res = xc - (xc @ Q_init) @ Q_init.T
            cov = (xc_res.T @ xc_res) / max(1, xc_res.shape[0] - 1)
            _, evecs = np.linalg.eigh(cov)
            Q_res = evecs[:, -k_res:][:, ::-1]
        Q_all, _ = np.linalg.qr(np.concatenate([Q_init, Q_res], axis=1))
        Q_all = Q_all[:, :target_dim].astype(np.float32)
    else:
        Q_all = Q_init.astype(np.float32)

    proj = (X_std.astype(np.float32).reshape(-1, D) @ Q_all).reshape(N, V, T, target_dim)
    return proj.astype(np.float16)


def compute_weighted_phys_corrs(
    X_tac: np.ndarray,
    tac_names: List[str],
    pts_axis1: np.ndarray,
    M_pos: np.ndarray,
    M_time: np.ndarray,
) -> List[Dict[str, float]]:
    # Exclude ball (node 0) for physical correlation weighting
    w_vt = np.abs(M_pos[1:, 0:1]).astype(np.float32) * np.abs(M_time[None, :, 0]).astype(np.float32)
    w_vt = w_vt / (float(w_vt.sum()) + 1e-12)
    tac_play = np.tensordot(X_tac[:, 1:, :, :], w_vt, axes=([1, 2], [0, 1]))
    ax = pts_axis1.astype(np.float64) - float(pts_axis1.mean())
    an = float(np.sqrt(np.sum(ax ** 2)) + 1e-12)
    corrs = []
    for ch, nm in enumerate(tac_names):
        tc = tac_play[:, ch].astype(np.float64) - float(tac_play[:, ch].mean())
        r = float(np.sum(ax * tc) / (an * float(np.sqrt(np.sum(tc ** 2)) + 1e-12)))
        corrs.append({"name": nm, "r": round(r, 4)})
    return corrs


def eval_cv5_direct_tulca(X: np.ndarray, y: np.ndarray, core_max: int = 4, seed: int = 42) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, fishers = [], [], []
    X_f = np.asarray(X, dtype=np.float32)
    for tr, te in skf.split(np.zeros(len(y)), y):
        X_tr_s, X_te_s, _, _ = standardize_mode0_stats(X_f[tr], X_f[te])
        tm = fit_tulca_weighted(X_tr_s, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
        F_tr = tl.unfold(tm.transform(X_tr_s.astype(np.float64)), 0)
        F_te = tl.unfold(tm.transform(X_te_s.astype(np.float64)), 0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y[tr])
        prob = clf.predict_proba(F_te)[:, 1]
        rocs.append(float(roc_auc_score(y[te], prob)))
        prs.append(float(average_precision_score(y[te], prob)))
        pts_te = PCA(n_components=2, random_state=seed).fit(F_tr).transform(F_te)
        fishers.append(float(compute_fisher_ratio_2d(pts_te, y[te])))
    return {
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_roc_std": round(float(np.std(rocs)), 4),
        "cv5_pr_auc": round(float(np.mean(prs)), 4),
        "cv5_unseen_2d_fisher": round(float(np.mean(fishers)), 4),
    }


def eval_cv5_flat_lr(H: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs = [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        sc = StandardScaler().fit(H[tr])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(sc.transform(H[tr]), y[tr])
        p = clf.predict_proba(sc.transform(H[te]))[:, 1]
        rocs.append(float(roc_auc_score(y[te], p)))
        prs.append(float(average_precision_score(y[te], p)))
    return {
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_pr_auc": round(float(np.mean(prs)), 4),
    }


def process_model_variant(
    X_4d: np.ndarray,
    H_flat: Optional[np.ndarray],
    X_tac: np.ndarray,
    tac_names: List[str],
    y: np.ndarray,
    build_live: bool = True,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    cv_tulca = eval_cv5_direct_tulca(X_4d, y, core_max=4)
    cv_flat = eval_cv5_flat_lr(H_flat, y) if H_flat is not None else None

    X_f = np.asarray(X_4d, dtype=np.float32)
    X_std, _, _, _ = standardize_mode0_stats(X_f)

    tm_disc = fit_tulca_weighted(X_std, y, (0.0, 0.0), (1.0, 1.0), core_max=4)
    tm_cont = fit_tulca_weighted(X_std, y, (0.0, 1.0), (1.0, 0.0), core_max=4)

    Z_disc = tm_disc.transform(X_std.astype(np.float64)).astype(np.float32)
    Z_cont = tm_cont.transform(X_std.astype(np.float64)).astype(np.float32)

    projs_disc, met_disc = compute_4_projections(Z_disc, y, seed=42, do_all_4=True)
    projs_cont, met_cont = compute_4_projections(Z_cont, y, seed=42, do_all_4=False)

    M_pos = tm_disc.Ms_[0].astype(np.float32)
    M_time = tm_disc.Ms_[1].astype(np.float32)
    M_feat_disc = tm_disc.Ms_[2].astype(np.float32)
    M_feat_cont = tm_cont.Ms_[2].astype(np.float32)

    ep = np.sum(M_pos ** 2, axis=1)
    et = np.sum(M_time ** 2, axis=1)
    e_pos = (ep / max(ep.sum(), 1e-12)).astype(np.float32)
    e_time = (et / max(et.sum(), 1e-12)).astype(np.float32)

    phys_corrs = compute_weighted_phys_corrs(X_tac, tac_names, projs_disc["pca"][:, 0], M_pos, M_time)

    # Full-cohort axis-1 score (oriented BD = positive)
    axis1_score = projs_disc["pca"][:, 0].astype(np.float32)

    summary = {
        "cv5_tulca_d512": cv_tulca,
        "cv5_flat_512d": cv_flat,
        "gain_vs_flat": round(cv_tulca["cv5_roc_auc"] - cv_flat["cv5_roc_auc"], 4) if cv_flat else None,
        "full_disc_2d": met_disc,
        "full_cont_2d": met_cont,
        "e_pos": [round(float(v), 5) for v in e_pos],
        "e_time": [round(float(v), 5) for v in e_time],
        "M_pos_comp012": np.round(M_pos[:, : min(3, M_pos.shape[1])], 4).tolist(),
        "M_time_comp012": np.round(M_time[:, : min(3, M_time.shape[1])], 4).tolist(),
        "physical_correlations": phys_corrs,
    }

    arrays = {
        "disc_pca": projs_disc["pca"],
        "disc_cp": projs_disc["cp"],
        "disc_umap": projs_disc["umap"],
        "disc_tsne": projs_disc["tsne"],
        "cont_pca": projs_cont["pca"],
        "cont_umap": projs_cont["umap"],
        "axis1_score": axis1_score,
        "M_pos": M_pos,
        "M_time": M_time,
        "e_pos": e_pos,
        "e_time": e_time,
    }
    if build_live:
        arrays["X_live"] = build_hybrid_live_tensor_32d(X_std, M_feat_disc, M_feat_cont, target_dim=32)

    return summary, arrays


def main() -> None:
    t_all = time.time()
    for d in (OUT_DIR, CKPT_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Per-Tactic Original SA-TDGFormer + Direct D=512 TULCA Pipeline | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    x_clean = z["data"].astype(np.float32)  # (2492, 3, 64, 14)
    y_bd = z["is_breakdown"].astype(np.int64)
    tactics = define_tactics(z)

    # Load physical tactical 8ch + raw 3ch T=16 tensors (for Raw baseline & post-hoc correlations)
    b_nb = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    X_raw_all = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_tac_all = np.transpose(b_nb["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    tac_names = list(b_nb["feature_names"])

    # Load Global Base checkpoint & cached (2492, 14, 16, 512)
    global_state = torch.load(PREV_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    zg = np.load(PREV_GLOBAL_CACHE)
    Xg_all = zg["X_clean"]
    Hg_all = zg["H_clean"].astype(np.float32)

    master_report: Dict = {
        "meta": {
            "num_tactics": len(tactics),
            "dataset": str(LABELED_NPZ),
            "model_architecture": "Original SA-TDGFormer (AGCN+TDCN 256d + ST-Transformer 256d, Direct D=512 TULCA 4x4x4)",
            "tactical_feature_names": tac_names,
            "node_names": list(b_nb["node_names"]),
        },
        "tactics": [],
    }

    for ti, td in enumerate(tactics):
        tid = td["id"]
        idxs = td["idxs"]
        y_c = y_bd[idxs]
        reuse_key = td["reuse_key"]
        t_dir = MODELS_DIR / tid
        sum_path = t_dir / "summary.json"
        npz_path = t_dir / "tulca_bundle.npz"

        if sum_path.exists() and npz_path.exists():
            print(f"[{ti+1:2d}/11] {tid} (N={len(idxs)}, BD={int(y_c.sum())}) — cached, loading summary...")
            master_report["tactics"].append(json.loads(sum_path.read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        t_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{ti+1:2d}/11] {tid} | N={len(idxs)}, BD={int(y_c.sum())} ({100.0*y_c.mean():.1f}%) | reuse={reuse_key}")

        bs = 128 if len(idxs) >= 450 else 64

        # 1. Scratch SSL (reuse if available, else train)
        scr_ckpt_dst = CKPT_DIR / f"{tid}_scratch.pt"
        if reuse_key and (PREV_ORIG_DIR / f"cache/orig_scratch_{reuse_key}.npz").exists():
            zs = np.load(PREV_ORIG_DIR / f"cache/orig_scratch_{reuse_key}.npz")
            Xs, Hs = zs["X_clean"], zs["H_clean"].astype(np.float32)
            scr_sec, scr_loss = float(zs["train_sec"]), float(zs["best_loss"])
            src_ck = PREV_ORIG_DIR / f"checkpoints/orig_scratch_{reuse_key}.pt"
            if src_ck.exists() and not scr_ckpt_dst.exists():
                shutil.copy2(src_ck, scr_ckpt_dst)
            print(f"    reused Scratch cache ({Xs.shape}, best_loss={scr_loss:.4f})")
        else:
            m_s, scr_loss, scr_sec = train_orig_ssl(
                f"Scr_{tid}", x_clean, idxs,
                epochs=50, lr=1.0e-3, batch_size=bs,
                init_state=None, mask_ratio=0.80, ema_momentum=0.992,
                warmup_epochs=4, warmup_distill=15.0, min_best_epoch=10, seed=42 + ti,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m_s.state_dict().items()}, scr_ckpt_dst)
            Xs, Hs = extract_orig_4d_and_flat(m_s, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
            del m_s
            torch.cuda.empty_cache()

        # 2. Warm-Start SSL (reuse if available, else train)
        wm_ckpt_dst = CKPT_DIR / f"{tid}_warmstart.pt"
        if reuse_key and (PREV_ORIG_DIR / f"cache/orig_warmstart_{reuse_key}.npz").exists():
            zw = np.load(PREV_ORIG_DIR / f"cache/orig_warmstart_{reuse_key}.npz")
            Xw, Hw = zw["X_clean"], zw["H_clean"].astype(np.float32)
            wm_sec, wm_loss = float(zw["train_sec"]), float(zw["best_loss"])
            src_ck = PREV_ORIG_DIR / f"checkpoints/orig_warmstart_{reuse_key}.pt"
            if src_ck.exists() and not wm_ckpt_dst.exists():
                shutil.copy2(src_ck, wm_ckpt_dst)
            print(f"    reused WarmStart cache ({Xw.shape}, best_loss={wm_loss:.4f})")
        else:
            m_w, wm_loss, wm_sec = train_orig_ssl(
                f"Warm_{tid}", x_clean, idxs,
                epochs=30, lr=3.0e-4, batch_size=bs,
                init_state=global_state, mask_ratio=0.80, ema_momentum=0.990,
                warmup_epochs=3, warmup_distill=8.0, min_best_epoch=5, seed=142 + ti,
            )
            torch.save({k: v.detach().cpu().clone() for k, v in m_w.state_dict().items()}, wm_ckpt_dst)
            Xw, Hw = extract_orig_4d_and_flat(m_w, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
            del m_w
            torch.cuda.empty_cache()

        # 3. Direct D=512 4D TULCA on Scratch, Warm-Start, Global, and Raw
        print(f"    computing Direct D=512 4D TULCA (5-Fold CV + 4 projections + 32d hybrid live tensor)...")
        X_tac_c = X_tac_all[idxs]
        s_scr, a_scr = process_model_variant(Xs, Hs, X_tac_c, tac_names, y_c, build_live=True)
        s_wm, a_wm = process_model_variant(Xw, Hw, X_tac_c, tac_names, y_c, build_live=True)
        s_glob, a_glob = process_model_variant(Xg_all[idxs], Hg_all[idxs], X_tac_c, tac_names, y_c, build_live=True)
        s_raw, a_raw = process_model_variant(X_raw_all[idxs], None, X_tac_c, tac_names, y_c, build_live=False)

        s_scr["train_sec"] = round(scr_sec, 1)
        s_scr["best_loss"] = round(scr_loss, 4)
        s_wm["train_sec"] = round(wm_sec, 1)
        s_wm["best_loss"] = round(wm_loss, 4)

        save_dict = {
            "row_idx": idxs.astype(np.int64),
            "y_bd": y_c.astype(np.int64),
        }
        for prefix, arrs in [("scratch", a_scr), ("warmstart", a_wm), ("global", a_glob), ("raw", a_raw)]:
            for k, v in arrs.items():
                save_dict[f"{prefix}_{k}"] = v
        np.savez_compressed(npz_path, **save_dict)

        summary = {
            "id": tid,
            "group": td["group"],
            "short_label": td["short_label"],
            "title": td["title"],
            "n_plays": int(len(idxs)),
            "n_breakdowns": int(y_c.sum()),
            "bd_rate": round(float(y_c.mean()), 4),
            "reused_from_prev": bool(reuse_key),
            "batch_size": int(bs),
            "elapsed_sec": round(time.time() - t0, 1),
            "models": {
                "scratch": s_scr,
                "warmstart": s_wm,
                "global": s_glob,
                "raw": s_raw,
            },
        }
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        master_report["tactics"].append(summary)

        print(
            f"  => {tid} Direct-D512 ROC: Raw={s_raw['cv5_tulca_d512']['cv5_roc_auc']:.3f} | "
            f"Glob={s_glob['cv5_tulca_d512']['cv5_roc_auc']:.3f} | "
            f"Scr={s_scr['cv5_tulca_d512']['cv5_roc_auc']:.3f} (Flat={s_scr['cv5_flat_512d']['cv5_roc_auc']:.3f}) | "
            f"Warm={s_wm['cv5_tulca_d512']['cv5_roc_auc']:.3f} (Flat={s_wm['cv5_flat_512d']['cv5_roc_auc']:.3f}) | "
            f"bundle={npz_path.stat().st_size/1e6:.1f}MB ({time.time()-t0:.1f}s)"
        )

    master_path = OUT_DIR / "master_tactic_studio_report.json"
    master_path.write_text(json.dumps(master_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL 11 TACTICS COMPLETE in {time.time() - t_all:.1f}s -> {master_path} ===")


if __name__ == "__main__":
    main()
