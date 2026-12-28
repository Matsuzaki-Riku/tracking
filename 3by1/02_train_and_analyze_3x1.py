#!/usr/bin/env python3
"""
Step 2: Fresh 3x1_Trips-ONLY SSL training, Trips-Side Mirror Ablation,
5-Task Leak-Free 5-Fold CV Benchmarks, Post-TULCA Euclidean UMAP & C1..C4
Clusters, Route x Shell / Disguise Matrices, and Exact Multilinear (<1e-12)
Spatio-Temporal Attribution inside `3by1/results/`.

Strict Isolation Guarantee:
- All models, normalizations, TULCA fits, UMAP projections, and attribution maps
  use ONLY the N = 1,143 `3x1_Trips` plays in `3by1/data/`.
- `Original SA-TDGFormer` is kept at exact `Direct D=512` (NO pre-PCA!).
- `umap.UMAP` runs sequentially on the main thread (never inside threads).
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

OUT_ROOT = Path(__file__).resolve().parent
LIB_DIR = OUT_ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import numpy as np
import pandas as pd
import torch
import umap
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from trips_ssl_trainers import (
    extract_orig_4d_and_flat,
    extract_sem_4d,
    get_device,
    make_orig_model,
    make_sem_model,
    prepare_graph_tensors_full14,
    set_seed,
    train_orig_ssl,
    train_sem_ssl,
)
from tulca_utils import (
    fit_tulca_weighted,
    orient_and_norm_2d,
    standardize_mode0_stats,
)

DATA_DIR = OUT_ROOT / "data"
CKPT_DIR = OUT_ROOT / "checkpoints"
RES_DIR = OUT_ROOT / "results"

ORIG_ORIENT_NPZ = DATA_DIR / "trips3x1_T64_original_orient.npz"
TRIPS_CANON_NPZ = DATA_DIR / "trips3x1_T64_trips_left_canonical.npz"
TRIPS_SHIFT_NPZ = DATA_DIR / "trips3x1_T64_trips_left_shift3yd.npz"
TRIPS_SJ_NPZ = DATA_DIR / "trips3x1_T64_trips_left_shift_jitter.npz"
META_CSV = DATA_DIR / "trips3x1_plays_metadata.csv"

NODE_ROLES_13_CAUSAL = [
    "QB",
    "Solo_X",
    "RB_Back",
    "Trips_3_In",
    "Trips_2_Mid",
    "Trips_1_Out",
    "Def1_SoloCB",
    "Def2_WeakLBS",
    "Def3_Mid1",
    "Def4_Mid2",
    "Def5_TripsApex",
    "Def6_TripsSlotS",
    "Def7_TripsOutCB",
]

ROLE_GROUPS = {
    "QB": [0],
    "Solo_X": [1],
    "RB_Back": [2],
    "Trips_3_In": [3],
    "Trips_2_Mid": [4],
    "Trips_1_Out": [5],
    "Def1_SoloCB": [6],
    "Def_Weak_Mid": [7, 8, 9],
    "Def_Trips_ApexS": [10, 11],
    "Def7_TripsOutCB": [12],
}

CORE_ROUTE_IDS = [
    "RC1_CurlFlat_Hitch",
    "RC2_FourVerts_PostGo",
    "RC3_Mesh_Cross",
    "RC4_Flood_Sail_Out",
    "RC5_Dagger_Dig_In",
    "RC6_Slant_Flat_Quick",
]

DISGUISE_ORDER = ["Static_1H", "Static_2H", "Disguise_2H_to_1H", "Disguise_1H_to_2H"]
SHELL_ORDER = ["1High_Press (Cov1/P3)", "1High_Off (Cov3)", "2High_Press (Cov2)", "2High_Off (Cov4/T2)"]


def cohens_d_binary(vals: np.ndarray, y: np.ndarray) -> float:
    v1 = vals[y == 1]
    v0 = vals[y == 0]
    if len(v1) < 2 or len(v0) < 2:
        return 0.0
    m1, m0 = np.mean(v1), np.mean(v0)
    s1, s0 = np.var(v1, ddof=1), np.var(v0, ddof=1)
    sp = np.sqrt(((len(v1) - 1) * s1 + (len(v0) - 1) * s0) / max(1, len(v1) + len(v0) - 2))
    return float((m1 - m0) / (sp + 1e-12))


def fisher_ratio_2d(pts: np.ndarray, y: np.ndarray) -> float:
    p0 = pts[y == 0]
    p1 = pts[y == 1]
    if len(p0) < 2 or len(p1) < 2:
        return 0.0
    mu0, mu1 = p0.mean(axis=0), p1.mean(axis=0)
    between = float(np.sum((mu1 - mu0) ** 2))
    within = float(np.mean(np.sum((p0 - mu0) ** 2, axis=1)) + np.mean(np.sum((p1 - mu1) ** 2, axis=1)))
    return float(between / (within + 1e-12))


def eval_binary_linear_auc(X_2d: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X_2d, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_2d[tr])
        Xte = sc.transform(X_2d[te])
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=seed)
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y, oof))


def tulca_cv5_benchmark(
    X_4d: np.ndarray,
    y: np.ndarray,
    core_max: int = 4,
    seed: int = 42,
    w_tg: Tuple[float, float] = (0.0, 1.0),
    w_bg: Tuple[float, float] = (1.0, 0.0),
) -> Dict:
    """Strict leak-free 5-Fold Stratified CV: Mode-0 std -> TULCA -> LogisticRegression."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_prob = np.zeros(len(y), dtype=np.float64)
    oof_score = np.zeros(len(y), dtype=np.float64)
    oof_pred = np.zeros(len(y), dtype=int)
    fold_aucs = []
    for f_idx, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        Xtr_s, Xte_s, _, _ = standardize_mode0_stats(X_4d[tr], X_4d[te])
        tm = fit_tulca_weighted(Xtr_s, y[tr], w_tg=w_tg, w_bg=w_bg, w_bw=(1.0, 1.0), core_max=core_max)
        Ztr = tm.transform(np.asarray(Xtr_s, dtype=np.float64)).reshape(len(tr), -1)
        Zte = tm.transform(np.asarray(Xte_s, dtype=np.float64)).reshape(len(te), -1)
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=seed + f_idx)
        clf.fit(Ztr, y[tr])
        prob = clf.predict_proba(Zte)[:, 1]
        oof_prob[te] = prob
        oof_score[te] = clf.decision_function(Zte)
        oof_pred[te] = (prob >= 0.5).astype(int)
        fold_aucs.append(float(roc_auc_score(y[te], prob)))

    return {
        "roc_auc": float(roc_auc_score(y, oof_prob)),
        "roc_auc_fold_std": float(np.std(fold_aucs)),
        "pr_auc": float(average_precision_score(y, oof_prob)),
        "bal_acc": float(balanced_accuracy_score(y, oof_pred)),
        "cohens_d": cohens_d_binary(oof_score, y),
        "n_total": int(len(y)),
        "n_pos": int(y.sum()),
        "oof_prob": oof_prob,
        "oof_score": oof_score,
    }


def load_raw_4d_t16(npz_path: Path) -> np.ndarray:
    """Load raw (x, y, s) normalized tensor and 4-frame average -> (N, 14, 16, 3)."""
    z = np.load(npz_path)
    arr = z["data"].astype(np.float32)  # (N, 3, 64, 14)
    arr16 = arr.reshape(arr.shape[0], 3, 16, 4, 14).mean(axis=3)  # (N, 3, 16, 14)
    return np.transpose(arr16, (0, 3, 2, 1)).copy()  # (N, 14, 16, 3)


def make_rule_4d_t16(bundle: Dict) -> np.ndarray:
    """Average 8ch relational features over 4-frame windows -> (N, 14, 16, 8)."""
    x_rel = bundle["x_rel"].astype(np.float32)  # (N, 8, 64, 14)
    x16 = x_rel.reshape(x_rel.shape[0], x_rel.shape[1], 16, 4, 14).mean(axis=3)
    return np.transpose(x16, (0, 3, 2, 1)).copy()  # (N, 14, 16, 8)


def train_or_load_orig(
    ckpt_path: Path,
    tag: str,
    x_all: np.ndarray,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 128,
    retrain: bool = False,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = get_device()
    if ckpt_path.exists() and not retrain:
        print(f"  [LOAD] {ckpt_path.name}")
        model = make_orig_model(device)
        st = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(st, strict=True)
        model.eval()
        return model, None, 0.0
    print(f"  [TRAIN] {tag} ({epochs} epochs, N={len(x_all)})...")
    idxs = np.arange(len(x_all), dtype=int)
    model, best_loss, elapsed = train_orig_ssl(
        tag=tag,
        x_all=x_all,
        idxs=idxs,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=42,
    )
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)
    print(f"  [SAVED] {ckpt_path.name} (best_loss={best_loss:.4f}, {elapsed:.1f}s)")
    return model, best_loss, elapsed


def train_or_load_sem(
    ckpt_path: Path,
    tag: str,
    bundle: Dict,
    epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 128,
    retrain: bool = False,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = get_device()
    if ckpt_path.exists() and not retrain:
        print(f"  [LOAD] {ckpt_path.name}")
        model = make_sem_model(bundle, device)
        st = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(st, strict=True)
        model.eval()
        return model, None, 0.0
    print(f"  [TRAIN] {tag} ({epochs} epochs, N={len(bundle['x_rel'])})...")
    idxs = np.arange(len(bundle["x_rel"]), dtype=int)
    model, best_loss, elapsed = train_sem_ssl(
        tag=tag,
        bundle=bundle,
        idxs=idxs,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=42,
    )
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)
    print(f"  [SAVED] {ckpt_path.name} (best_loss={best_loss:.4f}, {elapsed:.1f}s)")
    return model, best_loss, elapsed


def compute_exact_st_attribution_cv(
    X_13_4d: np.ndarray,
    y: np.ndarray,
    core_max: int = 4,
    seed: int = 42,
) -> Dict:
    """Exact multilinear back-projection S_i(v, tau) for 13 causal players x 16 phases."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    N, V, T, D = X_13_4d.shape
    S_oof = np.zeros((N, V, T), dtype=np.float64)
    oof_score = np.zeros(N, dtype=np.float64)
    oof_prob = np.zeros(N, dtype=np.float64)
    max_cons_err = 0.0

    for f_idx, (tr, te) in enumerate(skf.split(np.zeros(N), y)):
        Xtr_s, Xte_s, _, _ = standardize_mode0_stats(X_13_4d[tr], X_13_4d[te])
        tm = fit_tulca_weighted(Xtr_s, y[tr], w_tg=(0.0, 1.0), w_bg=(1.0, 0.0), w_bw=(1.0, 1.0), core_max=core_max)
        Ztr = tm.transform(np.asarray(Xtr_s, dtype=np.float64))
        core_shape = Ztr.shape[1:]
        Ztr_f = Ztr.reshape(len(tr), -1)
        Zte_f = tm.transform(np.asarray(Xte_s, dtype=np.float64)).reshape(len(te), -1)

        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=seed + f_idx)
        clf.fit(Ztr_f, y[tr])

        # Exact multilinear back-projection
        M0, M1, M2 = tm.Ms_[0], tm.Ms_[1], tm.Ms_[2]
        W_core = clf.coef_[0].reshape(core_shape)
        G = np.einsum("abc,va,tb,dc->vtd", W_core, M0, M1, M2)
        S_te = np.einsum("nvtd,vtd->nvt", np.asarray(Xte_s, dtype=np.float64), G)

        dec_te = clf.decision_function(Zte_f)
        err = float(np.max(np.abs((dec_te - clf.intercept_[0]) - S_te.sum(axis=(1, 2)))))
        max_cons_err = max(max_cons_err, err)

        S_oof[te] = S_te
        oof_score[te] = dec_te
        oof_prob[te] = clf.predict_proba(Zte_f)[:, 1]

    assert max_cons_err < 1e-10, f"Conservation error too large: {max_cons_err}"
    return {
        "S_oof": S_oof,
        "oof_score": oof_score,
        "oof_prob": oof_prob,
        "roc_auc": float(roc_auc_score(y, oof_prob)),
        "pr_auc": float(average_precision_score(y, oof_prob)),
        "max_conservation_err": float(max_cons_err),
    }


def run_smoke_train(device: torch.device) -> None:
    """Verify 100% standalone checkpoint strict-load + 1-epoch training of both SSL architectures."""
    print("=== SMOKE TEST: Standalone 3by1/lib/ Training & Strict Checkpoint Check ===")
    bundle_c = prepare_graph_tensors_full14(TRIPS_CANON_NPZ, t_sem=16)
    x_c = np.load(TRIPS_CANON_NPZ)["data"].astype(np.float32)

    for ck in ("sem_satdgformer_3x1_orig_orient.pt", "sem_satdgformer_3x1_trips_left.pt"):
        p = CKPT_DIR / ck
        if p.exists():
            m = make_sem_model(bundle_c, device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True), strict=True)
            print(f"  [STRICT LOAD OK] {ck}")
            del m

    for ck in ("orig_satdgformer_3x1_orig_orient.pt", "orig_satdgformer_3x1_trips_left.pt"):
        p = CKPT_DIR / ck
        if p.exists():
            m = make_orig_model(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True), strict=True)
            print(f"  [STRICT LOAD OK] {ck}")
            del m

    sub_idx = np.arange(min(256, len(x_c)), dtype=int)
    m_sem, l_sem, t_sem = train_sem_ssl(
        tag="SMOKE_Sem32d", bundle=bundle_c, idxs=sub_idx,
        epochs=1, lr=1e-3, batch_size=128, min_best_epoch=0, seed=42,
    )
    f_sem = extract_sem_4d(m_sem, bundle_c["x_rel"][:32], bundle_c["e_sem"][:32], device)
    assert np.isfinite(l_sem) and f_sem.shape == (32, 14, 16, 32), f"Bad sem output: {l_sem}, {f_sem.shape}"
    print(f"  [1-EPOCH TRAIN OK] Sem32d: loss={l_sem:.4f}, out_shape={f_sem.shape}, {t_sem:.1f}s")
    del m_sem

    m_orig, l_orig, t_orig = train_orig_ssl(
        tag="SMOKE_OrigD512", x_all=x_c, idxs=sub_idx,
        epochs=1, lr=1e-3, batch_size=128, min_best_epoch=0, seed=42,
    )
    f_orig, h_flat = extract_orig_4d_and_flat(m_orig, x_c[:32], device)
    assert np.isfinite(l_orig) and f_orig.shape == (32, 14, 16, 512) and h_flat.shape == (32, 512)
    print(f"  [1-EPOCH TRAIN OK] OrigD512: loss={l_orig:.4f}, out_shape={f_orig.shape}, {t_orig:.1f}s")
    del m_orig
    torch.cuda.empty_cache()
    print("=== SMOKE TEST PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--smoke-train", action="store_true", help="Run 1-epoch standalone training & strict checkpoint check")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    device = get_device()
    print(f"Device: {device} | Retrain: {args.retrain} | Smoke: {args.smoke_train}")

    if args.smoke_train:
        run_smoke_train(device)
        return

    df = pd.read_csv(META_CSV)
    N = len(df)
    assert N == 1143, f"Expected 1143 rows, got {N}"

    # Labels for 5 Trips-specific tasks
    y_bd = df["is_breakdown"].astype(int).values
    y_trips_side = (df["trips_side"].values == "Right").astype(int)  # 1 = Right (was mirrored), 0 = Left
    y_disg = df["is_disguised"].astype(int).values
    y_2high = (df["shell_2"].values == "2-High").astype(int)

    mask_comp = df["pass_result"].astype(str).values == "C"
    idx_comp = np.where(mask_comp)[0]
    y_prod_comp = (df["epa"].values[idx_comp] > 0.0).astype(int)

    mask_side = df["target_side"].isin(["Trips_Strong", "Backside_SoloX"]).values
    idx_side = np.where(mask_side)[0]
    y_strong_target = (df["target_side"].values[idx_side] == "Trips_Strong").astype(int)

    print(f"\nTask sizes (strictly 3x1_Trips N={N}):")
    print(f"  T1 Breakdown vs Normal        : {N} (BD={y_bd.sum()})")
    print(f"  T2 Productive vs Trap Comp    : {len(idx_comp)} (Prod={y_prod_comp.sum()}, Trap={(1-y_prod_comp).sum()})")
    print(f"  T3 Coverage Disguise          : {N} (Disg={y_disg.sum()})")
    print(f"  T4 Trips-Strong vs Solo-X Tgt : {len(idx_side)} (TripsStrong={y_strong_target.sum()}, SoloX={(1-y_strong_target).sum()})")
    print(f"  T5 2-High vs 1-High Shell     : {N} (2H={y_2high.sum()}, 1H={(1-y_2high).sum()})")

    # Load raw arrays & build graph bundles
    print("\n[1/6] Preparing 3x1_Trips-only graph bundles...")
    z_orig = np.load(ORIG_ORIENT_NPZ)
    x_raw_orig_64 = z_orig["data"].astype(np.float32)
    z_canon = np.load(TRIPS_CANON_NPZ)
    x_raw_canon_64 = z_canon["data"].astype(np.float32)
    x_raw_shift_64 = np.load(TRIPS_SHIFT_NPZ)["data"].astype(np.float32)
    x_raw_sj_64 = np.load(TRIPS_SJ_NPZ)["data"].astype(np.float32)

    bundle_orig = prepare_graph_tensors_full14(ORIG_ORIENT_NPZ, t_sem=16)
    bundle_canon = prepare_graph_tensors_full14(TRIPS_CANON_NPZ, t_sem=16)
    bundle_shift = prepare_graph_tensors_full14(TRIPS_SHIFT_NPZ, t_sem=16)
    bundle_sj = prepare_graph_tensors_full14(TRIPS_SJ_NPZ, t_sem=16)

    # Train or load 4 strictly 3x1_Trips-only SSL encoders
    print("\n[2/6] Training / loading fresh 3x1_Trips-ONLY SSL models...")
    train_logs = {}

    m_sem_orig, bl, el = train_or_load_sem(
        CKPT_DIR / "sem_satdgformer_3x1_orig_orient.pt",
        "Sem32d_OrigOrient", bundle_orig, epochs=60, lr=1e-3, batch_size=128,
        retrain=args.retrain, device=device,
    )
    train_logs["Sem32d_OrigOrient"] = {"best_loss": bl, "elapsed_s": el}
    X_sem_orig = extract_sem_4d(m_sem_orig, bundle_orig["x_rel"], bundle_orig["e_sem"], device)
    del m_sem_orig

    m_sem_canon, bl, el = train_or_load_sem(
        CKPT_DIR / "sem_satdgformer_3x1_trips_left.pt",
        "Sem32d_TripsCanon", bundle_canon, epochs=60, lr=1e-3, batch_size=128,
        retrain=args.retrain, device=device,
    )
    train_logs["Sem32d_TripsCanon"] = {"best_loss": bl, "elapsed_s": el}
    X_sem_canon = extract_sem_4d(m_sem_canon, bundle_canon["x_rel"], bundle_canon["e_sem"], device)
    X_sem_shift = extract_sem_4d(m_sem_canon, bundle_shift["x_rel"], bundle_shift["e_sem"], device)
    X_sem_sj = extract_sem_4d(m_sem_canon, bundle_sj["x_rel"], bundle_sj["e_sem"], device)
    del m_sem_canon

    m_orig_orig, bl, el = train_or_load_orig(
        CKPT_DIR / "orig_satdgformer_3x1_orig_orient.pt",
        "OrigD512_OrigOrient", x_raw_orig_64, epochs=50, lr=1e-3, batch_size=128,
        retrain=args.retrain, device=device,
    )
    train_logs["OrigD512_OrigOrient"] = {"best_loss": bl, "elapsed_s": el}
    X_orig_orig, _ = extract_orig_4d_and_flat(m_orig_orig, x_raw_orig_64, device)
    del m_orig_orig

    m_orig_canon, bl, el = train_or_load_orig(
        CKPT_DIR / "orig_satdgformer_3x1_trips_left.pt",
        "OrigD512_TripsCanon", x_raw_canon_64, epochs=50, lr=1e-3, batch_size=128,
        retrain=args.retrain, device=device,
    )
    train_logs["OrigD512_TripsCanon"] = {"best_loss": bl, "elapsed_s": el}
    X_orig_canon, _ = extract_orig_4d_and_flat(m_orig_canon, x_raw_canon_64, device)
    X_orig_shift, _ = extract_orig_4d_and_flat(m_orig_canon, x_raw_shift_64, device)
    X_orig_sj, _ = extract_orig_4d_and_flat(m_orig_canon, x_raw_sj_64, device)
    del m_orig_canon
    torch.cuda.empty_cache()

    X_raw_orig = load_raw_4d_t16(ORIG_ORIENT_NPZ)
    X_raw_canon = load_raw_4d_t16(TRIPS_CANON_NPZ)
    X_raw_shift = load_raw_4d_t16(TRIPS_SHIFT_NPZ)
    X_raw_sj = load_raw_4d_t16(TRIPS_SJ_NPZ)

    X_rule_orig = make_rule_4d_t16(bundle_orig)
    X_rule_canon = make_rule_4d_t16(bundle_canon)
    X_rule_shift = make_rule_4d_t16(bundle_shift)
    X_rule_sj = make_rule_4d_t16(bundle_sj)

    # Experiment A: Left/Right Mirror Bias Ablation (sequential UMAP on main thread!)
    print("\n[3/6] Experiment A: Trips Left/Right Mirror Bias Ablation (sequential UMAP)...")
    umap_raw_orig = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(
        StandardScaler().fit_transform(X_raw_orig.reshape(N, -1))
    )
    umap_raw_canon = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(
        StandardScaler().fit_transform(X_raw_canon.reshape(N, -1))
    )
    umap_sem_orig = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(
        StandardScaler().fit_transform(X_sem_orig.reshape(N, -1))
    )
    umap_sem_canon = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(
        StandardScaler().fit_transform(X_sem_canon.reshape(N, -1))
    )

    # Side bias measured on 2D direct UMAP & on mean-pooled representation
    mirror_ablation = {
        "Raw_OrigOrient_UMAP2D_SideAUC": eval_binary_linear_auc(umap_raw_orig, y_trips_side),
        "Raw_TripsCanon_UMAP2D_SideAUC": eval_binary_linear_auc(umap_raw_canon, y_trips_side),
        "Sem32d_OrigOrient_UMAP2D_SideAUC": eval_binary_linear_auc(umap_sem_orig, y_trips_side),
        "Sem32d_TripsCanon_UMAP2D_SideAUC": eval_binary_linear_auc(umap_sem_canon, y_trips_side),
        "Raw_OrigOrient_MeanPool_SideAUC": eval_binary_linear_auc(X_raw_orig.mean(axis=(1, 2)), y_trips_side),
        "Raw_TripsCanon_MeanPool_SideAUC": eval_binary_linear_auc(X_raw_canon.mean(axis=(1, 2)), y_trips_side),
        "Raw_OrigOrient_UMAP2D_SideFisher": fisher_ratio_2d(umap_raw_orig, y_trips_side),
        "Raw_TripsCanon_UMAP2D_SideFisher": fisher_ratio_2d(umap_raw_canon, y_trips_side),
        "Sem32d_TripsCanon_UMAP2D_SideFisher": fisher_ratio_2d(umap_sem_canon, y_trips_side),
    }
    for k, v in mirror_ablation.items():
        print(f"  {k:38s}: {v:.4f}")

    # Experiment B: 5-Task Leak-Free 5-Fold CV Benchmarks
    print("\n[4/6] Experiment B: 5-Task Leak-Free 5-Fold CV Benchmarks...")
    reps_clean = [
        ("Raw_OrigOrient", X_raw_orig),
        ("Raw_TripsCanon", X_raw_canon),
        ("Rule8ch_OrigOrient", X_rule_orig),
        ("Rule8ch_TripsCanon", X_rule_canon),
        ("Sem32d_OrigOrient", X_sem_orig),
        ("Sem32d_TripsCanon", X_sem_canon),
        ("OrigD512_OrigOrient", X_orig_orig),
        ("OrigD512_TripsCanon", X_orig_canon),
    ]
    tasks = [
        ("T1_Breakdown_vs_Normal", None, y_bd),
        ("T2_Productive_vs_Trap_Comp", idx_comp, y_prod_comp),
        ("T3_Coverage_Disguise", None, y_disg),
        ("T4_TripsStrong_vs_SoloX_Target", idx_side, y_strong_target),
        ("T5_2High_vs_1High_Shell", None, y_2high),
    ]

    cv_rows = []
    oof_bd_store = {}
    for rep_name, X_rep in reps_clean:
        for task_name, idxs, y_t in tasks:
            X_sub = X_rep if idxs is None else X_rep[idxs]
            res = tulca_cv5_benchmark(X_sub, y_t, core_max=4, seed=42)
            row = {
                "condition": "Clean",
                "representation": rep_name,
                "task": task_name,
                "n_total": res["n_total"],
                "n_pos": res["n_pos"],
                "roc_auc": round(res["roc_auc"], 4),
                "roc_auc_fold_std": round(res["roc_auc_fold_std"], 4),
                "pr_auc": round(res["pr_auc"], 4),
                "bal_acc": round(res["bal_acc"], 4),
                "cohens_d": round(res["cohens_d"], 4),
            }
            cv_rows.append(row)
            if task_name == "T1_Breakdown_vs_Normal":
                oof_bd_store[rep_name] = res
            print(f"  [Clean] {rep_name:20s} | {task_name:30s} | AUC={res['roc_auc']:.3f} PR={res['pr_auc']:.3f} d={res['cohens_d']:.2f}")
        gc.collect()

    # Robustness benchmarks (+3yd Shift, +3yd Shift+Jitter) on Trips-Left Canonical representations
    rob_specs = [
        ("Shift3yd", [
            ("Raw_TripsCanon", X_raw_shift),
            ("Rule8ch_TripsCanon", X_rule_shift),
            ("Sem32d_TripsCanon", X_sem_shift),
            ("OrigD512_TripsCanon", X_orig_shift),
        ]),
        ("ShiftJitter", [
            ("Raw_TripsCanon", X_raw_sj),
            ("Rule8ch_TripsCanon", X_rule_sj),
            ("Sem32d_TripsCanon", X_sem_sj),
            ("OrigD512_TripsCanon", X_orig_sj),
        ]),
    ]
    for cond_name, rlist in rob_specs:
        for rep_name, X_rep in rlist:
            for task_name, idxs, y_t in [tasks[0], tasks[2], tasks[4]]:  # Breakdown, Disguise, Shell
                res = tulca_cv5_benchmark(X_rep, y_t, core_max=4, seed=42)
                cv_rows.append({
                    "condition": cond_name,
                    "representation": rep_name,
                    "task": task_name,
                    "n_total": res["n_total"],
                    "n_pos": res["n_pos"],
                    "roc_auc": round(res["roc_auc"], 4),
                    "roc_auc_fold_std": round(res["roc_auc_fold_std"], 4),
                    "pr_auc": round(res["pr_auc"], 4),
                    "bal_acc": round(res["bal_acc"], 4),
                    "cohens_d": round(res["cohens_d"], 4),
                })
                print(f"  [{cond_name:11s}] {rep_name:20s} | {task_name:30s} | AUC={res['roc_auc']:.3f}")
        gc.collect()

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(RES_DIR / "trips3x1_cv_benchmarks.csv", index=False)

    # Experiment C: Post-TULCA Euclidean UMAP & C1..C4 Tactical Clusters
    print("\n[5/6] Experiment C: Post-TULCA Euclidean UMAP & C1..C4 Clusters...")
    cluster_rows = []
    umap_store = {}
    for rep_key, X_rep in [("OrigD512_TripsCanon", X_orig_canon), ("Sem32d_TripsCanon", X_sem_canon)]:
        X_std, _, _, _ = standardize_mode0_stats(X_rep)
        tm = fit_tulca_weighted(X_std, y_bd, w_tg=(0.0, 1.0), w_bg=(1.0, 0.0), w_bw=(1.0, 1.0), core_max=4)
        Z = tm.transform(np.asarray(X_std, dtype=np.float64)).reshape(N, -1)
        pts = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="euclidean", random_state=42).fit_transform(Z)
        pts = orient_and_norm_2d(pts, y_bd)

        km = KMeans(n_clusters=4, n_init=30, random_state=42).fit(pts)
        raw_c = km.labels_
        # Order C1..C4 by ascending Breakdown rate
        order = sorted(range(4), key=lambda c: float(y_bd[raw_c == c].mean()))
        remap = {old_c: new_i for new_i, old_c in enumerate(order)}
        c_ids = np.array([remap[int(c)] for c in raw_c], dtype=int)  # 0..3 -> C1..C4

        umap_store[rep_key] = {"pts": pts, "c_ids": c_ids, "bd_fisher": fisher_ratio_2d(pts, y_bd), "side_auc": eval_binary_linear_auc(pts, y_trips_side)}
        print(f"  [{rep_key}] Post-TULCA UMAP BD Fisher={umap_store[rep_key]['bd_fisher']:.3f} | Side Bias AUC={umap_store[rep_key]['side_auc']:.3f}")

        for ci in range(4):
            m = c_ids == ci
            sub = df.loc[m]
            pr_sub = sub["pass_result"].astype(str).values
            epa_sub = sub["epa"].astype(float).values
            n_c = int(m.sum())
            bd_r = float(sub["is_breakdown"].mean())
            comp_r = float((pr_sub == "C").mean())
            prod_r = float(((pr_sub == "C") & (epa_sub > 0)).mean())
            trap_r = float(((pr_sub == "C") & (epa_sub <= 0)).mean())
            incomp_r = float((pr_sub != "C").mean())
            # Within-cluster BD vs Normal Cohen's d on air_yards and sep_throw_yd
            d_sep = cohens_d_binary(sub["sep_throw_yd"].fillna(0).values, sub["is_breakdown"].values) if sub["is_breakdown"].sum() >= 3 and (sub["is_breakdown"] == 0).sum() >= 3 else 0.0
            d_air = cohens_d_binary(sub["air_yards"].fillna(0).values, sub["is_breakdown"].values) if sub["is_breakdown"].sum() >= 3 and (sub["is_breakdown"] == 0).sum() >= 3 else 0.0
            cluster_rows.append({
                "model": rep_key,
                "cluster": f"C{ci+1}",
                "n_plays": n_c,
                "share_pct": round(100.0 * n_c / N, 2),
                "bd_rate_pct": round(100.0 * bd_r, 2),
                "comp_rate_pct": round(100.0 * comp_r, 2),
                "prod_comp_pct": round(100.0 * prod_r, 2),
                "trap_comp_pct": round(100.0 * trap_r, 2),
                "incomp_int_pct": round(100.0 * incomp_r, 2),
                "mean_epa": round(float(epa_sub.mean()), 4),
                "trips_strong_tgt_pct": round(100.0 * (sub["target_side"] == "Trips_Strong").mean(), 2),
                "solo_x_tgt_pct": round(100.0 * (sub["target_side"] == "Backside_SoloX").mean(), 2),
                "backfield_tgt_pct": round(100.0 * (sub["target_side"] == "Backfield").mean(), 2),
                "disguise_pct": round(100.0 * sub["is_disguised"].mean(), 2),
                "two_high_pct": round(100.0 * (sub["shell_2"] == "2-High").mean(), 2),
                "mean_air_yards": round(float(sub["air_yards"].mean()), 2),
                "mean_ttt_s": round(float(sub["time_to_throw_s"].mean()), 2),
                "mean_vlev_yd": round(float(sub["vlev_throw_yd"].mean()), 2),
                "mean_sep_throw_yd": round(float(sub["sep_throw_yd"].mean()), 2),
                "mean_db_closing_yd": round(float(sub["db_closing_yd"].mean()), 2),
                "mean_lane_clear_yd": round(float(sub["lane_clear_throw_yd"].mean()), 2),
                "within_d_sep_throw": round(d_sep, 3),
                "within_d_air_yards": round(d_air, 3),
            })

    df_clusters = pd.DataFrame(cluster_rows)
    df_clusters.to_csv(RES_DIR / "trips3x1_clusters_c1_c4_summary.csv", index=False)

    # Experiment D: Route Concept x Defense Shell & Coverage Disguise & Strong vs Solo-X
    rxd_rows = []
    def summarize_slice(sub: pd.DataFrame, group_type: str, row_key: str, col_key: str) -> Dict:
        pr_s = sub["pass_result"].astype(str).values
        ep_s = sub["epa"].astype(float).values
        m_ts = sub["target_side"].values == "Trips_Strong"
        m_sx = sub["target_side"].values == "Backside_SoloX"
        return {
            "group_type": group_type,
            "route_family_id": row_key,
            "defense_key": col_key,
            "n_plays": int(len(sub)),
            "bd_rate_pct": round(100.0 * float(sub["is_breakdown"].mean()), 2),
            "comp_rate_pct": round(100.0 * float((pr_s == "C").mean()), 2),
            "trap_comp_pct": round(100.0 * float(((pr_s == "C") & (ep_s <= 0)).mean()), 2),
            "mean_epa": round(float(ep_s.mean()), 4),
            "trips_strong_tgt_pct": round(100.0 * float(m_ts.mean()), 2),
            "solo_x_tgt_pct": round(100.0 * float(m_sx.mean()), 2),
            "trips_strong_epa": round(float(ep_s[m_ts].mean()), 4) if m_ts.sum() > 0 else np.nan,
            "solo_x_epa": round(float(ep_s[m_sx].mean()), 4) if m_sx.sum() > 0 else np.nan,
            "mean_air_yards": round(float(sub["air_yards"].mean()), 2),
            "mean_sep_throw_yd": round(float(sub["sep_throw_yd"].mean()), 2),
        }

    for rc in CORE_ROUTE_IDS:
        for sh in SHELL_ORDER:
            sub = df[(df["route_family_id"] == rc) & (df["def_shell"] == sh)]
            if len(sub) > 0:
                rxd_rows.append(summarize_slice(sub, "Route_x_Shell", rc, sh))
        for dk in DISGUISE_ORDER:
            sub = df[(df["route_family_id"] == rc) & (df["disguise_key"] == dk)]
            if len(sub) > 0:
                rxd_rows.append(summarize_slice(sub, "Route_x_Disguise", rc, dk))
        sub_rc = df[df["route_family_id"] == rc]
        rxd_rows.append(summarize_slice(sub_rc, "Route_Overall", rc, "ALL"))

    for sh in SHELL_ORDER:
        rxd_rows.append(summarize_slice(df[df["def_shell"] == sh], "Shell_Overall", "ALL", sh))
    for dk in DISGUISE_ORDER:
        rxd_rows.append(summarize_slice(df[df["disguise_key"] == dk], "Disguise_Overall", "ALL", dk))
    for ts in ["Trips_Strong", "Backside_SoloX", "Backfield"]:
        rxd_rows.append(summarize_slice(df[df["target_side"] == ts], "TargetSide_Overall", "ALL", ts))

    df_rxd = pd.DataFrame(rxd_rows)
    df_rxd.to_csv(RES_DIR / "trips3x1_route_x_shell_and_disguise.csv", index=False)

    # Experiment E: Exact Multilinear (<1e-12) Spatio-Temporal Attribution (13 Causal Players x 16 Phases)
    print("\n[6/6] Experiment E: Exact Multilinear 13x16 Spatio-Temporal Attribution...")
    attr_sem = compute_exact_st_attribution_cv(X_sem_canon[:, 1:, :, :], y_bd, core_max=4, seed=42)
    print(
        f"  [Sem32d 13x16 Trips-Canon] AUC={attr_sem['roc_auc']:.4f} | "
        f"PR={attr_sem['pr_auc']:.4f} | max_cons_err={attr_sem['max_conservation_err']:.2e}"
    )

    # Also cross-check Orig D=512 13x16 CV AUC & conservation error
    attr_orig = compute_exact_st_attribution_cv(X_orig_canon[:, 1:, :, :], y_bd, core_max=4, seed=42)
    print(
        f"  [OrigD512 13x16 Trips-Canon] AUC={attr_orig['roc_auc']:.4f} | "
        f"PR={attr_orig['pr_auc']:.4f} | max_cons_err={attr_orig['max_conservation_err']:.2e}"
    )

    S_sem = attr_sem["S_oof"]   # (1143, 13, 16)
    S_orig = attr_orig["S_oof"] # (1143, 13, 16)

    # Build role x time attribution CSV across Overall, RC1..RC6, TargetSide
    attr_rows = []
    subsets = [("OVERALL_3x1", np.ones(N, dtype=bool))]
    for rc in CORE_ROUTE_IDS:
        subsets.append((rc, df["route_family_id"].values == rc))
    for ts in ["Trips_Strong", "Backside_SoloX", "Backfield"]:
        subsets.append((f"TARGET_{ts}", df["target_side"].values == ts))

    for sub_name, smask in subsets:
        y_s = y_bd[smask]
        if y_s.sum() < 5 or (y_s == 0).sum() < 5:
            continue
        for model_name, S_mat in [("Sem32d_TripsCanon", S_sem), ("OrigD512_TripsCanon", S_orig)]:
            S_bd = S_mat[smask & (y_bd == 1)]
            S_no = S_mat[smask & (y_bd == 0)]
            delta = S_bd.mean(axis=0) - S_no.mean(axis=0)  # (13, 16)
            for vi, role_lbl in enumerate(NODE_ROLES_13_CAUSAL):
                for ti in range(16):
                    attr_rows.append({
                        "model": model_name,
                        "subset": sub_name,
                        "n_bd": int(len(S_bd)),
                        "n_normal": int(len(S_no)),
                        "causal_node_idx": vi + 1,
                        "trips_role": role_lbl,
                        "phase_idx": ti,
                        "frame_start": ti * 4,
                        "frame_end": ti * 4 + 3,
                        "mean_bd": round(float(S_bd[:, vi, ti].mean()), 6),
                        "mean_normal": round(float(S_no[:, vi, ti].mean()), 6),
                        "delta_s_bd_minus_normal": round(float(delta[vi, ti]), 6),
                    })
    df_attr = pd.DataFrame(attr_rows)
    df_attr.to_csv(RES_DIR / "trips3x1_trips_role_time_attribution.csv", index=False)

    # Save exact NPZ of play-level 13x16 attribution tensors
    np.savez_compressed(
        RES_DIR / "trips3x1_play_st_attribution.npz",
        game_ids=df["gameId"].values,
        play_ids=df["playId"].values,
        y_bd=y_bd,
        S_sem_13x16=S_sem.astype(np.float32),
        S_orig_13x16=S_orig.astype(np.float32),
        node_roles_13=np.array(NODE_ROLES_13_CAUSAL),
        oof_prob_sem=attr_sem["oof_prob"].astype(np.float32),
        oof_score_sem=attr_sem["oof_score"].astype(np.float32),
        oof_prob_orig=attr_orig["oof_prob"].astype(np.float32),
        oof_score_orig=attr_orig["oof_score"].astype(np.float32),
    )

    # Save play-level embeddings, C1..C4 clusters, OOF BD score, and top decisive (role, phase)
    top_flat_sem = np.argmax(np.abs(S_sem.reshape(N, -1)), axis=1)
    top_v_sem = top_flat_sem // 16
    top_t_sem = top_flat_sem % 16
    top_val_sem = S_sem[np.arange(N), top_v_sem, top_t_sem]

    top_flat_orig = np.argmax(np.abs(S_orig.reshape(N, -1)), axis=1)
    top_v_orig = top_flat_orig // 16
    top_t_orig = top_flat_orig % 16
    top_val_orig = S_orig[np.arange(N), top_v_orig, top_t_orig]

    df_emb = pd.DataFrame({
        "trips_idx": df["trips_idx"].values,
        "gameId": df["gameId"].values,
        "playId": df["playId"].values,
        "trips_side": df["trips_side"].values,
        "route_family_id": df["route_family_id"].values,
        "def_shell": df["def_shell"].values,
        "disguise_key": df["disguise_key"].values,
        "target_side": df["target_side"].values,
        "target_trips_role": df["target_trips_role"].values,
        "pass_result": df["pass_result"].values,
        "yards": df["yards"].values,
        "epa": df["epa"].values,
        "is_breakdown": y_bd,
        "is_trap_comp": df["is_trap_comp"].values,
        "raw_orig_umap_x": np.round(umap_raw_orig[:, 0], 5),
        "raw_orig_umap_y": np.round(umap_raw_orig[:, 1], 5),
        "raw_canon_umap_x": np.round(umap_raw_canon[:, 0], 5),
        "raw_canon_umap_y": np.round(umap_raw_canon[:, 1], 5),
        "sem_orig_umap_x": np.round(umap_sem_orig[:, 0], 5),
        "sem_orig_umap_y": np.round(umap_sem_orig[:, 1], 5),
        "sem_canon_umap_x": np.round(umap_sem_canon[:, 0], 5),
        "sem_canon_umap_y": np.round(umap_sem_canon[:, 1], 5),
        "orig_tulca_umap_x": np.round(umap_store["OrigD512_TripsCanon"]["pts"][:, 0], 5),
        "orig_tulca_umap_y": np.round(umap_store["OrigD512_TripsCanon"]["pts"][:, 1], 5),
        "orig_tulca_cluster": [f"C{c+1}" for c in umap_store["OrigD512_TripsCanon"]["c_ids"]],
        "sem_tulca_umap_x": np.round(umap_store["Sem32d_TripsCanon"]["pts"][:, 0], 5),
        "sem_tulca_umap_y": np.round(umap_store["Sem32d_TripsCanon"]["pts"][:, 1], 5),
        "sem_tulca_cluster": [f"C{c+1}" for c in umap_store["Sem32d_TripsCanon"]["c_ids"]],
        "oof_bd_prob_sem": np.round(attr_sem["oof_prob"], 5),
        "oof_bd_score_sem": np.round(attr_sem["oof_score"], 5),
        "oof_bd_prob_orig": np.round(attr_orig["oof_prob"], 5),
        "oof_bd_score_orig": np.round(attr_orig["oof_score"], 5),
        "top_role_sem": [NODE_ROLES_13_CAUSAL[v] for v in top_v_sem],
        "top_phase_sem": top_t_sem,
        "top_contrib_sem": np.round(top_val_sem, 5),
        "top_role_orig": [NODE_ROLES_13_CAUSAL[v] for v in top_v_orig],
        "top_phase_orig": top_t_orig,
        "top_contrib_orig": np.round(top_val_orig, 5),
    })
    df_emb.to_csv(RES_DIR / "trips3x1_play_embeddings_and_clusters.csv", index=False)

    # Top overall player attribution summary
    delta_sem_all = S_sem[y_bd == 1].mean(axis=0) - S_sem[y_bd == 0].mean(axis=0)
    delta_orig_all = S_orig[y_bd == 1].mean(axis=0) - S_orig[y_bd == 0].mean(axis=0)
    player_shares_sem = {}
    player_shares_orig = {}
    tot_sem = float(np.abs(delta_sem_all).sum() + 1e-12)
    tot_orig = float(np.abs(delta_orig_all).sum() + 1e-12)
    for vi, rname in enumerate(NODE_ROLES_13_CAUSAL):
        player_shares_sem[rname] = round(100.0 * float(np.abs(delta_sem_all[vi]).sum()) / tot_sem, 2)
        player_shares_orig[rname] = round(100.0 * float(np.abs(delta_orig_all[vi]).sum()) / tot_orig, 2)

    master_report = {
        "cohort": "3x1_Trips_ONLY",
        "n_plays": N,
        "n_breakdown": int(y_bd.sum()),
        "breakdown_rate_pct": round(100.0 * float(y_bd.mean()), 2),
        "trips_left_count": int((y_trips_side == 0).sum()),
        "trips_right_mirrored_count": int((y_trips_side == 1).sum()),
        "median_throw_frame": float(np.median(df["t_throw_idx"].values)),
        "median_throw_phase": float(np.median(df["t_throw_idx"].values) / 4.0),
        "training_logs": train_logs,
        "mirror_ablation": {k: round(float(v), 5) for k, v in mirror_ablation.items()},
        "post_tulca_umap_metrics": {
            k: {"bd_fisher": round(v["bd_fisher"], 4), "side_auc": round(v["side_auc"], 4)}
            for k, v in umap_store.items()
        },
        "attribution_13x16_summary": {
            "Sem32d_TripsCanon": {
                "roc_auc": round(attr_sem["roc_auc"], 4),
                "pr_auc": round(attr_sem["pr_auc"], 4),
                "max_conservation_err": attr_sem["max_conservation_err"],
                "player_abs_share_pct": player_shares_sem,
            },
            "OrigD512_TripsCanon": {
                "roc_auc": round(attr_orig["roc_auc"], 4),
                "pr_auc": round(attr_orig["pr_auc"], 4),
                "max_conservation_err": attr_orig["max_conservation_err"],
                "player_abs_share_pct": player_shares_orig,
            },
        },
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    with open(RES_DIR / "trips3x1_master_report.json", "w") as f:
        json.dump(master_report, f, indent=2)

    print(f"\nDONE! Saved all results in {RES_DIR} in {time.time() - t_start:.1f}s.")
    print("Top Sem32d player attribution shares (%):", sorted(player_shares_sem.items(), key=lambda x: -x[1])[:6])
    print("Top OrigD512 player attribution shares (%):", sorted(player_shares_orig.items(), key=lambda x: -x[1])[:6])


if __name__ == "__main__":
    main()
