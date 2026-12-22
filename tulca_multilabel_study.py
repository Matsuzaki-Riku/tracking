"""
Multi-Labeling & Multi-Class Comparative Benchmark for 4th-Order TULCA
(`tulca_multilabel_study.py`).

Tests 16 distinct comparative labeling schemes (12 binary K=2 + 4 multi-class K=3,4)
on top of FROZEN self-supervised SA-TDGFormer 4D tensors (zero SSL retraining),
comparing:
  - Raw (x,y,s) + 4D TULCA
  - Rule Tactical + 4D TULCA
  - Proposed Semantic SA-TDGFormer + 4D TULCA

Parts:
  1. 12 Binary (K=2) labeling schemes on No-Blitz Full-14 (N=2,492)
  2. 4 Multi-Class (K=3,4) labeling schemes on No-Blitz Full-14 (N=2,492)
  3. 6 Shortcut-Free tasks on Strict 11p x 4-2-5 Nickel (N=1,602) using
     Pre-Throw-14 (before QB release!) and No-Ball-13 (ball removed!)
  4. Dynamic TULCA Mode-Weight Shift (M_pos, M_time) on the same frozen SSL tensor

Outputs in `outputs/tulca_multilabel_study/`:
  - `1_binary_12labels_benchmark.png`
  - `2_multiclass_tulca_2d_gallery.png`
  - `3_tulca_label_driven_attention_shift.png`
  - `tulca_multilabel_report.json`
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from noblitz_comprehensive_experiments import prepare_graph_tensors
from tulca_analysis import compute_fisher_ratio_2d, standardize_mode0


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/tulca_multilabel_study"


def compute_multiclass_fisher_2d(pts: np.ndarray, y: np.ndarray) -> float:
    """Multivariate between-over-within scatter ratio tr(S_B) / tr(S_W) for K >= 2 classes."""
    classes = np.unique(y)
    if len(classes) == 2:
        return float(compute_fisher_ratio_2d(pts, (y == classes[1]).astype(int)))
    mu = pts.mean(axis=0)
    sb = 0.0
    sw = 0.0
    n = float(len(y))
    for c in classes:
        pc = pts[y == c]
        if len(pc) == 0:
            continue
        w = len(pc) / n
        diff = pc.mean(axis=0) - mu
        sb += w * float(np.sum(diff ** 2))
        sw += w * float(np.var(pc, axis=0).sum())
    return sb / (sw + 1e-9)


def fit_tulca(X_tr: np.ndarray, y_tr: np.ndarray, core_max: int = 4) -> TULCA:
    K = int(len(np.unique(y_tr)))
    eff_cs = np.array([min(core_max, s) for s in X_tr.shape[1:]], dtype=int)
    gb = 0.30 * (X_tr.size / max(X_tr.shape[1:]))
    ga = 1e-3 * gb
    tm = TULCA(
        n_components=eff_cs,
        w_tg=np.zeros(K, dtype=np.float64),
        w_bg=np.ones(K, dtype=np.float64),
        w_bw=np.ones(K, dtype=np.float64),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    tm.fit(X_tr, y_tr)
    return tm


def eval_tulca_cv5(X: np.ndarray, y: np.ndarray, core_max: int = 4, seed: int = 42) -> Dict[str, float]:
    """Strict 5-Fold out-of-sample evaluation for both binary (K=2) and multi-class (K>=3) TULCA."""
    classes = np.unique(y)
    K = len(classes)
    # Remap labels to 0..K-1 cleanly
    remap = {c: i for i, c in enumerate(classes)}
    y_m = np.array([remap[v] for v in y], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rocs, prs, f1s, fishers = [], [], [], []
    for tr, te in skf.split(np.zeros(len(y_m)), y_m):
        X_tr, X_te, _ = standardize_mode0(X[tr], X[te])
        tm = fit_tulca(X_tr, y_m[tr], core_max=core_max)
        Z_tr = tm.transform(X_tr)
        Z_te = tm.transform(X_te)
        F_tr = tl.unfold(Z_tr, 0)
        F_te = tl.unfold(Z_te, 0)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(F_tr, y_m[tr])
        probs = clf.predict_proba(F_te)
        preds = clf.predict(F_te)

        if K == 2:
            rocs.append(float(roc_auc_score(y_m[te], probs[:, 1])))
            prs.append(float(average_precision_score(y_m[te], probs[:, 1])))
            f1s.append(float(f1_score(y_m[te], preds, average="binary")))
        else:
            rocs.append(float(roc_auc_score(y_m[te], probs, multi_class="ovr", average="macro")))
            f1s.append(float(f1_score(y_m[te], preds, average="macro")))

        pca2 = PCA(n_components=2, random_state=seed).fit(F_tr)
        pts_te = pca2.transform(F_te)
        fishers.append(compute_multiclass_fisher_2d(pts_te, y_m[te]))

    out = {
        "n_samples": int(len(y_m)),
        "num_classes": int(K),
        "cv5_roc_auc": round(float(np.mean(rocs)), 4),
        "cv5_roc_std": round(float(np.std(rocs)), 4),
        "cv5_f1": round(float(np.mean(f1s)), 4),
        "cv5_unseen_2d_fisher": round(float(np.mean(fishers)), 4),
    }
    if K == 2:
        out["cv5_pr_auc"] = round(float(np.mean(prs)), 4)
    return out


def build_metadata_df(gids: np.ndarray, pids: np.ndarray) -> pd.DataFrame:
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv", usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])
    pbp = pd.read_csv(
        BASE_DIR / "data/nflverse_pbp_2018.csv.gz",
        usecols=[
            "old_game_id", "play_id", "air_yards", "yards_after_catch",
            "cpoe", "pass_location", "pass_length", "first_down_pass", "success",
        ],
        low_memory=False,
    )
    pbp["old_game_id"] = pd.to_numeric(pbp["old_game_id"], errors="coerce")
    pbp["play_id"] = pd.to_numeric(pbp["play_id"], errors="coerce")

    arch_df = pd.read_csv(BASE_DIR / "outputs/developing_pass/team_profiles/defense_25teams_profile.csv")[
        ["team", "tactical_archetype"]
    ]

    meta = (
        pd.DataFrame({"gameId": gids.astype(np.int64), "playId": pids.astype(np.int64)})
        .merge(plays_df, on=["gameId", "playId"], how="left")
        .merge(games_df, on="gameId", how="left")
        .merge(pbp, left_on=["gameId", "playId"], right_on=["old_game_id", "play_id"], how="left")
    )
    meta["offTeam"] = meta["possessionTeam"].fillna("UNK").astype(str)
    meta["defTeam"] = np.where(
        meta["possessionTeam"] == meta["homeTeamAbbr"],
        meta["visitorTeamAbbr"],
        meta["homeTeamAbbr"],
    ).astype(str)
    meta = meta.merge(arch_df, left_on="defTeam", right_on="team", how="left")
    meta["epa"] = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0)
    meta["playResult"] = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0)
    meta["yardsToGo"] = pd.to_numeric(meta["yardsToGo"], errors="coerce").fillna(10.0)
    meta["down"] = pd.to_numeric(meta["down"], errors="coerce").fillna(0).astype(int)
    meta["is_bd"] = ((meta["epa"] >= 1.5) | (meta["playResult"] >= 20.0)).astype(int)
    return meta


def make_label_specs(meta: pd.DataFrame) -> Tuple[List[Tuple[str, str, np.ndarray, np.ndarray]], List[Tuple[str, str, np.ndarray, np.ndarray, List[str]]]]:
    n = len(meta)
    idx_all = np.arange(n)

    # 12 Binary (K=2) schemes
    bin_specs: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
    bin_specs.append(("L01_Breakdown_Default", "Breakdown\n(EPA≥1.5|20+)", idx_all, meta["is_bd"].to_numpy(dtype=np.int64)))
    bin_specs.append(("L02_Play_Success_EPA0", "Play Success\n(EPA > 0)", idx_all, (meta["epa"] > 0).to_numpy(dtype=np.int64)))
    bin_specs.append(("L03_First_Down_Converted", "1st Down\nConverted", idx_all, (meta["playResult"] >= meta["yardsToGo"]).to_numpy(dtype=np.int64)))
    bin_specs.append(("L04_Explosive_20yd", "Explosive\n(20+ Yards)", idx_all, (meta["playResult"] >= 20.0).to_numpy(dtype=np.int64)))
    bin_specs.append(("L05_Pass_Completion", "Completion\n(Catch vs Inc)", idx_all, (meta["passResult"] == "C").to_numpy(dtype=np.int64)))
    bin_specs.append(("L06_Interception_Takeaway", "Interception\n(Takeaway)", idx_all, (meta["passResult"] == "IN").to_numpy(dtype=np.int64)))

    m_yac = (meta["passResult"] == "C") & (meta["air_yards"] <= 15.0) & ((meta["yards_after_catch"] >= 7.0) | (meta["yards_after_catch"] <= 3.0))
    idx_yac = np.flatnonzero(m_yac.to_numpy())
    bin_specs.append(("L07_Future_YAC_Explosion", "Future YAC\n(7+ vs ≤3yd)", idx_yac, (meta.loc[idx_yac, "yards_after_catch"] >= 7.0).to_numpy(dtype=np.int64)))

    m_len = meta["pass_length"].isin(["deep", "short"])
    idx_len = np.flatnonzero(m_len.to_numpy())
    bin_specs.append(("L08_Deep_vs_Short_Route", "Deep vs Short\n(Air ≥15yd)", idx_len, (meta.loc[idx_len, "pass_length"] == "deep").to_numpy(dtype=np.int64)))

    m_loc = meta["pass_location"].isin(["left", "middle", "right"])
    idx_loc = np.flatnonzero(m_loc.to_numpy())
    bin_specs.append(("L09_Middle_Seam_vs_Outside", "Middle Seam\nvs Outside", idx_loc, (meta.loc[idx_loc, "pass_location"] == "middle").to_numpy(dtype=np.int64)))

    m_cpoe = meta["cpoe"].notna()
    idx_cpoe = np.flatnonzero(m_cpoe.to_numpy())
    bin_specs.append(("L10_CPOE_Positive_Window", "CPOE > 0\n(Tough Catch)", idx_cpoe, (meta.loc[idx_cpoe, "cpoe"] > 0).to_numpy(dtype=np.int64)))

    m_mz = meta["defTeam"].isin(["NE", "DEN", "KC", "IND", "LAC", "PHI"])
    idx_mz = np.flatnonzero(m_mz.to_numpy())
    bin_specs.append(("L11_PressMan_vs_SoftZone", "Press-Man vs\nSoft-Zone", idx_mz, meta.loc[idx_mz, "defTeam"].isin(["NE", "DEN", "KC"]).to_numpy(dtype=np.int64)))

    m_3rd = meta["down"] == 3
    idx_3rd = np.flatnonzero(m_3rd.to_numpy())
    bin_specs.append(("L12_3rdDown_Conversion", "3rd Down\nConv vs Stop", idx_3rd, (meta.loc[idx_3rd, "playResult"] >= meta.loc[idx_3rd, "yardsToGo"]).to_numpy(dtype=np.int64)))

    # 4 Multi-Class (K=3,4) schemes
    mc_specs: List[Tuple[str, str, np.ndarray, np.ndarray, List[str]]] = []

    y_m1 = np.zeros(n, dtype=np.int64)
    y_m1[(meta["passResult"] == "C") & (meta["is_bd"] == 0)] = 1
    y_m1[meta["is_bd"] == 1] = 2
    mc_specs.append(("M01_3Class_Outcome_Severity", "M01: 3-Class Outcome\nSeverity", idx_all, y_m1, ["Inc / INT", "Contained Catch", "Breakdown"]))

    loc_map = {"left": 0, "middle": 1, "right": 2}
    y_m2 = meta.loc[idx_loc, "pass_location"].map(loc_map).to_numpy(dtype=np.int64)
    mc_specs.append(("M02_3Class_Target_Direction", "M02: 3-Class Pass\nDirection", idx_loc, y_m2, ["Left", "Middle", "Right"]))

    arch_map = {
        "Press-Man / Heavy Blitz": 0,
        "Balanced Match-Zone / Cover-3": 1,
        "Deep Soft-Zone / Dime Shell": 2,
    }
    m_arch = meta["tactical_archetype"].isin(arch_map.keys())
    idx_arch = np.flatnonzero(m_arch.to_numpy())
    y_m3 = meta.loc[idx_arch, "tactical_archetype"].map(arch_map).to_numpy(dtype=np.int64)
    mc_specs.append(("M03_3Class_Defense_Archetype", "M03: 3-Class Defense\nArchetype", idx_arch, y_m3, ["Press-Man/Blitz", "Balanced Cover-3", "Soft-Zone/Dime"]))

    y_m4 = np.zeros(len(idx_len), dtype=np.int64)
    sub_len = meta.loc[idx_len]
    is_deep = (sub_len["pass_length"] == "deep").to_numpy()
    is_suc = (sub_len["epa"] > 0).to_numpy()
    y_m4[(~is_deep) & (~is_suc)] = 0
    y_m4[(~is_deep) & (is_suc)] = 1
    y_m4[(is_deep) & (~is_suc)] = 2
    y_m4[(is_deep) & (is_suc)] = 3
    mc_specs.append(("M04_4Class_Depth_x_Success", "M04: 4-Class Depth\n× Success", idx_len, y_m4, ["Short Stop", "Short Success", "Deep Stop", "Deep Big Play"]))

    return bin_specs, mc_specs


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # =========================================================================
    # LOAD NO-BLITZ FULL-14 (N = 2,492)
    # =========================================================================
    print("[1/4] Loading No-Blitz Full-14 tensors & building 16 comparative labels...")
    b_nb = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz", "full_14")
    sem_nb = np.load(BASE_DIR / "outputs/noblitz_suite/full_14/semantic_4d_tensor.npz")
    assert np.array_equal(b_nb["game_ids"].astype(np.int64), sem_nb["game_ids"].astype(np.int64))
    X_raw_nb = np.transpose(b_nb["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_nb = np.transpose(b_nb["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_sem_nb = sem_nb["X_semantic"].astype(np.float32)
    node_names = list(b_nb["node_names"])
    meta_nb = build_metadata_df(b_nb["game_ids"], b_nb["play_ids"])

    bin_specs, mc_specs = make_label_specs(meta_nb)
    for key, _, idxs, y in bin_specs:
        vals, cnts = np.unique(y, return_counts=True)
        print(f"  {key:28s}: N={len(idxs):4d} classes={dict(zip(vals.tolist(), cnts.tolist()))}")
        assert cnts.min() >= 25, f"Too few samples in {key}: {cnts}"
    for key, _, idxs, y, _ in mc_specs:
        vals, cnts = np.unique(y, return_counts=True)
        print(f"  {key:28s}: N={len(idxs):4d} classes={dict(zip(vals.tolist(), cnts.tolist()))}")
        assert cnts.min() >= 25, f"Too few samples in {key}: {cnts}"

    report: Dict = {"binary_12_noblitz": {}, "multiclass_4_noblitz": {}, "strict_11p_shortcut_free_6": {}, "mode_attention_shifts": {}}

    # =========================================================================
    # PART 1: 12 BINARY LABELING SCHEMES
    # =========================================================================
    print("\n[2/4] Running 12 binary (K=2) labeling schemes (5-Fold CV)...")
    for key, short_lbl, idxs, y in bin_specs:
        res_raw = eval_tulca_cv5(X_raw_nb[idxs], y, core_max=4)
        res_rule = eval_tulca_cv5(X_rule_nb[idxs], y, core_max=4)
        res_sem = eval_tulca_cv5(X_sem_nb[idxs], y, core_max=4)
        report["binary_12_noblitz"][key] = {
            "label": short_lbl.replace("\n", " "),
            "n_samples": int(len(idxs)),
            "n_pos": int((y == 1).sum()),
            "Raw_TULCA": res_raw,
            "Rule_TULCA": res_rule,
            "Semantic_AI_TULCA": res_sem,
        }
        ratio_f = res_sem["cv5_unseen_2d_fisher"] / max(res_raw["cv5_unseen_2d_fisher"], 1e-6)
        print(
            f"  {key:28s}: ROC Raw={res_raw['cv5_roc_auc']:.3f} Rule={res_rule['cv5_roc_auc']:.3f} Sem={res_sem['cv5_roc_auc']:.3f} | "
            f"Fisher Raw={res_raw['cv5_unseen_2d_fisher']:.3f} Sem={res_sem['cv5_unseen_2d_fisher']:.3f} ({ratio_f:.2f}x)"
        )

    # =========================================================================
    # PART 2: 4 MULTI-CLASS (K=3,4) LABELING SCHEMES + 2D PROJECTIONS
    # =========================================================================
    print("\n[3/4] Running 4 multi-class (K=3,4) labeling schemes (5-Fold CV + 2D gallery)...")
    mc_vis_cache = []
    for key, title, idxs, y, class_names in mc_specs:
        res_raw = eval_tulca_cv5(X_raw_nb[idxs], y, core_max=4)
        res_rule = eval_tulca_cv5(X_rule_nb[idxs], y, core_max=4)
        res_sem = eval_tulca_cv5(X_sem_nb[idxs], y, core_max=4)
        report["multiclass_4_noblitz"][key] = {
            "label": title.replace("\n", " "),
            "class_names": class_names,
            "Raw_TULCA": res_raw,
            "Rule_TULCA": res_rule,
            "Semantic_AI_TULCA": res_sem,
        }
        print(
            f"  {key:28s}: MacroROC Raw={res_raw['cv5_roc_auc']:.3f} Rule={res_rule['cv5_roc_auc']:.3f} Sem={res_sem['cv5_roc_auc']:.3f} | "
            f"Fisher Raw={res_raw['cv5_unseen_2d_fisher']:.3f} Sem={res_sem['cv5_unseen_2d_fisher']:.3f}"
        )

        # Full-fit 2D projections for visual gallery
        Xr_s, _ = standardize_mode0(X_raw_nb[idxs])
        Xs_s, _ = standardize_mode0(X_sem_nb[idxs])
        Zr = fit_tulca(Xr_s, y, core_max=4).transform(Xr_s)
        Zs = fit_tulca(Xs_s, y, core_max=4).transform(Xs_s)
        Fr = StandardScaler().fit_transform(tl.unfold(Zr, 0).astype(np.float32))
        Fs = StandardScaler().fit_transform(tl.unfold(Zs, 0).astype(np.float32))

        pts_raw_pca = PCA(n_components=2, random_state=42).fit_transform(Fr)
        pts_sem_pca = PCA(n_components=2, random_state=42).fit_transform(Fs)
        pts_sem_tsne = TSNE(
            n_components=2, perplexity=35.0, init="pca", learning_rate="auto",
            metric="euclidean", random_state=42, n_jobs=-1,
        ).fit_transform(Fs)
        mc_vis_cache.append((key, title, y, class_names, pts_raw_pca, pts_sem_pca, pts_sem_tsne, res_raw, res_sem))

    # =========================================================================
    # PART 3: SHORTCUT-FREE STRICT 11p x 4-2-5 NICKEL (PRE-THROW-14 & NO-BALL-13)
    # =========================================================================
    print("\n[4/4] Running 6 shortcut-free tasks on Strict 11p-Nickel (Pre-Throw-14 & No-Ball-13)...")
    b_pre = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_11p_nickel_prethrow.npz", "prethrow_14")
    sem_pre = np.load(BASE_DIR / "outputs/strict_11p_nickel/strict_prethrow_14/semantic_4d_tensor.npz")
    assert np.array_equal(b_pre["game_ids"].astype(np.int64), sem_pre["game_ids"].astype(np.int64))
    X_raw_pre = np.transpose(b_pre["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_pre = np.transpose(b_pre["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_sem_pre = sem_pre["X_semantic"].astype(np.float32)

    b_nb13 = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_11p_nickel_arrived.npz", "players_only_13")
    sem_nb13 = np.load(BASE_DIR / "outputs/strict_11p_nickel/strict_noball_13/semantic_4d_tensor.npz")
    assert np.array_equal(b_nb13["game_ids"].astype(np.int64), sem_nb13["game_ids"].astype(np.int64))
    X_raw_nb13 = np.transpose(b_nb13["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_rule_nb13 = np.transpose(b_nb13["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_sem_nb13 = sem_nb13["X_semantic"].astype(np.float32)

    meta_11p = build_metadata_df(b_pre["game_ids"], b_pre["play_ids"])
    b11_specs, m11_specs = make_label_specs(meta_11p)
    b11_map = {k: (idxs, y) for k, _, idxs, y in b11_specs}
    m11_map = {k: (idxs, y) for k, _, idxs, y, _ in m11_specs}

    sf_tasks = [
        ("PreThrow_Breakdown", "Pre-Throw\nBreakdown", X_raw_pre, X_rule_pre, X_sem_pre, *b11_map["L01_Breakdown_Default"]),
        ("PreThrow_DeepRoute", "Pre-Throw\nDeep vs Short", X_raw_pre, X_rule_pre, X_sem_pre, *b11_map["L08_Deep_vs_Short_Route"]),
        ("PreThrow_MiddleSeam", "Pre-Throw\nMiddle vs Out", X_raw_pre, X_rule_pre, X_sem_pre, *b11_map["L09_Middle_Seam_vs_Outside"]),
        ("PreThrow_ManVsZone", "Pre-Throw\n4-2-5 Man/Zone", X_raw_pre, X_rule_pre, X_sem_pre, *b11_map["L11_PressMan_vs_SoftZone"]),
        ("NoBall13_FutureYAC", "No-Ball-13\nFuture YAC 7+", X_raw_nb13, X_rule_nb13, X_sem_nb13, *b11_map["L07_Future_YAC_Explosion"]),
        ("NoBall13_3ClassDir", "No-Ball-13\n3-Class Dir", X_raw_nb13, X_rule_nb13, X_sem_nb13, *m11_map["M02_3Class_Target_Direction"]),
    ]
    for tkey, tlbl, Xr, Xrl, Xs, idxs, y in sf_tasks:
        res_r = eval_tulca_cv5(Xr[idxs], y, core_max=4)
        res_rl = eval_tulca_cv5(Xrl[idxs], y, core_max=4)
        res_s = eval_tulca_cv5(Xs[idxs], y, core_max=4)
        report["strict_11p_shortcut_free_6"][tkey] = {
            "label": tlbl.replace("\n", " "),
            "Raw_TULCA": res_r,
            "Rule_TULCA": res_rl,
            "Semantic_AI_TULCA": res_s,
        }
        ratio_f = res_s["cv5_unseen_2d_fisher"] / max(res_r["cv5_unseen_2d_fisher"], 1e-6)
        print(
            f"  [11p] {tkey:22s}: ROC Raw={res_r['cv5_roc_auc']:.3f} Rule={res_rl['cv5_roc_auc']:.3f} Sem={res_s['cv5_roc_auc']:.3f} | "
            f"Fisher Raw={res_r['cv5_unseen_2d_fisher']:.3f} Sem={res_s['cv5_unseen_2d_fisher']:.3f} ({ratio_f:.2f}x)"
        )

    # =========================================================================
    # PART 4: LABEL-DRIVEN TULCA MODE-WEIGHT SHIFTS (M_pos, M_time)
    # =========================================================================
    shift_keys = [
        ("L01_Breakdown_Default", "Defensive Breakdown"),
        ("L05_Pass_Completion", "Pass Completion"),
        ("L07_Future_YAC_Explosion", "Future YAC (7+ vs ≤3)"),
        ("L08_Deep_vs_Short_Route", "Deep vs Short Route"),
        ("L09_Middle_Seam_vs_Outside", "Middle Seam vs Outside"),
        ("L11_PressMan_vs_SoftZone", "Press-Man vs Soft-Zone"),
    ]
    b_map = {k: (idxs, y) for k, _, idxs, y in bin_specs}
    pos_mat = np.zeros((len(shift_keys), 14), dtype=np.float64)
    time_mat = np.zeros((len(shift_keys), 16), dtype=np.float64)
    for i, (k, lbl) in enumerate(shift_keys):
        idxs, y = b_map[k]
        Xs_s, _ = standardize_mode0(X_sem_nb[idxs])
        tm = fit_tulca(Xs_s, y, core_max=4)
        p_imp = np.linalg.norm(tm.Ms_[0], axis=1)
        p_imp /= p_imp.sum() + 1e-12
        t_imp = np.linalg.norm(tm.Ms_[1], axis=1)
        t_imp /= t_imp.sum() + 1e-12
        pos_mat[i] = p_imp * 100.0
        time_mat[i] = t_imp * 100.0
        report["mode_attention_shifts"][k] = {
            "label": lbl,
            "node_importance_pct": [round(float(v), 2) for v in pos_mat[i]],
            "time_importance_pct": [round(float(v), 2) for v in time_mat[i]],
        }

    # 2D scatter cache for L07_Future_YAC_Explosion (Figure 1 Panel D)
    yac_idx, yac_y = b_map["L07_Future_YAC_Explosion"]
    Xs_yac, _ = standardize_mode0(X_sem_nb[yac_idx])
    Z_yac = fit_tulca(Xs_yac, yac_y, core_max=4).transform(Xs_yac)
    pts_yac_2d = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(tl.unfold(Z_yac, 0)))

    # =========================================================================
    # FIGURE 1: 12 BINARY LABELS + SHORTCUT-FREE 11p + FUTURE YAC SCATTER
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(18.5, 12.2), dpi=180)
    fig1.suptitle(
        "4th-Order TULCA Multi-Labeling Benchmark (12 Binary Schemes on No-Blitz N=2,492 + 6 Shortcut-Free 11p-Nickel Tasks)",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: 12 Binary Labels — 5-Fold ROC-AUC
    ax = axes1[0, 0]
    b_keys = [k for k, _, _, _ in bin_specs]
    b_lbls = [lbl for _, lbl, _, _ in bin_specs]
    x = np.arange(len(b_keys))
    w = 0.27
    raw_rocs = [report["binary_12_noblitz"][k]["Raw_TULCA"]["cv5_roc_auc"] for k in b_keys]
    rul_rocs = [report["binary_12_noblitz"][k]["Rule_TULCA"]["cv5_roc_auc"] for k in b_keys]
    sem_rocs = [report["binary_12_noblitz"][k]["Semantic_AI_TULCA"]["cv5_roc_auc"] for k in b_keys]
    ax.bar(x - w, raw_rocs, width=w, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    ax.bar(x, rul_rocs, width=w, color="#10b981", label="Rule Tactical + TULCA")
    b_sem = ax.bar(x + w, sem_rocs, width=w, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(b_sem):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax.axhline(0.5, color="#334155", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls, fontsize=7.4, fontweight="bold", rotation=18, ha="right")
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("5-Fold Out-of-Sample ROC-AUC")
    ax.set_title("A. 5-Fold ROC-AUC Across All 12 Binary Labeling Schemes (No-Blitz Full-14)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: 12 Binary Labels — Unseen 2D PCA Fisher Ratio
    ax = axes1[0, 1]
    raw_fs = [report["binary_12_noblitz"][k]["Raw_TULCA"]["cv5_unseen_2d_fisher"] for k in b_keys]
    rul_fs = [report["binary_12_noblitz"][k]["Rule_TULCA"]["cv5_unseen_2d_fisher"] for k in b_keys]
    sem_fs = [report["binary_12_noblitz"][k]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"] for k in b_keys]
    ax.bar(x - w, raw_fs, width=w, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    ax.bar(x, rul_fs, width=w, color="#10b981", label="Rule Tactical + TULCA")
    bf_sem = ax.bar(x + w, sem_fs, width=w, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(bf_sem):
        ratio = sem_fs[idx_b] / max(raw_fs[idx_b], 1e-4)
        ax.text(bar.get_x() + bar.get_width() / 2, max(raw_fs[idx_b], rul_fs[idx_b], sem_fs[idx_b]) + 0.025, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls, fontsize=7.4, fontweight="bold", rotation=18, ha="right")
    ax.set_ylim(0, max(raw_fs + rul_fs + sem_fs) * 1.22)
    ax.set_ylabel("5-Fold Unseen Test 2D Fisher Ratio")
    ax.set_title("B. Unseen 2D Fisher Separation Across 12 Binary Labels (Top = Sem / Raw Ratio)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel C: Shortcut-Free Strict 11p-Nickel (Pre-Throw-14 & No-Ball-13)
    ax = axes1[1, 0]
    sf_keys = [t[0] for t in sf_tasks]
    sf_lbls = [t[1] for t in sf_tasks]
    xs = np.arange(len(sf_keys))
    sr_r = [report["strict_11p_shortcut_free_6"][k]["Raw_TULCA"]["cv5_roc_auc"] for k in sf_keys]
    srl_r = [report["strict_11p_shortcut_free_6"][k]["Rule_TULCA"]["cv5_roc_auc"] for k in sf_keys]
    ss_r = [report["strict_11p_shortcut_free_6"][k]["Semantic_AI_TULCA"]["cv5_roc_auc"] for k in sf_keys]
    ax.bar(xs - w, sr_r, width=w, color="#94a3b8", label="Raw (x,y,s) + TULCA")
    ax.bar(xs, srl_r, width=w, color="#10b981", label="Rule Tactical + TULCA")
    bs_sem = ax.bar(xs + w, ss_r, width=w, color="#dc2626", label="Proposed Semantic AI + TULCA")
    for idx_b, bar in enumerate(bs_sem):
        f_sem = report["strict_11p_shortcut_free_6"][sf_keys[idx_b]]["Semantic_AI_TULCA"]["cv5_unseen_2d_fisher"]
        f_raw = report["strict_11p_shortcut_free_6"][sf_keys[idx_b]]["Raw_TULCA"]["cv5_unseen_2d_fisher"]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}\n(F {f_sem/max(f_raw,1e-4):.1f}x)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991b1b")
    ax.axhline(0.5, color="#334155", linestyle=":", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(sf_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0.30, 0.92)
    ax.set_ylabel("5-Fold Out-of-Sample ROC-AUC (Macro for 3-Class)")
    ax.set_title("C. Shortcut-Free Strict 11p-Nickel: Pre-Throw-14 & No-Ball-13 Tasks", fontweight="bold", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True)

    # Panel D: L07 Future YAC Explosion 2D Post-TULCA Scatter (before any YAC happens!)
    ax = axes1[1, 1]
    m0, m1 = (yac_y == 0), (yac_y == 1)
    ax.scatter(pts_yac_2d[m0, 0], pts_yac_2d[m0, 1], s=14, alpha=0.45, color="#3b82f6", edgecolors="none", label=f"Immediate Tackle (YAC ≤ 3yd, N={m0.sum()})")
    ax.scatter(pts_yac_2d[m1, 0], pts_yac_2d[m1, 1], s=22, alpha=0.80, color="#dc2626", edgecolors="none", label=f"Future YAC Explosion (YAC ≥ 7yd, N={m1.sum()})")
    r_yac = report["binary_12_noblitz"]["L07_Future_YAC_Explosion"]
    ax.set_xlabel("Post-TULCA PCA-1 (at Catch Arrival, BEFORE Any YAC Occurs)")
    ax.set_ylabel("Post-TULCA PCA-2")
    ax.set_title(
        f"D. Future YAC Prediction (Short/Int Catches Air≤15yd)\n"
        f"5F ROC: Sem {r_yac['Semantic_AI_TULCA']['cv5_roc_auc']:.3f} vs Raw {r_yac['Raw_TULCA']['cv5_roc_auc']:.3f} | "
        f"Fisher: Sem {r_yac['Semantic_AI_TULCA']['cv5_unseen_2d_fisher']:.3f} vs Raw {r_yac['Raw_TULCA']['cv5_unseen_2d_fisher']:.3f}",
        fontweight="bold",
        fontsize=10.3,
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig1.savefig(OUT_DIR / "1_binary_12labels_benchmark.png", dpi=180)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: 4 MULTI-CLASS (K=3,4) TULCA 2D GALLERY
    # =========================================================================
    fig2, axes2 = plt.subplots(3, 4, figsize=(20.5, 13.8), dpi=170)
    fig2.suptitle(
        "Multi-Class (K = 3, 4) 4th-Order TULCA on No-Blitz Full-14 (N = 2,492): Unlocking True 2D Tactical Geometry",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    palette = ["#2563eb", "#10b981", "#dc2626", "#f59e0b"]
    for c_i, (key, title, y_mc, cnames, p_raw, p_sem_pca, p_sem_ts, r_raw, r_sem) in enumerate(mc_vis_cache):
        for r_i, (pts, rlbl, rcol, subtxt) in enumerate([
            (p_raw, "Raw (x,y,s) + TULCA\n(2D PCA)", "#334155", f"MacroROC={r_raw['cv5_roc_auc']:.3f} | F={r_raw['cv5_unseen_2d_fisher']:.3f}"),
            (p_sem_pca, "Proposed AI + TULCA\n(2D PCA)", "#1d4ed8", f"MacroROC={r_sem['cv5_roc_auc']:.3f} | F={r_sem['cv5_unseen_2d_fisher']:.3f}"),
            (p_sem_ts, "Proposed AI + TULCA\n(t-SNE, p=35, euc)", "#b91c1c", f"MacroROC={r_sem['cv5_roc_auc']:.3f} | K={len(cnames)} Classes"),
        ]):
            ax = axes2[r_i, c_i]
            for k_c, cname in enumerate(cnames):
                mk = y_mc == k_c
                ax.scatter(pts[mk, 0], pts[mk, 1], s=9, alpha=0.58, color=palette[k_c], edgecolors="none", rasterized=True, label=f"{cname} ({mk.sum()})")
            ax.set_title(f"{title}\n{subtxt}" if r_i == 0 else subtxt, fontsize=9.0, fontweight="bold", color=rcol)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, linestyle="--", alpha=0.2)
            if r_i == 1:
                ax.legend(loc="best", fontsize=7.2, frameon=True, markerscale=1.7)
            if c_i == 0:
                ax.set_ylabel(rlbl, fontsize=10.2, fontweight="bold", color=rcol)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(OUT_DIR / "2_multiclass_tulca_2d_gallery.png", dpi=170)
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: LABEL-DRIVEN TULCA MODE-WEIGHT SHIFTS (M_pos & M_time)
    # =========================================================================
    fig3, (ax_p, ax_t) = plt.subplots(2, 1, figsize=(16.2, 9.6), dpi=180)
    fig3.suptitle(
        "Same Frozen SA-TDGFormer SSL Tensor, Different Labels -> Dynamic TULCA Attention Shift (M_pos & M_time Importance %)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    row_labels = [lbl for _, lbl in shift_keys]

    sns.heatmap(
        pos_mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=node_names,
        yticklabels=row_labels,
        cbar_kws={"label": "Relative Node Importance (%)"},
        ax=ax_p,
    )
    ax_p.set_title("A. Mode-1 Position Weights (||M_pos[v]||₂ %) — Which Players/Ball Drive Each Label", fontweight="bold", fontsize=11.2)
    ax_p.set_yticklabels(ax_p.get_yticklabels(), rotation=0, fontsize=9.5, fontweight="bold")
    ax_p.set_xticklabels(ax_p.get_xticklabels(), rotation=20, ha="right", fontsize=8.8, fontweight="bold")

    sns.heatmap(
        time_mat,
        annot=True,
        fmt=".1f",
        cmap="PuBuGn",
        xticklabels=[f"T{t}" for t in range(1, 17)],
        yticklabels=row_labels,
        cbar_kws={"label": "Relative Temporal Importance (%)"},
        ax=ax_t,
    )
    ax_t.set_title("B. Mode-2 Time Phase Weights (||M_time[t]||₂ %) — Snap (T1-T4) vs Route Stem (T6-T11) vs Arrival (T12-T16)", fontweight="bold", fontsize=11.2)
    ax_t.set_yticklabels(ax_t.get_yticklabels(), rotation=0, fontsize=9.5, fontweight="bold")
    ax_t.set_xticklabels(ax_t.get_xticklabels(), rotation=0, fontsize=9.0, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig3.savefig(OUT_DIR / "3_tulca_label_driven_attention_shift.png", dpi=180)
    plt.close(fig3)

    with open(OUT_DIR / "tulca_multilabel_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved 16-label TULCA study report and 3 figures to {OUT_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
