"""
Route-Concept Spatio-Temporal Attribution Maps (`route_spatiotemporal_attribution_study.py`).

Uses EXACT multilinear back-projection of 4D TULCA (`< 1e-12` additive log-odds conservation!):

    G = einsum("abc,va,tb,dc->vtd", W_core, M_pos, M_time, M_feat)   # (13, 16, D)
    S_i(v, tau) = sum_d G(v, tau, d) * X_std[i, v, tau, d]           # (N, 13, 16)
    sum_{v,tau} S_i(v, tau) == logit_i - intercept_0

Computed strictly Out-of-Fold (5-Fold Stratified CV) on 13 CAUSAL PLAYERS (Ball node 0 excluded!)
for all 6 Official NFL Route Concepts (`RC1..RC6`, plus Global fallback for the 10 "Other" plays)
and BOTH architectures (`Original SA-TDGFormer Direct D=512` & `Semantic SA-TDGFormer 32d`).

Maps the 13 players (`v=1..13`) on every play onto 10 canonical tactical roles (`O_QB`, `O_Target`,
`O_DeepClear`, `O_IntermConcept`, `O_FlatCheck`, `D_TargetDB`, `D_PrimarySafety`, `D_RotateSafety`,
`D_InsideHelp`, `D_OutsideHelp`), ensuring exact additive conservation across roles & phases.

Also computes:
  - 3-scope 5-Fold CV validation (`14-Node Ref` vs `13-Player Full T1..T16` vs `13-Player Pre-Throw T1..T11`)
  - Physical tactical action interpretation at each concept's top `(Role, Phase)` hotspots
  - Twin-Route Pair (`N=393`) counterfactual turning-point maps (`delta_S = S_BD - S_Stop`)
  - 4 publication-grade figures (`st_attr_fig1..4.png`)
  - Compact NPZ (`play_st_attribution_2492.npz`) for instant Port-8520 Web App playback & highlighting!
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import tensorly as tl
import torch

from noblitz_comprehensive_experiments import prepare_graph_tensors
from same_tactic_deep_retrain_study import (
    extract_4d,
    get_device,
    make_model as make_sem_model,
)
from same_tactic_orig_satdgformer_study import (
    extract_orig_4d_and_flat,
    make_orig_model,
)
from similar_route_combinations_study import (
    BASE_DIR,
    CKPT_DIR,
    LABELED_NPZ,
    MULTI_METRICS_PATH,
    PREV_ORIG_GLOBAL_CKPT,
    PREV_SEM_GLOBAL_CKPT,
    RAW_NB_NPZ,
    RC_DEFS,
    RC_SHORT,
    STUDIO_DIR,
)
from train_per_tactic_tulca_studio import fit_tulca_weighted, standardize_mode0_stats


RD_DIR = STUDIO_DIR / "route_disguise_cluster_study"
RD_CSV = RD_DIR / "noblitz2482_route_cluster_disguise.csv"
ROUTE_REP_PATH = STUDIO_DIR / "route_combo_study" / "route_combo_report.json"
OUT_DIR = STUDIO_DIR / "spatiotemporal_attribution_study"

ROLE_KEYS = [
    "O_QB",
    "O_Target",
    "O_DeepClear",
    "O_IntermConcept",
    "O_FlatCheck",
    "D_TargetDB",
    "D_PrimarySafety",
    "D_RotateSafety",
    "D_InsideHelp",
    "D_OutsideHelp",
]
ROLE_SHORT = [
    "QB",
    "Target Rec*",
    "Deep Clear (GO/P)",
    "Interm (X/OUT/IN)",
    "Flat/Check",
    "Target DB",
    "Safety S1",
    "Rot Safety S2",
    "Inside Help",
    "Outside Help",
]
ROLE_JA = [
    "QB",
    "ターゲット ★",
    "深層クリア (GO/POST)",
    "中層概念 (CROSS/OUT/IN)",
    "フラット/チェック",
    "ターゲット担当DB",
    "最深セーフティ S1",
    "回転セーフティ S2",
    "中央インサイドヘルプ",
    "逆サイド外郭ヘルプ",
]
PHASE_GROUPS = [
    {"id": "P1_SnapRot", "label": "P1: Snap & Rot (T1-3)", "short": "P1 Snap/Rot", "taus": [0, 1, 2]},
    {"id": "P2_StemLev", "label": "P2: Stem & Lev (T4-7)", "short": "P2 Stem/Lev", "taus": [3, 4, 5, 6]},
    {"id": "P3_BreakThr", "label": "P3: Break & Throw (T8-11)", "short": "P3 Break/Thr", "taus": [7, 8, 9, 10]},
    {"id": "P4_FlightCls", "label": "P4: Flight & Close (T12-16)", "short": "P4 Flight/Cls", "taus": [11, 12, 13, 14, 15]},
]

DEEP_ROUTES = {"GO", "POST", "CORNER"}
INTERM_ROUTES = {"CROSS", "IN", "OUT", "SLANT", "HITCH"}


def assign_canonical_roles(df_all: pd.DataFrame, xy_arr: np.ndarray) -> np.ndarray:
    """Strictly partition the 13 causal players (nodes 1..13) into 10 tactical roles (0..9)."""
    N = len(df_all)
    role_ids = np.zeros((N, 13), dtype=np.int8)
    for i in range(N):
        row = df_all.iloc[i]
        targ_n = int(row["targ_node"])
        nn_def = int(row["nn_def_thr"])
        s1_n = int(row["s1_node0"])
        s2_n = int(row["s2_node0"])
        routes = [str(row[f"off{o}_route"]) for o in range(1, 6)]

        # Track whether defensive roles 5,6,7 already took a node
        assigned_def = {nn_def}
        for v in range(1, 14):
            p = v - 1
            if v == 1:
                role_ids[i, p] = 0  # O_QB
            elif 2 <= v <= 6:
                if v == targ_n:
                    role_ids[i, p] = 1  # O_Target
                else:
                    rt = routes[v - 2]
                    if rt in DEEP_ROUTES:
                        role_ids[i, p] = 2  # O_DeepClear
                    elif rt in INTERM_ROUTES:
                        role_ids[i, p] = 3  # O_IntermConcept
                    else:
                        role_ids[i, p] = 4  # O_FlatCheck
            else:
                if v == nn_def:
                    role_ids[i, p] = 5  # D_TargetDB
                elif v == s1_n and v not in assigned_def:
                    role_ids[i, p] = 6  # D_PrimarySafety
                    assigned_def.add(v)
                elif v == s2_n and v not in assigned_def:
                    role_ids[i, p] = 7  # D_RotateSafety
                    assigned_def.add(v)
                else:
                    if abs(float(xy_arr[i, 1, 0, v])) <= 8.0:
                        role_ids[i, p] = 8  # D_InsideHelp
                    else:
                        role_ids[i, p] = 9  # D_OutsideHelp
    return role_ids


def aggregate_to_roles(S_p: np.ndarray, role_ids: np.ndarray, n_roles: int = 10) -> np.ndarray:
    """Aggregate (N, 13, T) player attribution to (N, 10, T) role attribution preserving exact sum."""
    N, P, T = S_p.shape
    S_r = np.zeros((N, n_roles, T), dtype=np.float64)
    for r in range(n_roles):
        m = (role_ids == r)[:, :, None]
        S_r[:, r, :] = np.where(m, S_p, 0.0).sum(axis=1)
    return S_r


def run_oof_exact_attribution(
    X_4d: np.ndarray,
    y: np.ndarray,
    core_max: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    5-Fold leak-free exact multilinear back-projection of 4D TULCA + LogReg.
    Returns: (S_oof [N, V, T], oof_logit [N], roc_auc, max_conservation_err).
    """
    N, V, T, D = X_4d.shape
    Xf = np.asarray(X_4d, dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    S_oof = np.zeros((N, V, T), dtype=np.float64)
    oof_logit = np.zeros(N, dtype=np.float64)
    max_err = 0.0
    rocs = []

    for tr, te in skf.split(np.zeros(N), y):
        Xtr, Xte, _, _ = standardize_mode0_stats(Xf[tr], Xf[te])
        tm = fit_tulca_weighted(Xtr, y[tr], (0.0, 0.0), (1.0, 1.0), core_max=core_max)
        Ztr = tm.transform(Xtr.astype(np.float64))
        Zte = tm.transform(Xte.astype(np.float64))
        Ftr = tl.unfold(Ztr, 0)
        Fte = tl.unfold(Zte, 0)

        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0).fit(Ftr, y[tr])
        dec = clf.decision_function(Fte)
        b0 = float(clf.intercept_[0])
        oof_logit[te] = dec
        rocs.append(float(roc_auc_score(y[te], dec)))

        M0, M1, M2 = tm.Ms_[0], tm.Ms_[1], tm.Ms_[2]
        W_core = clf.coef_[0].reshape(Zte.shape[1:])
        G = np.einsum("abc,va,tb,dc->vtd", W_core, M0, M1, M2)
        S_te = np.einsum("nvtd,vtd->nvt", Xte.astype(np.float64), G)
        err = float(np.max(np.abs((dec - b0) - S_te.sum(axis=(1, 2)))))
        if err > max_err:
            max_err = err
        S_oof[te] = S_te

    return S_oof, oof_logit, float(np.mean(rocs)), max_err


def cohens_d_safe(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    s = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(1, len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (s + 1e-9))


def physical_action_at_role_phase(
    X_tac_13: np.ndarray,
    tac_names: List[str],
    role_ids_sub: np.ndarray,
    y_sub: np.ndarray,
    r: int,
    tau: int,
) -> Dict:
    """Summarize which physical tactical channel differs most between BD and Stop for (role r, phase tau)."""
    # Pool across plays that contain role r
    vals_bd, vals_st = [], []
    for i in range(len(y_sub)):
        ps = np.flatnonzero(role_ids_sub[i] == r)
        if len(ps) == 0:
            continue
        fv = X_tac_13[i, ps, tau, :].mean(axis=0)
        if y_sub[i] == 1:
            vals_bd.append(fv)
        else:
            vals_st.append(fv)
    if len(vals_bd) < 3 or len(vals_st) < 3:
        return {"top_channel": "-", "cohens_d": 0.0, "bd_mean": 0.0, "stop_mean": 0.0}
    A = np.array(vals_bd)
    B = np.array(vals_st)
    best = None
    for c_idx, cname in enumerate(tac_names):
        d = cohens_d_safe(A[:, c_idx], B[:, c_idx])
        if best is None or abs(d) > abs(best["cohens_d"]):
            best = {
                "top_channel": cname,
                "cohens_d": round(d, 3),
                "bd_mean": round(float(A[:, c_idx].mean()), 3),
                "stop_mean": round(float(B[:, c_idx].mean()), 3),
            }
    return best


def draw_highlighted_field(
    ax: plt.Axes,
    ri: int,
    row: pd.Series,
    xy_arr: np.ndarray,
    oy0: float,
    S_play: np.ndarray,
    role_row: np.ndarray,
    title: str,
    subtitle: str,
    mode: str = "bd",  # "bd" highlights top +S, "stop" highlights top -S
) -> None:
    ax.set_facecolor("#08291a")
    xa, ya = xy_arr[ri, 0], xy_arr[ri, 1]
    t_thr = int(row["t_throw_idx"])
    tau_thr = int(np.clip(t_thr // 4, 1, 15))
    ytg = float(row["yards_to_go"])
    bot_y, top_y = -oy0, 53.3 - oy0
    min_x = min(-9.0, float(xa.min()) - 2.0)
    max_x = max(ytg + 6.0, float(xa.max()) + 4.0)
    min_y = max(bot_y - 1.5, float(ya.min()) - 3.5)
    max_y = min(top_y + 1.5, float(ya.max()) + 3.5)

    for yd in range(int(np.ceil(min_x / 5.0) * 5), int(max_x) + 1, 5):
        ax.axvline(yd, color="white", alpha=0.13, lw=0.65)
    ax.axvline(0.0, color="#38bdf8", ls="--", lw=1.1, alpha=0.8)
    ax.axvline(ytg, color="#facc15", ls="--", lw=1.1, alpha=0.8)
    ax.axhline(bot_y, color="white", alpha=0.40, lw=0.8)
    ax.axhline(top_y, color="white", alpha=0.40, lw=0.8)

    # Pick decisive segments: #1 Pre-Throw (tau <= tau_thr) and #1 Overall (distinct cell)
    if mode == "bd":
        pre_sub = S_play[:, : tau_thr + 1]
        p1, t1 = np.unravel_index(np.argmax(pre_sub), pre_sub.shape)
        s_copy = S_play.copy()
        s_copy[p1, max(0, t1 - 1) : min(16, t1 + 2)] = -1e9
        p2, t2 = np.unravel_index(np.argmax(s_copy), s_copy.shape)
        h_cols = ["#facc15", "#10b981"]
        h_tags = ["#1 PRE", "#2 KEY"]
    else:
        pre_sub = S_play[:, : tau_thr + 1]
        p1, t1 = np.unravel_index(np.argmin(pre_sub), pre_sub.shape)
        s_copy = S_play.copy()
        s_copy[p1, max(0, t1 - 1) : min(16, t1 + 2)] = 1e9
        p2, t2 = np.unravel_index(np.argmin(s_copy), s_copy.shape)
        h_cols = ["#22d3ee", "#c084fc"]
        h_tags = ["#1 STOP", "#2 STOP"]

    # Base faded trajectories for all 13 players
    tn = int(row["targ_node"])
    for v in range(1, 14):
        is_o = 1 <= v <= 6
        col = "#fca5a5" if is_o else "#93c5fd"
        ax.plot(xa[:, v], ya[:, v], color=col, lw=2.0 if v == tn else 1.0, alpha=0.52 if v == tn else 0.28, zorder=2)
        ax.scatter(xa[-1, v], ya[-1, v], color="#ef4444" if is_o else "#3b82f6", s=26 if v == tn else 16, alpha=0.65, zorder=3)
        if 2 <= v <= 6:
            rt = str(row[f"off{v-1}_route"])
            if rt != "NONE":
                ax.text(xa[-1, v] + 0.5, ya[-1, v], ("*" if v == tn else "") + rt, color="#fef08a" if v == tn else "#cbd5e1", fontsize=5.1, alpha=0.85, va="center", zorder=4)

    # Ball trajectory
    ax.plot([xa[t_thr, 1], xa[-1, 0]], [ya[t_thr, 1], ya[-1, 0]], color="#f59e0b", ls=":", lw=1.4, alpha=0.85, zorder=3)
    ax.scatter(xa[-1, 0], ya[-1, 0], color="#f59e0b", marker="*", edgecolor="black", s=90, zorder=5)

    # Highlight Top-2 Decisive Player-Time Segments!
    for idx_h, (p_k, tau_k, hc, htag) in enumerate([(p1, t1, h_cols[0], h_tags[0]), (p2, t2, h_cols[1], h_tags[1])]):
        v_k = int(p_k) + 1
        f0 = int(tau_k * 4)
        f1 = int(min(63, tau_k * 4 + 3))
        fm = int((f0 + f1) // 2)
        # Glow halo under player segment
        ax.plot(xa[f0 : f1 + 1, v_k], ya[f0 : f1 + 1, v_k], color=hc, lw=7.5, alpha=0.35, solid_capstyle="round", zorder=7)
        ax.plot(xa[f0 : f1 + 1, v_k], ya[f0 : f1 + 1, v_k], color=hc, lw=3.0, solid_capstyle="round", zorder=8)
        # Show slight arrow along movement
        if f1 > f0:
            ax.annotate("", xy=(xa[f1, v_k], ya[f1, v_k]), xytext=(xa[f0, v_k], ya[f0, v_k]),
                        arrowprops=dict(arrowstyle="-|>", color=hc, lw=2.2, mutation_scale=12), zorder=9)
        ax.scatter(xa[fm, v_k], ya[fm, v_k], s=145, facecolors="none", edgecolors=hc, lw=2.0, zorder=10)
        r_nm = ROLE_SHORT[int(role_row[p_k])]
        val = float(S_play[p_k, tau_k])
        dy_off = 2.6 if idx_h == 0 else -2.8
        ax.text(
            xa[fm, v_k] + 0.8, ya[fm, v_k] + dy_off,
            f"{htag}: {r_nm}\n@T{tau_k+1} ({val:+.2f})",
            color="#0f172a", fontsize=6.0, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=hc, alpha=0.92, edgecolor="white", lw=0.7),
            zorder=11,
        )

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.0, fontweight="bold", pad=4)
    ax.tick_params(labelsize=6.2)


def generate_figures(
    rep: Dict,
    df_all: pd.DataFrame,
    xy_arr: np.ndarray,
    oy0: np.ndarray,
    role_ids: np.ndarray,
    S_orig: np.ndarray,
    route_rep: Dict,
) -> List[Dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    rc_ids = [k for k, _, _ in RC_DEFS]

    # =================== FIG 1: 2x3 Role x Time Discriminative Heatmaps (Orig Direct D=512) ===================
    fig, axes = plt.subplots(2, 3, figsize=(23.0, 12.2))
    fig.suptitle(
        "Exact Spatio-Temporal Attribution Maps by Official NFL Route Concept (Original SA-TDGFormer Direct D=512, 13 Causal Players, OOF)\n"
        "Red = Drives Breakdown (+ΔS) | Blue = Drives Defensive Stop (−ΔS) | Dashed Cyan = Median QB Throw | ★ = Top-3 Hotspot Cells",
        fontsize=13.2, fontweight="bold", y=0.978,
    )
    for idx, rc_id in enumerate(rc_ids):
        ax = axes[idx // 3, idx % 3]
        pc = rep["per_concept"]["orig"][rc_id]
        mat = np.array(pc["role_time_delta_disc"], dtype=float)
        vmax = max(0.08, float(np.max(np.abs(mat))))
        sns.heatmap(
            mat, cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
            xticklabels=[f"T{t}" for t in range(1, 17)],
            yticklabels=ROLE_SHORT,
            linewidths=0.35, linecolor="#ffffff", ax=ax,
            cbar_kws={"shrink": 0.85},
        )
        med_tau = pc["median_tau_thr"]
        ax.axvline(med_tau + 0.5, color="#06b6d4", ls="--", lw=1.8)
        ax.text(
            med_tau + 0.5, 9.85, f"Thr~T{med_tau+1}",
            color="#0f172a", fontsize=6.2, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#67e8f9", alpha=0.90, edgecolor="none"),
            zorder=7,
        )
        # Mark Top-3 positive/abs hotspots
        for hs in pc["top_hotspots_abs"][:3]:
            ax.add_patch(plt.Rectangle((hs["tau"], hs["role_id"]), 1, 1, fill=False, edgecolor="#facc15", lw=1.9, zorder=5))
            ax.text(hs["tau"] + 0.5, hs["role_id"] + 0.55, "★", color="#0f172a", fontsize=8.0, ha="center", va="center", fontweight="bold", zorder=6)
        ax.axhline(5, color="#0f172a", lw=1.5)  # Divider Offense vs Defense roles
        h1 = pc["top_hotspots_prethrow"][0] if pc["top_hotspots_prethrow"] else pc["top_hotspots_abs"][0]
        ax.set_title(
            f"{RC_SHORT[rc_id]} (N={pc['n']}, BD={pc['n_bd']}, ROC13={pc['cv_13_full_roc']:.3f})\n"
            f"#1 Pre-Throw: {h1['role_short']} @T{h1['tau']+1} (ΔS={h1['delta_disc']:+.3f})",
            fontsize=9.1, fontweight="bold", pad=8,
        )
        ax.tick_params(axis="x", labelsize=7.0, rotation=0)
        ax.tick_params(axis="y", labelsize=7.5)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.06, wspace=0.33, hspace=0.36)
    p1 = OUT_DIR / "st_attr_fig1_6concepts_role_time_heatmaps.png"
    fig.savefig(p1, dpi=195)
    plt.close(fig)

    # =================== FIG 2: Role Shares, 4-Phase Temporal Breakdown & Causal 5-Fold CV ===================
    fig = plt.figure(figsize=(22.5, 11.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.0, 1.08], wspace=0.28)
    fig.suptitle(
        "Which Tactical Roles & Phases Decide Each Route Concept — Plus Causal No-Ball & Pre-Throw 5-Fold CV Validation\n"
        f"Additive Log-Odds Conservation Error: Orig max={rep['meta']['max_err_orig']:.2e} | Sem max={rep['meta']['max_err_sem']:.2e}",
        fontsize=12.8, fontweight="bold", y=0.975,
    )

    # (A) 6 Concepts x 10 Roles Importance Share (%)
    ax_a = fig.add_subplot(gs[0, 0])
    rmat = np.array([[rep["per_concept"]["orig"][rc]["role_share_pct"][r] for r in range(10)] for rc in rc_ids])
    sns.heatmap(
        rmat, annot=np.round(rmat, 1), fmt="", cmap="YlOrRd", vmin=0, vmax=26,
        xticklabels=ROLE_SHORT, yticklabels=[RC_SHORT[r].split("/")[0].strip() for r in rc_ids],
        linewidths=0.5, linecolor="white", ax=ax_a,
        annot_kws={"fontsize": 7.4, "fontweight": "bold"}, cbar_kws={"label": "Role Share (%)"},
    )
    ax_a.axvline(5, color="#0f172a", lw=1.6)
    ax_a.set_title("(A) Tactical Role Separation Share (%)\n(Left: Offense 0-4 | Right: Defense 5-9)", fontsize=10.0, fontweight="bold")
    ax_a.tick_params(axis="x", rotation=32, labelsize=7.5)
    ax_a.tick_params(axis="y", labelsize=8.4)

    # (B) 4-Phase Stacked Timing Share (%) across RC1..RC6
    ax_b = fig.add_subplot(gs[0, 1])
    x = np.arange(len(rc_ids))
    p_cols = ["#64748b", "#0ea5e9", "#f59e0b", "#dc2626"]
    bottom = np.zeros(len(rc_ids))
    for pi, pg in enumerate(PHASE_GROUPS):
        vals = np.array([rep["per_concept"]["orig"][rc]["phase_share_pct"][pg["id"]] for rc in rc_ids])
        ax_b.bar(x, vals, width=0.58, bottom=bottom, color=p_cols[pi], label=pg["label"])
        for i in range(len(rc_ids)):
            if vals[i] >= 9.0:
                ax_b.text(i, bottom[i] + vals[i] / 2, f"{vals[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        bottom += vals
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([RC_SHORT[r].split("/")[0].strip() for r in rc_ids], rotation=22, ha="right", fontsize=8.2, fontweight="bold")
    ax_b.set_ylabel("Temporal Separation Share (%)", fontsize=9.4, fontweight="bold")
    ax_b.set_ylim(0, 112)
    ax_b.set_title("(B) Which Time Phase Decides Each Concept?", fontsize=10.0, fontweight="bold")
    ax_b.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)

    # (C) Causal 5-Fold ROC-AUC Comparison (14-Node vs 13-Player Full vs 13-Player Pre-Throw T1-11)
    ax_c = fig.add_subplot(gs[0, 2])
    bw = 0.16
    series = [
        ("Orig 14-Node (Ball)", [rep["per_concept"]["orig"][r]["cv_14_full_roc"] for r in rc_ids], "#064e3b"),
        ("Orig 13-Player (Full)", [rep["per_concept"]["orig"][r]["cv_13_full_roc"] for r in rc_ids], "#10b981"),
        ("Orig 13-Player (Pre-T11)", [rep["per_concept"]["orig"][r]["cv_13_pre11_roc"] for r in rc_ids], "#6ee7b7"),
        ("Sem 13-Player (Full)", [rep["per_concept"]["sem"][r]["cv_13_full_roc"] for r in rc_ids], "#0284c7"),
        ("Sem 13-Player (Pre-T11)", [rep["per_concept"]["sem"][r]["cv_13_pre11_roc"] for r in rc_ids], "#7dd3fc"),
    ]
    for si, (lbl, vals, col) in enumerate(series):
        mu = float(np.mean(vals))
        ax_c.bar(x + (si - 2.0) * bw, vals, bw, color=col, label=f"{lbl} (μ={mu:.3f})")
    ax_c.axhline(0.50, ls="--", color="#dc2626", lw=0.9)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([RC_SHORT[r].split("/")[0].strip() for r in rc_ids], rotation=22, ha="right", fontsize=8.2, fontweight="bold")
    ax_c.set_ylim(0.45, 0.80)
    ax_c.set_ylabel("5-Fold CV ROC-AUC (Breakdown)", fontsize=9.4, fontweight="bold")
    ax_c.set_title("(C) Causal Verification: No-Ball & Pre-Throw Only", fontsize=10.0, fontweight="bold")
    ax_c.legend(fontsize=6.9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)
    ax_c.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.22)
    p2 = OUT_DIR / "st_attr_fig2_role_phase_shares_and_causal_cv.png"
    fig.savefig(p2, dpi=195)
    plt.close(fig)

    # =================== FIG 3: 2x3 1:1 NFL Field Decisive Player-Time Highlights ===================
    fig, axes = plt.subplots(2, 3, figsize=(23.0, 11.8))
    fig.suptitle(
        "Decisive Player & Moment Trajectory Highlights Inside Each Route Concept (Exact 4D TULCA Attribution, Orig Direct D=512)\n"
        "Glowing Yellow Segment = #1 Pre-Throw Decisive Movement | Glowing Emerald Segment = #2 Overall Decisive Movement | * = Targeted Route",
        fontsize=13.0, fontweight="bold", y=0.978,
    )
    for idx, rc_id in enumerate(rc_ids):
        sub = df_all[(df_all["route_family_id"] == rc_id) & (df_all["is_breakdown"] == 1)].sort_values("epa", ascending=False)
        # Pick clean representative high-logit Breakdown play
        cands = sub["row_idx"].to_numpy(int)[:15]
        best_ri = int(cands[np.argmax([S_orig[r].max() for r in cands])])
        rr = df_all.iloc[best_ri]
        t1 = f"{RC_SHORT[rc_id]} [BREAKDOWN] — W{int(rr['week'])} {rr['off_team']} vs {rr['def_team']}"
        t2 = f"{rr['pass_result']} {rr['yards']:.1f}yd (EPA {rr['epa']:+.2f}) | {rr['disguise_key'].replace('Disguise_','').replace('_to_','->')} | Tgt={rr['target_route']}"
        draw_highlighted_field(axes[idx // 3, idx % 3], best_ri, rr, xy_arr, float(oy0[best_ri]), S_orig[best_ri], role_ids[best_ri], t1, t2, mode="bd")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.895, bottom=0.045, wspace=0.14, hspace=0.28)
    p3 = OUT_DIR / "st_attr_fig3_decisive_player_moment_field_highlights.png"
    fig.savefig(p3, dpi=195)
    plt.close(fig)

    # =================== FIG 4: 3x3 Twin-Route Counterfactual Turning-Point Analysis ===================
    fig = plt.figure(figsize=(23.5, 14.2))
    gs = gridspec.GridSpec(3, 3, figure=fig, width_ratios=[1.1, 1.1, 1.15], wspace=0.22, hspace=0.33)
    fig.suptitle(
        "Twin-Route Counterfactual Turning Points: Exact Same 5-Receiver Route Calls With Opposite Outcomes\n"
        "Col 1: Breakdown Twin (+S Highlights) | Col 2: Stop Twin (−S Highlights) | Col 3: Counterfactual Difference ΔS = S_BD − S_Stop",
        fontsize=13.2, fontweight="bold", y=0.978,
    )
    tw_families = ["RC3_Mesh_Cross", "RC2_FourVerts_PostGo", "RC4_Flood_Sail_Out"]
    for r_i, rc_id in enumerate(tw_families):
        tp = route_rep["twin_route_analysis"]["top_pairs_by_family"][rc_id][0]
        bi, si = int(tp["bd_idx"]), int(tp["stop_idx"])
        rb, rs = df_all.iloc[bi], df_all.iloc[si]

        draw_highlighted_field(
            fig.add_subplot(gs[r_i, 0]), bi, rb, xy_arr, float(oy0[bi]), S_orig[bi], role_ids[bi],
            f"{RC_SHORT[rc_id]} [BD TWIN, Sim={tp['sim']:.3f}] {tp['bd_teams']}",
            f"{tp['bd_res']} | {rb['def_shell']} | Tgt={rb['target_route']}", mode="bd",
        )
        draw_highlighted_field(
            fig.add_subplot(gs[r_i, 1]), si, rs, xy_arr, float(oy0[si]), S_orig[si], role_ids[si],
            f"{RC_SHORT[rc_id]} [STOP TWIN] {tp['stop_teams']}",
            f"{tp['stop_res']} | {rs['def_shell']} | Tgt={rs['target_route']}", mode="stop",
        )

        # Col 3: 10 x 16 counterfactual difference map S_BD - S_Stop
        ax_d = fig.add_subplot(gs[r_i, 2])
        Sr_bd = aggregate_to_roles(S_orig[bi : bi + 1], role_ids[bi : bi + 1])[0]
        Sr_st = aggregate_to_roles(S_orig[si : si + 1], role_ids[si : si + 1])[0]
        diff = Sr_bd - Sr_st
        vmax = max(0.10, float(np.max(np.abs(diff))))
        sns.heatmap(
            diff, cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
            xticklabels=[f"T{t}" for t in range(1, 17)], yticklabels=ROLE_SHORT,
            linewidths=0.3, linecolor="white", ax=ax_d, cbar_kws={"shrink": 0.86},
        )
        ax_d.axhline(5, color="#0f172a", lw=1.4)
        tp_r, tp_t = np.unravel_index(np.argmax(diff), diff.shape)
        ax_d.add_patch(plt.Rectangle((tp_t, tp_r), 1, 1, fill=False, edgecolor="#facc15", lw=2.3, zorder=5))
        ax_d.text(tp_t + 0.5, tp_r + 0.55, "★", color="#0f172a", fontsize=8.5, ha="center", va="center", fontweight="bold", zorder=6)
        ax_d.set_title(
            f"Turning Point: {ROLE_SHORT[tp_r]} @T{tp_t+1} (ΔS={diff[tp_r, tp_t]:+.2f})\n"
            f"Combo: {tp['bd_combo']}",
            fontsize=8.3, fontweight="bold", pad=5,
        )
        ax_d.tick_params(axis="x", labelsize=6.8, rotation=0)
        ax_d.tick_params(axis="y", labelsize=7.2)

    fig.subplots_adjust(left=0.035, right=0.985, top=0.905, bottom=0.04)
    p4 = OUT_DIR / "st_attr_fig4_twin_route_counterfactual_turning_points.png"
    fig.savefig(p4, dpi=190)
    plt.close(fig)

    return [
        {"key": "st_attr_fig1", "title": "[時空間寄与] 公式6ルート概念別 役割(10)×時間(T1-16) 寄与マップ", "file": str(p1.relative_to(BASE_DIR))},
        {"key": "st_attr_fig2", "title": "[時空間寄与] 役割・フェーズ別寄与率 & ボール除外/投球前5-Fold検証", "file": str(p2.relative_to(BASE_DIR))},
        {"key": "st_attr_fig3", "title": "[時空間寄与] 決定的な選手・瞬間の 1:1 NFL フィールド軌跡ハイライト", "file": str(p3.relative_to(BASE_DIR))},
        {"key": "st_attr_fig4", "title": "[時空間寄与] 同一5ルート双子ペア 反実仮想ターニングポイント比較", "file": str(p4.relative_to(BASE_DIR))},
    ]


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"=== Route-Concept Exact Spatio-Temporal Attribution Study | device={device} ===")

    z = np.load(LABELED_NPZ, allow_pickle=False)
    df_all = pd.read_csv(RD_CSV)
    route_rep = json.loads(ROUTE_REP_PATH.read_text(encoding="utf-8"))
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)
    x_clean = z["data"].astype(np.float32)
    y_bd_all = z["is_breakdown"].astype(np.int64)
    t_thr_all = df_all["t_throw_idx"].to_numpy(dtype=np.int64)
    tau_thr_all = np.clip(t_thr_all // 4, 1, 15).astype(np.int8)
    fam = df_all["route_family_id"].to_numpy()
    N = len(df_all)

    b_clean = prepare_graph_tensors(RAW_NB_NPZ, "full_14")
    tac_names = list(b_clean["feature_names"])
    X_tac_13 = np.transpose(b_clean["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)[:, 1:14, :, :]  # (N, 13, 16, 8)

    print("[1/4] Assigning 10 canonical tactical roles across 13 causal players...")
    role_ids = assign_canonical_roles(df_all, xy_arr)

    print("[2/4] Extracting Global & Route-Warm 4D tensors (zero neural training)...")
    global_sem_state = torch.load(PREV_SEM_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_sg = make_sem_model(b_clean, device)
    m_sg.load_state_dict({k: v.to(device) for k, v in global_sem_state.items()})
    Xs_g = extract_4d(m_sg, b_clean["x_rel"], b_clean["e_sem"], device, use_online_gnet=False)
    del m_sg
    torch.cuda.empty_cache()

    global_orig_state = torch.load(PREV_ORIG_GLOBAL_CKPT, map_location="cpu", weights_only=False)
    m_og = make_orig_model(device)
    m_og.load_state_dict({k: v.to(device) for k, v in global_orig_state.items()})
    Xo_g, _ = extract_orig_4d_and_flat(m_og, x_clean, device, use_online_gnet=False, as_fp16=True)
    del m_og
    torch.cuda.empty_cache()

    # Global fallback maps for all 2,492 plays (covers the 10 "Other" plays)
    S_orig = np.zeros((N, 13, 16), dtype=np.float32)
    S_sem = np.zeros((N, 13, 16), dtype=np.float32)
    oof_logit_orig = np.zeros(N, dtype=np.float32)
    oof_logit_sem = np.zeros(N, dtype=np.float32)

    S_og, lg_og, roc_og, err_og = run_oof_exact_attribution(Xo_g[:, 1:14, :, :], y_bd_all)
    S_sg, lg_sg, roc_sg, err_sg = run_oof_exact_attribution(Xs_g[:, 1:14, :, :], y_bd_all)
    S_orig[:] = S_og
    S_sem[:] = S_sg
    oof_logit_orig[:] = lg_og
    oof_logit_sem[:] = lg_sg
    max_err_orig = err_og
    max_err_sem = err_sg
    print(f"  Global 13-Player OOF: Orig ROC={roc_og:.3f} (err={err_og:.2e}) | Sem ROC={roc_sg:.3f} (err={err_sg:.2e})", flush=True)

    print("[3/4] Computing exact OOF spatio-temporal attribution maps for RC1..RC6...")
    rc_ids = [k for k, _, _ in RC_DEFS]
    per_concept: Dict[str, Dict] = {"orig": {}, "sem": {}}

    for ri, rc_id in enumerate(rc_ids):
        idxs = np.flatnonzero(fam == rc_id)
        yc = y_bd_all[idxs]
        bd_rep = route_rep["per_cohort"][rc_id]["targets"]["breakdown"]

        # Load best checkpoint per arch (global vs route_warm)
        m_sw = make_sem_model(b_clean, device)
        m_sw.load_state_dict({k: v.to(device) for k, v in torch.load(CKPT_DIR / f"{rc_id}_sem_warm.pt", map_location="cpu", weights_only=False).items()})
        Xsw = extract_4d(m_sw, b_clean["x_rel"][idxs], b_clean["e_sem"][idxs], device, use_online_gnet=False)
        del m_sw
        torch.cuda.empty_cache()

        m_ow = make_orig_model(device)
        m_ow.load_state_dict({k: v.to(device) for k, v in torch.load(CKPT_DIR / f"{rc_id}_orig_warm.pt", map_location="cpu", weights_only=False).items()})
        Xow, _ = extract_orig_4d_and_flat(m_ow, x_clean[idxs], device, use_online_gnet=False, as_fp16=True)
        del m_ow
        torch.cuda.empty_cache()

        for arch, X_glob_sub, X_warm_sub, S_target, lg_target in [
            ("orig", Xo_g[idxs], Xow, S_orig, oof_logit_orig),
            ("sem", Xs_g[idxs], Xsw, S_sem, oof_logit_sem),
        ]:
            use_warm = bd_rep[f"{arch}_route_warm"]["roc_auc"] >= bd_rep[f"{arch}_global"]["roc_auc"]
            X_use = X_warm_sub if use_warm else X_glob_sub
            vk = "route_warm" if use_warm else "global"

            # 3-scope CV
            _, _, roc14, _ = run_oof_exact_attribution(X_use, yc)
            S13, lg13, roc13, err13 = run_oof_exact_attribution(X_use[:, 1:14, :, :], yc)
            _, _, roc_pre11, _ = run_oof_exact_attribution(X_use[:, 1:14, :11, :], yc)
            if arch == "orig":
                max_err_orig = max(max_err_orig, err13)
            else:
                max_err_sem = max(max_err_sem, err13)

            S_target[idxs] = S13.astype(np.float32)
            lg_target[idxs] = lg13.astype(np.float32)

            # Aggregate 13 players -> 10 canonical tactical roles
            Sr = aggregate_to_roles(S13, role_ids[idxs])  # (n, 10, 16)
            m_bd = yc == 1
            mean_bd = Sr[m_bd].mean(axis=0)
            mean_st = Sr[~m_bd].mean(axis=0)
            delta_disc = mean_bd - mean_st

            # Role & Phase importance shares (using positive separation energy)
            pos_e = np.maximum(0.0, delta_disc)
            tot_e = float(pos_e.sum()) + 1e-12
            role_share = [round(float(pos_e[r].sum() / tot_e * 100.0), 2) for r in range(10)]
            phase_share = {
                pg["id"]: round(float(pos_e[:, pg["taus"]].sum() / tot_e * 100.0), 2)
                for pg in PHASE_GROUPS
            }
            time_curve = [round(float(pos_e[:, t].sum() / tot_e * 100.0), 2) for t in range(16)]
            med_tau = int(np.median(tau_thr_all[idxs]))

            # Hotspots with stats + physical action
            hotspots = []
            for r in range(10):
                for tau in range(16):
                    va, vb = Sr[m_bd, r, tau], Sr[~m_bd, r, tau]
                    d_val = cohens_d_safe(va, vb)
                    try:
                        pv = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
                    except Exception:
                        pv = 1.0
                    hotspots.append({
                        "role_id": r,
                        "role_key": ROLE_KEYS[r],
                        "role_short": ROLE_SHORT[r],
                        "role_ja": ROLE_JA[r],
                        "tau": tau,
                        "phase": f"T{tau+1}",
                        "pre_throw": bool(tau <= med_tau),
                        "mean_bd": round(float(mean_bd[r, tau]), 4),
                        "mean_stop": round(float(mean_st[r, tau]), 4),
                        "delta_disc": round(float(delta_disc[r, tau]), 4),
                        "cohens_d": round(d_val, 3),
                        "p_val": round(pv, 5),
                    })
            hotspots_abs = sorted(hotspots, key=lambda h: abs(h["delta_disc"]), reverse=True)[:8]
            hotspots_pre = [h for h in sorted(hotspots, key=lambda h: h["delta_disc"], reverse=True) if h["pre_throw"]][:5]
            for h in hotspots_pre[:3]:
                h["phys_action"] = physical_action_at_role_phase(
                    X_tac_13[idxs], tac_names, role_ids[idxs], yc, h["role_id"], h["tau"]
                )

            # Twin-route counterfactual turning-point stats
            tp_roles = np.zeros(10, dtype=int)
            tp_phases = {pg["id"]: 0 for pg in PHASE_GROUPS}
            all_twins = [p for p in route_rep["twin_route_analysis"].get("top_pairs_by_family", {}).get(rc_id, [])]
            if not all_twins:
                tp_summary = {"n_pairs": 0}
            else:
                # Use full role maps
                S_all_r = aggregate_to_roles(S_target, role_ids)
                for p in all_twins:
                    diff_tw = S_all_r[int(p["bd_idx"])] - S_all_r[int(p["stop_idx"])]
                    tr, tt = np.unravel_index(np.argmax(diff_tw), diff_tw.shape)
                    tp_roles[int(tr)] += 1
                    for pg in PHASE_GROUPS:
                        if int(tt) in pg["taus"]:
                            tp_phases[pg["id"]] += 1
                            break
                tp_summary = {
                    "n_pairs": len(all_twins),
                    "top_role": ROLE_SHORT[int(np.argmax(tp_roles))],
                    "role_counts": {ROLE_KEYS[r]: int(tp_roles[r]) for r in range(10)},
                    "phase_counts": tp_phases,
                }

            per_concept[arch][rc_id] = {
                "variant": vk,
                "n": int(len(idxs)),
                "n_bd": int(yc.sum()),
                "median_tau_thr": med_tau,
                "cv_14_full_roc": round(roc14, 4),
                "cv_13_full_roc": round(roc13, 4),
                "cv_13_pre11_roc": round(roc_pre11, 4),
                "max_conservation_err": float(err13),
                "role_time_delta_disc": np.round(delta_disc, 4).tolist(),
                "role_time_mean_bd": np.round(mean_bd, 4).tolist(),
                "role_time_mean_stop": np.round(mean_st, 4).tolist(),
                "role_share_pct": role_share,
                "phase_share_pct": phase_share,
                "time_curve_pct": time_curve,
                "top_hotspots_abs": hotspots_abs,
                "top_hotspots_prethrow": hotspots_pre,
                "twin_turning_points": tp_summary,
            }
            if arch == "orig":
                h1 = hotspots_pre[0]
                print(f"  [{ri+1}/6] {rc_id:22s} [Orig {vk[:4]}] ROC14={roc14:.3f} ROC13={roc13:.3f} Pre11={roc_pre11:.3f} | #1 Pre: {h1['role_short']} @T{h1['tau']+1} (ΔS={h1['delta_disc']:+.3f}, d={h1['cohens_d']:+.2f})", flush=True)

    # Save compact NPZ for Port-8520 Web App
    npz_path = OUT_DIR / "play_st_attribution_2492.npz"
    np.savez_compressed(
        npz_path,
        S_orig=S_orig.astype(np.float16),
        S_sem=S_sem.astype(np.float16),
        role_id=role_ids.astype(np.int8),
        tau_thr=tau_thr_all.astype(np.int8),
        oof_logit_orig=oof_logit_orig.astype(np.float32),
        oof_logit_sem=oof_logit_sem.astype(np.float32),
    )

    rep: Dict = {
        "meta": {
            "n_all": int(N),
            "n_players_causal": 13,
            "ball_excluded": True,
            "max_err_orig": float(max_err_orig),
            "max_err_sem": float(max_err_sem),
            "global_roc13_orig": round(roc_og, 4),
            "global_roc13_sem": round(roc_sg, 4),
        },
        "role_labels": {
            "keys": ROLE_KEYS,
            "short": ROLE_SHORT,
            "ja": ROLE_JA,
        },
        "phase_groups": PHASE_GROUPS,
        "per_concept": per_concept,
        "figures": [],
    }

    print("[4/4] Generating 4 publication-grade attribution figures & saving JSON...")
    figs = generate_figures(rep, df_all, xy_arr, oy0, role_ids, S_orig, route_rep)
    rep["figures"] = figs

    rep_path = OUT_DIR / "route_spatiotemporal_attribution_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # Register figures in multi_metrics_11tactics.json
    mm_full = json.loads(MULTI_METRICS_PATH.read_text(encoding="utf-8"))
    existing = [fg for fg in mm_full["figures"] if not fg["key"].startswith("st_attr_fig")]
    mm_full["figures"] = existing + figs
    MULTI_METRICS_PATH.write_text(json.dumps(mm_full, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== COMPLETE in {time.time() - t_all:.1f}s -> {rep_path} ===")


def regen_figs_only() -> None:
    rep = json.loads((OUT_DIR / "route_spatiotemporal_attribution_report.json").read_text(encoding="utf-8"))
    z = np.load(LABELED_NPZ, allow_pickle=False)
    df_all = pd.read_csv(RD_CSV)
    route_rep = json.loads(ROUTE_REP_PATH.read_text(encoding="utf-8"))
    xy_arr = z["data"][:, :2].astype(np.float32) * float(z["xy_rms"])
    oy0 = z["origin_y0"].astype(np.float32)
    with np.load(OUT_DIR / "play_st_attribution_2492.npz", allow_pickle=False) as bz:
        S_orig = bz["S_orig"].astype(np.float32)
        role_ids = bz["role_id"].astype(np.int8)
    generate_figures(rep, df_all, xy_arr, oy0, role_ids, S_orig, route_rep)
    print("Regenerated st_attr_fig1..4.png cleanly!")


if __name__ == "__main__":
    import sys
    if "--figs-only" in sys.argv:
        regen_figs_only()
    else:
        main()
