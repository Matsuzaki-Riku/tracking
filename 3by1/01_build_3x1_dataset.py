#!/usr/bin/env python3
"""
Step 1: Build strictly isolated 3x1_Trips-only dataset, Trips-Side Canonicalized
tensors, perturbation benchmarks, and clean CSV exports inside `3by1/data/`.

Core Domain Innovation — Trips-Side Canonicalization (`Trips -> +y Left`):
- Inside `3x1_Trips` (N = 1,143), 497 plays have Trips on Left (+y) and 646 plays
  have Trips on Right (-y), with 0 ties.
- For the 646 Trips-Right plays, we mirror `y -> -y` across all 64 frames and
  14 nodes AND reverse offensive slots `2..6 -> [6,5,4,3,2]` and defensive slots
  `7..13 -> [13,12,11,10,9,8,7]` so that 100.0% of plays align onto identical
  Trips-specific roles:
    0: Ball
    1: QB
    2: Solo_X       (Backside / Weakside #1, 100% y < 0)
    3: RB_Back      (Backfield / RB)
    4: Trips_3_In   (Trips Inside Slot / TE, 100% y > 0)
    5: Trips_2_Mid  (Trips Middle Slot, 100% y > 0)
    6: Trips_1_Out  (Trips Outside WR, 100% y > 0)
    7: Def1_SoloCB  (Weakside Solo Cornerback)
    8: Def2_WeakLBS (Weakside LB / Safety)
    9: Def3_Mid1    (Box / Middle Defender 1)
   10: Def4_Mid2    (Box / Middle Defender 2)
   11: Def5_TripsApex (Trips Apex / Nickel)
   12: Def6_TripsSlotS (Trips Slot / Strong Safety)
   13: Def7_TripsOutCB (Trips Outside Cornerback)

- Normalization constants (`xy_rms`, `s_mean`, `s_std`) are recomputed STRICTLY
  on the 1,143 `3x1_Trips` plays (zero data leakage from other formations).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

OUT_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = OUT_ROOT.parent
DATA_DIR = OUT_ROOT / "data"
CKPT_DIR = OUT_ROOT / "checkpoints"
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"

SRC_NPZ = PARENT_ROOT / "data/tactic_labeled/nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"
SRC_CSV = PARENT_ROOT / "outputs/per_tactic_studio/route_disguise_cluster_study/noblitz2482_route_cluster_disguise.csv"

NODE_ROLES_TRIPS_CANON: List[str] = [
    "Ball",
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

OFF_PERM_REV = [6, 5, 4, 3, 2]
DEF_PERM_REV = [13, 12, 11, 10, 9, 8, 7]


def map_off_node(idx: int, flipped: bool) -> int:
    if flipped and 2 <= idx <= 6:
        return 8 - idx
    return idx


def map_def_node(idx: int, flipped: bool) -> int:
    if flipped and 7 <= idx <= 13:
        return 20 - idx
    return idx


def save_npz(
    path: Path,
    data_norm: np.ndarray,
    xy_rms: float,
    s_mean: float,
    s_std: float,
    src_z: Dict[str, np.ndarray],
    mask: np.ndarray,
    trips_is_right: np.ndarray,
    orientation_tag: str,
) -> None:
    payload = {
        "data": data_norm.astype(np.float32),
        "game_ids": src_z["game_ids"][mask],
        "play_ids": src_z["play_ids"][mask],
        "orig_lengths": src_z["orig_lengths"][mask],
        "snap_frames": src_z["snap_frames"][mask],
        "origin_x0": src_z["origin_x0"][mask],
        "origin_y0": src_z["origin_y0"][mask],
        "xy_rms": np.float32(xy_rms),
        "s_mean": np.float32(s_mean),
        "s_std": np.float32(s_std),
        "trips_is_right": trips_is_right.astype(np.int32),
        "orientation": np.array(orientation_tag),
        "off_form": src_z["off_form"][mask],
        "def_shell": src_z["def_shell"][mask],
        "shell_2": src_z["shell_2"][mask],
        "route_cluster": src_z["route_cluster"][mask],
        "offenseFormation": src_z["offenseFormation"][mask],
        "personnelO": src_z["personnelO"][mask],
        "personnelD": src_z["personnelD"][mask],
        "typeDropback": src_z["typeDropback"][mask],
        "passResult": src_z["passResult"][mask],
        "def_shell_id": src_z["def_shell_id"][mask],
        "shell_2_id": src_z["shell_2_id"][mask],
        "is_breakdown": src_z["is_breakdown"][mask],
        "playResult": src_z["playResult"][mask],
        "epa": src_z["epa"][mask],
    }
    np.savez_compressed(path, **payload)
    print(f"Saved {path.name}: shape={data_norm.shape}, size={path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-3x1-only",
        action="store_true",
        help="Rebuild derived NPZs/CSVs strictly from local 3by1/data/ (no parent directory required).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify source files and exit without writing.")
    args = parser.parse_args()

    for d in (DATA_DIR, CKPT_DIR, RES_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    use_local = args.from_3x1_only or not (SRC_NPZ.exists() and SRC_CSV.exists())
    if use_local:
        local_npz = DATA_DIR / "trips3x1_T64_original_orient.npz"
        local_meta = DATA_DIR / "trips3x1_plays_metadata.csv"
        assert local_npz.exists() and local_meta.exists(), (
            f"Standalone rebuild requires {local_npz.name} and {local_meta.name} inside 3by1/data/."
        )
        print("Mode: STANDALONE (rebuilding strictly from local 3by1/data/ without parent files)")
        z_obj = np.load(local_npz, allow_pickle=True)
        src_z = {k: z_obj[k] for k in z_obj.files}
        df_local = pd.read_csv(local_meta)
        mask = np.ones(len(df_local), dtype=bool)
        assert len(src_z["game_ids"]) == len(df_local), "Local NPZ/CSV length mismatch!"
        if args.dry_run:
            print(f"DRY-RUN OK: standalone sources valid (N={len(df_local)})")
            return
        df_all = df_local
        n_trips = int(len(df_local))
        print(f"Loaded local 3x1_Trips dataset: N = {n_trips}")
    else:
        if args.dry_run:
            print(f"DRY-RUN OK: parent master sources found ({SRC_NPZ.name}, {SRC_CSV.name})")
            return
        print("Mode: EXTRACT from parent master dataset")
        z_obj = np.load(SRC_NPZ, allow_pickle=True)
        src_z = {k: z_obj[k] for k in z_obj.files}
        df_all = pd.read_csv(SRC_CSV)

        assert np.array_equal(src_z["game_ids"], df_all["gameId"].values), "game_ids mismatch!"
        assert np.array_equal(src_z["play_ids"], df_all["playId"].values), "play_ids mismatch!"

        mask = src_z["off_form"] == "3x1_Trips"
        n_trips = int(mask.sum())
        assert n_trips == 1143, f"Expected 1143 3x1_Trips plays, got {n_trips}"
        print(f"Filtered strictly to 3x1_Trips: N = {n_trips}")

    # Reconstruct real-yard (x, y) and real speed from source normalization
    raw_sub = src_z["data"][mask].astype(np.float32)  # (N, 3, 64, 14)
    src_xy_rms = float(src_z["xy_rms"])
    src_s_mean = float(src_z["s_mean"])
    src_s_std = float(src_z["s_std"])

    xy_orig = raw_sub[:, 0:2, :, :] * src_xy_rms          # (N, 2, 64, 14)
    spd_orig = raw_sub[:, 2:3, :, :] * src_s_std + src_s_mean  # (N, 1, 64, 14)

    # Identify Trips side at snap (t = 0) relative to QB y
    y0 = xy_orig[:, 1, 0, :]  # (N, 14)
    off_dy = y0[:, 2:7] - y0[:, 1:2]
    n_left = (off_dy > 1.0).sum(axis=1)
    n_right = (off_dy < -1.0).sum(axis=1)
    assert int((n_left == n_right).sum()) == 0, "Unexpected tied Trips side!"

    flip = n_right > n_left  # True when Trips is on Right (-y)
    n_right_trips = int(flip.sum())
    n_left_trips = int((~flip).sum())
    print(f"Trips Side split: Left (+y) = {n_left_trips}, Right (-y) = {n_right_trips}")

    # Build Trips-Left Canonicalized coordinates (y -> -y & reverse off/def slots)
    xy_canon = xy_orig.copy()
    spd_canon = spd_orig.copy()

    xy_canon[flip, 1, :, :] *= -1.0
    xy_canon[flip, :, :, 2:7] = xy_canon[flip][:, :, :, OFF_PERM_REV]
    spd_canon[flip, :, :, 2:7] = spd_canon[flip][:, :, :, OFF_PERM_REV]
    xy_canon[flip, :, :, 7:14] = xy_canon[flip][:, :, :, DEF_PERM_REV]
    spd_canon[flip, :, :, 7:14] = spd_canon[flip][:, :, :, DEF_PERM_REV]

    # Geometry assertions on canonicalized 3x1_Trips
    y0_off_c = xy_canon[:, 1, 0, 2:7]
    y0_def_c = xy_canon[:, 1, 0, 7:14]
    assert np.all(np.diff(y0_off_c, axis=1) >= -1e-4), "Off_1..5 not ascending in y!"
    assert np.all(np.diff(y0_def_c, axis=1) >= -1e-4), "Def_1..7 not ascending in y!"
    frac_solo_neg = float((y0_off_c[:, 0] < 0).mean())
    frac_trips_pos = float((y0_off_c[:, 2:5] > 0).mean())
    print(
        f"Canonical check: Off_1 (Solo_X) y<0 = {frac_solo_neg*100:.2f}%, "
        f"Off_3..5 (Trips #3..#1) y>0 = {frac_trips_pos*100:.2f}%"
    )
    assert frac_solo_neg == 1.0, f"Expected 100% Solo_X y<0, got {frac_solo_neg}"
    assert frac_trips_pos == 1.0, f"Expected 100% Trips #3..#1 y>0, got {frac_trips_pos}"

    print("Mean snap (x, y) yd per Trips-canonical offense slot:")
    for slot_idx, role_name in zip(range(2, 7), NODE_ROLES_TRIPS_CANON[2:7]):
        mx = float(xy_canon[:, 0, 0, slot_idx].mean())
        my = float(xy_canon[:, 1, 0, slot_idx].mean())
        print(f"  node {slot_idx} ({role_name:11s}): x={mx:+6.2f} yd, y={my:+6.2f} yd")

    # Compute strictly 3x1_Trips-only normalization constants
    xy_rms_3x1 = float(np.sqrt(np.mean(xy_canon ** 2)))
    s_mean_3x1 = float(np.mean(spd_canon))
    s_std_3x1 = float(np.std(spd_canon) + 1e-8)
    print(
        f"3x1_Trips-only norm constants: xy_rms={xy_rms_3x1:.6f} (src={src_xy_rms:.6f}), "
        f"s_mean={s_mean_3x1:.6f}, s_std={s_std_3x1:.6f}"
    )

    data_orig_norm = np.concatenate(
        [xy_orig / xy_rms_3x1, (spd_orig - s_mean_3x1) / s_std_3x1], axis=1
    ).astype(np.float32)
    data_canon_norm = np.concatenate(
        [xy_canon / xy_rms_3x1, (spd_canon - s_mean_3x1) / s_std_3x1], axis=1
    ).astype(np.float32)

    # Perturbation test sets (strictly on 3x1_Trips canonical coords)
    # 1) Shift-only: constant +3.0 yd shift in both x and y across whole play
    xy_shift = xy_canon.copy()
    xy_shift[:, 0, :, :] += 3.0
    xy_shift[:, 1, :, :] += 3.0
    data_shift_norm = np.concatenate(
        [xy_shift / xy_rms_3x1, (spd_canon - s_mean_3x1) / s_std_3x1], axis=1
    ).astype(np.float32)

    # 2) Shift+Jitter: +3.0 yd random play shift + 0.5 yd Gaussian frame/node jitter (seed=42)
    rng = np.random.default_rng(42)
    play_shift = rng.normal(0.0, 3.0, size=(n_trips, 2, 1, 1)).astype(np.float32)
    node_jitter = rng.normal(0.0, 0.5, size=(n_trips, 2, 64, 14)).astype(np.float32)
    xy_sj = xy_canon + play_shift + node_jitter
    data_sj_norm = np.concatenate(
        [xy_sj / xy_rms_3x1, (spd_canon - s_mean_3x1) / s_std_3x1], axis=1
    ).astype(np.float32)

    save_npz(
        DATA_DIR / "trips3x1_T64_original_orient.npz",
        data_orig_norm, xy_rms_3x1, s_mean_3x1, s_std_3x1, src_z, mask, flip, "original_orient"
    )
    save_npz(
        DATA_DIR / "trips3x1_T64_trips_left_canonical.npz",
        data_canon_norm, xy_rms_3x1, s_mean_3x1, s_std_3x1, src_z, mask, flip, "trips_left_canonical"
    )
    save_npz(
        DATA_DIR / "trips3x1_T64_trips_left_shift3yd.npz",
        data_shift_norm, xy_rms_3x1, s_mean_3x1, s_std_3x1, src_z, mask, flip, "trips_left_shift3yd"
    )
    save_npz(
        DATA_DIR / "trips3x1_T64_trips_left_shift_jitter.npz",
        data_sj_norm, xy_rms_3x1, s_mean_3x1, s_std_3x1, src_z, mask, flip, "trips_left_shift_jitter"
    )

    # Also save 3x1_Trips-only metadata CSV with Trips-canonicalized route/target columns
    df_3x1 = df_all.loc[mask].copy().reset_index(drop=True)
    if "trips_idx" in df_3x1.columns:
        df_3x1 = df_3x1.drop(columns=["trips_idx"])
    df_3x1.insert(0, "trips_idx", np.arange(n_trips, dtype=int))
    df_3x1["trips_side"] = np.where(flip, "Right", "Left")
    df_3x1["was_mirrored"] = flip.astype(int)
    df_3x1["offenseFormation"] = src_z["offenseFormation"][mask]
    df_3x1["personnelO"] = src_z["personnelO"][mask]
    df_3x1["personnelD"] = src_z["personnelD"][mask]
    df_3x1["typeDropback"] = src_z["typeDropback"][mask]
    df_3x1["orig_lengths"] = src_z["orig_lengths"][mask].astype(int)

    # Canonicalize off1..off5 routes (reversed when mirrored)
    orig_rcols = ["off1_route", "off2_route", "off3_route", "off4_route", "off5_route"]
    canon_rcols = ["canon_off1_route", "canon_off2_route", "canon_off3_route", "canon_off4_route", "canon_off5_route"]
    rvals = df_3x1[orig_rcols].fillna("NONE").values.astype(str)
    rvals_c = rvals.copy()
    rvals_c[flip] = rvals[flip, ::-1]
    for j, cname in enumerate(canon_rcols):
        df_3x1[cname] = rvals_c[:, j]

    # Canonicalize target / nearest defender node indices
    targ_orig = df_3x1["targ_node"].fillna(-1).astype(int).values
    nn_thr_orig = df_3x1["nn_def_thr"].fillna(-1).astype(int).values
    nn_arr_orig = df_3x1["nn_def_arr"].fillna(-1).astype(int).values

    canon_targ = np.array([map_off_node(int(t), bool(f)) for t, f in zip(targ_orig, flip)], dtype=int)
    canon_nn_thr = np.array([map_def_node(int(t), bool(f)) for t, f in zip(nn_thr_orig, flip)], dtype=int)
    canon_nn_arr = np.array([map_def_node(int(t), bool(f)) for t, f in zip(nn_arr_orig, flip)], dtype=int)

    df_3x1["canon_targ_node"] = canon_targ
    df_3x1["canon_nn_def_thr"] = canon_nn_thr
    df_3x1["canon_nn_def_arr"] = canon_nn_arr

    role_map = {2: "Solo_X", 3: "RB_Back", 4: "Trips_3_In", 5: "Trips_2_Mid", 6: "Trips_1_Out"}
    side_map = {2: "Backside_SoloX", 3: "Backfield", 4: "Trips_Strong", 5: "Trips_Strong", 6: "Trips_Strong"}
    df_3x1["target_trips_role"] = [role_map.get(int(t), "Other") for t in canon_targ]
    df_3x1["target_side"] = [side_map.get(int(t), "Other") for t in canon_targ]

    # Productive vs Trap completion indicators
    pr = df_3x1["pass_result"].astype(str).values
    epa = df_3x1["epa"].astype(float).values
    df_3x1["is_productive_comp"] = np.where(pr == "C", (epa > 0.0).astype(int), -1)
    df_3x1["is_trap_comp"] = ((pr == "C") & (epa <= 0.0)).astype(int)

    meta_csv = DATA_DIR / "trips3x1_plays_metadata.csv"
    df_3x1.to_csv(meta_csv, index=False)
    print(f"Saved {meta_csv.name}: {df_3x1.shape}, size={meta_csv.stat().st_size / 1e6:.2f} MB")

    # Export Keyframes CSV: 1,143 plays x 3 keyframes (Snap, Throw, Arrival) x 14 nodes = 48,006 rows
    print("Exporting trips3x1_tracking_keyframes.csv...")
    t_thr = np.clip(df_3x1["t_throw_idx"].fillna(32).round().astype(int).values, 0, 63)
    y_orig_for_kf = xy_orig[:, 1, :, :].copy()
    # Permute y_orig_for_kf slots to align with Trips-canonical node order for side-by-side comparison
    y_orig_slot_aligned = y_orig_for_kf.copy()
    y_orig_slot_aligned[flip, :, 2:7] = y_orig_for_kf[flip][:, :, OFF_PERM_REV]
    y_orig_slot_aligned[flip, :, 7:14] = y_orig_for_kf[flip][:, :, DEF_PERM_REV]

    play_arange = np.arange(n_trips)
    kf_specs = [
        ("snap", np.zeros(n_trips, dtype=int)),
        ("throw", t_thr),
        ("arrival", np.full(n_trips, 63, dtype=int)),
    ]
    kf_frames = []
    node_ids_14 = np.arange(14, dtype=int)
    roles_14 = np.array(NODE_ROLES_TRIPS_CANON)
    for kf_name, f_idxs in kf_specs:
        x_kf = xy_canon[play_arange, 0, f_idxs, :]          # (N, 14)
        yc_kf = xy_canon[play_arange, 1, f_idxs, :]         # (N, 14)
        yo_kf = y_orig_slot_aligned[play_arange, f_idxs, :] # (N, 14)
        s_kf = spd_canon[play_arange, 0, f_idxs, :]         # (N, 14)
        is_tgt = (canon_targ[:, None] == node_ids_14[None, :]).astype(int)

        chunk = pd.DataFrame({
            "trips_idx": np.repeat(play_arange, 14),
            "gameId": np.repeat(df_3x1["gameId"].values, 14),
            "playId": np.repeat(df_3x1["playId"].values, 14),
            "keyframe": kf_name,
            "frame_idx": np.repeat(f_idxs, 14),
            "node_idx": np.tile(node_ids_14, n_trips),
            "node_role_trips_canon": np.tile(roles_14, n_trips),
            "x_yd": np.round(x_kf.reshape(-1), 4),
            "y_orig_yd": np.round(yo_kf.reshape(-1), 4),
            "y_trips_left_yd": np.round(yc_kf.reshape(-1), 4),
            "speed": np.round(s_kf.reshape(-1), 4),
            "is_target": is_tgt.reshape(-1),
            "trips_side": np.repeat(df_3x1["trips_side"].values, 14),
            "def_shell": np.repeat(df_3x1["def_shell"].values, 14),
            "disguise_key": np.repeat(df_3x1["disguise_key"].values, 14),
            "route_family_id": np.repeat(df_3x1["route_family_id"].values, 14),
            "is_breakdown": np.repeat(df_3x1["is_breakdown"].values, 14),
            "pass_result": np.repeat(df_3x1["pass_result"].values, 14),
            "epa": np.round(np.repeat(df_3x1["epa"].values, 14), 4),
        })
        kf_frames.append(chunk)

    df_kf = pd.concat(kf_frames, ignore_index=True)
    kf_csv = DATA_DIR / "trips3x1_tracking_keyframes.csv"
    df_kf.to_csv(kf_csv, index=False)
    print(f"Saved {kf_csv.name}: {df_kf.shape}, size={kf_csv.stat().st_size / 1e6:.2f} MB")

    # Export 16-phase canonical tracking CSV: 1,143 plays x 16 phases x 14 nodes = 256,032 rows
    print("Exporting trips3x1_tracking_16phases.csv...")
    xy_16 = xy_canon.reshape(n_trips, 2, 16, 4, 14).mean(axis=3)      # (N, 2, 16, 14)
    spd_16 = spd_canon.reshape(n_trips, 1, 16, 4, 14).mean(axis=3)    # (N, 1, 16, 14)
    x_16_f = np.transpose(xy_16[:, 0, :, :], (0, 1, 2)).reshape(-1)
    y_16_f = np.transpose(xy_16[:, 1, :, :], (0, 1, 2)).reshape(-1)
    s_16_f = spd_16[:, 0, :, :].reshape(-1)

    p_idx = np.tile(np.repeat(np.arange(16, dtype=int), 14), n_trips)
    df_16 = pd.DataFrame({
        "trips_idx": np.repeat(play_arange, 16 * 14),
        "gameId": np.repeat(df_3x1["gameId"].values, 16 * 14),
        "playId": np.repeat(df_3x1["playId"].values, 16 * 14),
        "phase_idx": p_idx,
        "frame_start": p_idx * 4,
        "frame_end": p_idx * 4 + 3,
        "node_idx": np.tile(node_ids_14, n_trips * 16),
        "node_role_trips_canon": np.tile(roles_14, n_trips * 16),
        "x_yd": np.round(x_16_f, 4),
        "y_trips_left_yd": np.round(y_16_f, 4),
        "speed": np.round(s_16_f, 4),
    })
    p16_csv = DATA_DIR / "trips3x1_tracking_16phases.csv"
    df_16.to_csv(p16_csv, index=False)
    print(f"Saved {p16_csv.name}: {df_16.shape}, size={p16_csv.stat().st_size / 1e6:.2f} MB")

    # Save compact dataset manifest JSON
    manifest = {
        "n_plays": n_trips,
        "n_trips_left": n_left_trips,
        "n_trips_right_mirrored": n_right_trips,
        "n_breakdown": int(df_3x1["is_breakdown"].sum()),
        "breakdown_rate": float(df_3x1["is_breakdown"].mean()),
        "n_disguised": int(df_3x1["is_disguised"].sum()),
        "xy_rms_3x1_only": xy_rms_3x1,
        "s_mean_3x1_only": s_mean_3x1,
        "s_std_3x1_only": s_std_3x1,
        "target_side_counts": {k: int(v) for k, v in df_3x1["target_side"].value_counts().items()},
        "target_trips_role_counts": {k: int(v) for k, v in df_3x1["target_trips_role"].value_counts().items()},
        "route_family_counts": {k: int(v) for k, v in df_3x1["route_family_id"].value_counts().items()},
        "def_shell_counts": {k: int(v) for k, v in df_3x1["def_shell"].value_counts().items()},
        "disguise_counts": {k: int(v) for k, v in df_3x1["disguise_key"].value_counts().items()},
        "node_roles_trips_canon": NODE_ROLES_TRIPS_CANON,
    }
    with open(DATA_DIR / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("Saved dataset_manifest.json")
    print("Target side counts:", manifest["target_side_counts"])
    print("Target role counts:", manifest["target_trips_role_counts"])


if __name__ == "__main__":
    main()
