"""
Preprocess NFL tracking data (/home/riku/data/nfl/tracking_filtered.csv)
into fixed-size spatio-temporal tensors (N, C=3, T=64, V=14) for SA-TDGFormer SSL.

Design choices:
  - Time window: From `ball_snap` to the end of each play, linearly resampled to T=64 frames.
  - Direction normalization: All plays standardized to attack left-to-right (`playDirection == "right"`).
    For `playDirection == "left"`, coordinates are rotated 180 deg around field center (60.0, 26.65).
  - Spatial centering: Coordinates (x, y) are centered at the football position at `ball_snap`.
  - Channels (C=3): (x_norm, y_norm, s_norm), where (x, y) share an isotropic spatial scale
    so 2D spatial augmentations (rotation/scaling/shear) remain physically consistent.
  - Canonical node ordering (V=14):
      0     : Football
      1     : Offense QB (or offense player closest to ball at snap if no QB listed)
      2..6  : Remaining 5 Offense players sorted by (y_snap, x_snap) ascending
      7..13 : 7 Defense players sorted by (y_snap, x_snap) ascending
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

FIELD_LENGTH = 120.0
FIELD_WIDTH = 53.3
NUM_NODES = 14


def resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linearly resample a sequence of shape (L, V, C) along axis 0 to (target_len, V, C).
    """
    orig_len, num_nodes, num_ch = seq.shape
    if orig_len == target_len:
        return seq.astype(np.float32, copy=False)
    if orig_len == 1:
        return np.repeat(seq, target_len, axis=0).astype(np.float32)

    src_t = np.linspace(0.0, 1.0, orig_len, dtype=np.float64)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float64)

    flat = seq.reshape(orig_len, num_nodes * num_ch)
    out = np.empty((target_len, num_nodes * num_ch), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(dst_t, src_t, flat[:, col])
    return out.reshape(target_len, num_nodes, num_ch)


def fill_missing_frames(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Fill occasional missing frames for a single entity along time.
    arr: (L, 3), valid: (L,) bool
    """
    if valid.all():
        return arr
    idx_valid = np.flatnonzero(valid)
    if len(idx_valid) == 0:
        return np.zeros_like(arr)
    if len(idx_valid) == 1:
        arr[:] = arr[idx_valid[0]]
        return arr
    idx_all = np.arange(len(valid), dtype=np.float64)
    for c in range(arr.shape[1]):
        arr[:, c] = np.interp(idx_all, idx_valid.astype(np.float64), arr[idx_valid, c])
    return arr


def process_single_play(
    rows: List[Tuple[int, float, float, float, str, str, str, str, str]],
    target_frames: int,
) -> Tuple[np.ndarray, int, int]:
    """
    Convert raw rows for one (gameId, playId) into (3, target_frames, 14) unnormalized array,
    plus (orig_post_snap_len, snap_frame_id).

    Row tuple: (frameId, x, y, s, event, nflId, position, team, playDirection)
    """
    # Determine play direction and snap frame
    play_dir = rows[0][8]
    flip = play_dir == "left"

    snap_frames = [r[0] for r in rows if r[4] == "ball_snap"]
    snap_frame = min(snap_frames) if snap_frames else min(r[0] for r in rows)

    # Identify all unique entities across the entire play so even entities missing at snap are included
    entity_meta: Dict[str, Tuple[str, str]] = {}  # ent_id -> (team, position)
    max_frame = snap_frame
    for r in rows:
        fid, _, _, _, _, nfl_id, pos, team, _ = r
        if fid > max_frame:
            max_frame = fid
        ent_id = "football" if team == "football" else nfl_id
        if ent_id not in entity_meta:
            entity_meta[ent_id] = (team, pos)

    # Separate teams: football (1), offense (6), defense (7)
    team_entities: Dict[str, List[str]] = defaultdict(list)
    for ent_id, (team, _) in entity_meta.items():
        team_entities[team].append(ent_id)

    non_ball_teams = [t for t in team_entities.keys() if t != "football"]
    if len(non_ball_teams) != 2:
        raise ValueError(f"Expected 2 non-ball teams, got {non_ball_teams}")

    t0, t1 = non_ball_teams[0], non_ball_teams[1]
    if len(team_entities[t0]) == 6 and len(team_entities[t1]) == 7:
        off_team, def_team = t0, t1
    elif len(team_entities[t1]) == 6 and len(team_entities[t0]) == 7:
        off_team, def_team = t1, t0
    else:
        # Fallback: identify offense team via QB presence
        has_qb_0 = any(entity_meta[e][1] == "QB" for e in team_entities[t0])
        off_team, def_team = (t0, t1) if has_qb_0 else (t1, t0)

    # Build post-snap dense arrays for every entity
    post_len = max_frame - snap_frame + 1
    ent_ids = list(entity_meta.keys())
    ent_to_tmp = {e: i for i, e in enumerate(ent_ids)}
    n_ent = len(ent_ids)

    raw = np.zeros((n_ent, post_len, 3), dtype=np.float32)
    valid = np.zeros((n_ent, post_len), dtype=bool)

    # Also track closest pre-snap fallback coordinates in case an entity is absent post-snap
    fallback_xy: Dict[str, Tuple[float, float, float]] = {}

    for r in rows:
        fid, x, y, s, _, nfl_id, _, team, _ = r
        if flip:
            x = FIELD_LENGTH - x
            y = FIELD_WIDTH - y
        ent_id = "football" if team == "football" else nfl_id
        if fid >= snap_frame:
            t_idx = fid - snap_frame
            e_idx = ent_to_tmp[ent_id]
            raw[e_idx, t_idx, 0] = x
            raw[e_idx, t_idx, 1] = y
            raw[e_idx, t_idx, 2] = s
            valid[e_idx, t_idx] = True
        else:
            fallback_xy[ent_id] = (x, y, s)

    for e_idx, ent_id in enumerate(ent_ids):
        if valid[e_idx].any():
            raw[e_idx] = fill_missing_frames(raw[e_idx], valid[e_idx])
        elif ent_id in fallback_xy:
            raw[e_idx, :, 0] = fallback_xy[ent_id][0]
            raw[e_idx, :, 1] = fallback_xy[ent_id][1]
            raw[e_idx, :, 2] = fallback_xy[ent_id][2]

    # Reference origin: football position at ball_snap (t_idx = 0)
    ball_idx = ent_to_tmp["football"]
    ball_x0 = float(raw[ball_idx, 0, 0])
    ball_y0 = float(raw[ball_idx, 0, 1])

    # Center x, y at ball_snap origin
    raw[:, :, 0] -= ball_x0
    raw[:, :, 1] -= ball_y0

    # Canonical node ordering:
    #   0: football
    #   1: QB (or offense player closest to ball at snap)
    #   2..6: remaining 5 offense players sorted by (y_snap, x_snap)
    #   7..13: 7 defense players sorted by (y_snap, x_snap)
    off_ents = team_entities[off_team]
    def_ents = team_entities[def_team]

    qb_candidates = [e for e in off_ents if entity_meta[e][1] == "QB"]
    if qb_candidates:
        qb_ent = min(
            qb_candidates,
            key=lambda e: float(raw[ent_to_tmp[e], 0, 0] ** 2 + raw[ent_to_tmp[e], 0, 1] ** 2),
        )
    else:
        qb_ent = min(
            off_ents,
            key=lambda e: float(raw[ent_to_tmp[e], 0, 0] ** 2 + raw[ent_to_tmp[e], 0, 1] ** 2),
        )

    other_off = sorted(
        [e for e in off_ents if e != qb_ent],
        key=lambda e: (float(raw[ent_to_tmp[e], 0, 1]), float(raw[ent_to_tmp[e], 0, 0])),
    )
    sorted_def = sorted(
        def_ents,
        key=lambda e: (float(raw[ent_to_tmp[e], 0, 1]), float(raw[ent_to_tmp[e], 0, 0])),
    )

    ordered_ents = ["football", qb_ent] + other_off + sorted_def
    if len(ordered_ents) != NUM_NODES:
        raise ValueError(f"Expected {NUM_NODES} entities, got {len(ordered_ents)}")

    # Gather into (post_len, V=14, C=3)
    order_indices = [ent_to_tmp[e] for e in ordered_ents]
    seq_lvc = np.transpose(raw[order_indices], (1, 0, 2))  # (L, 14, 3)

    # Resample to (T, 14, 3) -> transpose to (C=3, T, V=14)
    seq_tvc = resample_sequence(seq_lvc, target_frames)
    seq_ctv = np.transpose(seq_tvc, (2, 0, 1)).astype(np.float32)
    return seq_ctv, post_len, snap_frame


def preprocess_dataset(csv_path: Path, out_path: Path, target_frames: int = 64) -> None:
    t0 = time.time()
    print(f"[preprocess] Reading {csv_path} ...")

    # Stream rows grouped by (gameId, playId)
    plays_rows: Dict[Tuple[int, int], List[Tuple[int, float, float, float, str, str, str, str, str]]] = defaultdict(list)

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = int(row["gameId"])
            pid = int(row["playId"])
            fid = int(row["frameId"])
            x = float(row["x"])
            y = float(row["y"])
            s = float(row["s"])
            plays_rows[(gid, pid)].append(
                (fid, x, y, s, row["event"], row["nflId"], row["position"], row["team"], row["playDirection"])
            )

    play_keys = sorted(plays_rows.keys())
    num_plays = len(play_keys)
    print(f"[preprocess] Loaded {num_plays} plays in {time.time() - t0:.1f}s. Building tensors (T={target_frames}, V={NUM_NODES}) ...")

    data = np.empty((num_plays, 3, target_frames, NUM_NODES), dtype=np.float32)
    game_ids = np.empty(num_plays, dtype=np.int64)
    play_ids = np.empty(num_plays, dtype=np.int64)
    orig_lengths = np.empty(num_plays, dtype=np.int32)
    snap_frames = np.empty(num_plays, dtype=np.int32)

    for idx, key in enumerate(play_keys):
        seq_ctv, post_len, snap_fid = process_single_play(plays_rows[key], target_frames)
        data[idx] = seq_ctv
        game_ids[idx] = key[0]
        play_ids[idx] = key[1]
        orig_lengths[idx] = post_len
        snap_frames[idx] = snap_fid
        # Release memory incrementally
        del plays_rows[key]

    # Compute normalization statistics:
    # Keep x and y on a shared isotropic scale (RMS of x, y) so 2D rotations/scales are exact.
    # Normalize speed s by its mean & std.
    xy_rms = float(np.sqrt(np.mean(data[:, 0:2, :, :] ** 2)))
    s_mean = float(np.mean(data[:, 2, :, :]))
    s_std = float(np.std(data[:, 2, :, :]))

    data[:, 0:2, :, :] /= (xy_rms + 1e-6)
    data[:, 2, :, :] = (data[:, 2, :, :] - s_mean) / (s_std + 1e-6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        data=data,
        game_ids=game_ids,
        play_ids=play_ids,
        orig_lengths=orig_lengths,
        snap_frames=snap_frames,
        xy_rms=np.float32(xy_rms),
        s_mean=np.float32(s_mean),
        s_std=np.float32(s_std),
    )

    elapsed = time.time() - t0
    print(f"[preprocess] Done in {elapsed:.1f}s!")
    print(f"  Output: {out_path}")
    print(f"  Tensor shape: {data.shape} (N, C, T, V), dtype={data.dtype}")
    print(f"  Post-snap length min/median/max: {orig_lengths.min()} / {int(np.median(orig_lengths))} / {orig_lengths.max()}")
    print(f"  Normalization: xy_rms={xy_rms:.4f}, s_mean={s_mean:.4f}, s_std={s_std:.4f}")
    print(f"  Normalized stats per channel -> mean: {data.mean(axis=(0, 2, 3))}, std: {data.std(axis=(0, 2, 3))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess NFL tracking CSV into SA-TDGFormer tensors.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("/home/riku/data/nfl/tracking_filtered.csv"),
        help="Input filtered tracking CSV path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/riku/SA_TDGFormer/data/nfl_plays_T64.npz"),
        help="Output .npz dataset path",
    )
    parser.add_argument("--frames", type=int, default=64, help="Fixed resampled frame count T")
    args = parser.parse_args()
    preprocess_dataset(args.csv, args.out, target_frames=args.frames)


if __name__ == "__main__":
    main()
