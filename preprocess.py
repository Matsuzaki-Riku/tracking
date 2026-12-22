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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


ARRIVAL_EVENTS = {"pass_arrived"}
OUTCOME_FALLBACK_EVENTS = {
    "pass_outcome_caught",
    "pass_outcome_incomplete",
    "pass_outcome_interception",
    "pass_outcome_touchdown",
}
SACK_FALLBACK_EVENTS = {"qb_sack", "qb_strip_sack", "pass_shovel"}


def _mode_frame(frames: List[int]) -> Optional[int]:
    if not frames:
        return None
    counts = Counter(frames)
    best_cnt = max(counts.values())
    return min(f for f, c in counts.items() if c == best_cnt)


def process_single_play(
    rows: List[Tuple[int, float, float, float, str, str, str, str, str]],
    target_frames: int,
    end_mode: str = "end",
) -> Tuple[np.ndarray, int, int, float, float, bool, str]:
    """
    Convert raw rows for one (gameId, playId) into (3, target_frames, 14) unnormalized array,
    plus (orig_post_snap_len, snap_frame_id, origin_x0, origin_y0, is_ball_glitch, glitch_reason).

    end_mode:
      - "end"          : ball_snap -> end of play
      - "pass_arrived" : ball_snap -> pass_arrived / immediate catch-or-incomplete outcome (no YAC)

    Row tuple: (frameId, x, y, s, event, nflId, position, team, playDirection)
    """
    play_dir = rows[0][8]
    flip = play_dir == "left"

    # Group rows per entity and identify dense-tracked vs sparse event-only entities
    entity_meta: Dict[str, Tuple[str, str]] = {}
    ent_rows: Dict[str, List[Tuple[int, float, float, float, str]]] = defaultdict(list)
    for r in rows:
        fid, x, y, s, ev, nfl_id, pos, team, _ = r
        if flip:
            x = FIELD_LENGTH - x
            y = FIELD_WIDTH - y
        ent_id = "football" if team == "football" else nfl_id
        if ent_id not in entity_meta:
            entity_meta[ent_id] = (team, pos)
        ent_rows[ent_id].append((fid, x, y, s, ev))

    counts_list = [len(v) for v in ent_rows.values()]
    median_cnt = int(np.median(counts_list)) if counts_list else 1
    dense_thresh = max(8, int(median_cnt * 0.5))
    dense_ents = {e for e, rlist in ent_rows.items() if len(rlist) >= dense_thresh}
    if not dense_ents:
        dense_ents = set(ent_rows.keys())

    # 1. Consensus snap_frame across dense-tracked entities (immune to single-entity truncated rows)
    dense_snap_fids = [
        fid for e in dense_ents for (fid, _, _, _, ev) in ent_rows[e] if ev == "ball_snap"
    ]
    if dense_snap_fids:
        snap_frame = int(_mode_frame(dense_snap_fids))
    else:
        all_snap_fids = [fid for e in ent_rows for (fid, _, _, _, ev) in ent_rows[e] if ev == "ball_snap"]
        snap_frame = int(_mode_frame(all_snap_fids)) if all_snap_fids else min(r[0] for r in rows)

    # 2. Per-entity frameId shift synchronization (fixes plays where football/player frameId is offset)
    ent_shift: Dict[str, int] = {}
    for e in dense_ents:
        e_snaps = [fid for (fid, _, _, _, ev) in ent_rows[e] if ev == "ball_snap"]
        ent_shift[e] = (snap_frame - min(e_snaps)) if e_snaps else 0

    # Build consensus event -> frameId table from aligned dense entities
    ev_fids_by_name: Dict[str, List[int]] = defaultdict(list)
    max_frame = snap_frame
    for e in dense_ents:
        sh = ent_shift[e]
        for fid, _, _, _, ev in ent_rows[e]:
            afid = fid + sh
            if afid > max_frame:
                max_frame = afid
            if ev and ev != "None":
                ev_fids_by_name[ev].append(afid)

    consensus_ev_frame: Dict[str, int] = {
        ev: int(_mode_frame(fids)) for ev, fids in ev_fids_by_name.items() if fids
    }

    # 3. Determine end_frame
    if end_mode == "pass_arrived":
        arr_cands = [f for ev in ARRIVAL_EVENTS if (f := consensus_ev_frame.get(ev)) is not None and f > snap_frame]
        out_cands = [f for ev in OUTCOME_FALLBACK_EVENTS if (f := consensus_ev_frame.get(ev)) is not None and f > snap_frame]
        sk_cands = [f for ev in SACK_FALLBACK_EVENTS if (f := consensus_ev_frame.get(ev)) is not None and f > snap_frame]

        arr_f = min(arr_cands) if arr_cands else None
        out_f = min(out_cands) if out_cands else None
        sk_f = min(sk_cands) if sk_cands else None

        # Include up to pass_outcome_* when it occurs within 8 frames (0.8s) of pass_arrived
        # so RFID ball flight lag does not cut the trajectory 4-8 yards short of the receiver, while still excluding YAC.
        if arr_f is not None and out_f is not None and 0 < (out_f - arr_f) <= 8:
            end_frame = out_f
        elif arr_f is not None:
            end_frame = arr_f
        elif out_f is not None:
            end_frame = out_f
        elif sk_f is not None:
            end_frame = sk_f
        else:
            end_frame = max_frame
    else:
        end_frame = max_frame

    if end_frame < snap_frame:
        end_frame = max_frame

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
        has_qb_0 = any(entity_meta[e][1] == "QB" for e in team_entities[t0])
        off_team, def_team = (t0, t1) if has_qb_0 else (t1, t0)

    # 4. Build post-snap dense arrays [snap_frame, end_frame]
    post_len = max(1, end_frame - snap_frame + 1)
    ent_ids = list(entity_meta.keys())
    ent_to_tmp = {e: i for i, e in enumerate(ent_ids)}
    n_ent = len(ent_ids)

    raw = np.zeros((n_ent, post_len, 3), dtype=np.float32)
    valid = np.zeros((n_ent, post_len), dtype=bool)
    fallback_xy: Dict[str, Tuple[float, float, float]] = {}

    for e_idx, ent_id in enumerate(ent_ids):
        if ent_id in dense_ents:
            sh = ent_shift[ent_id]
            for fid, x, y, s, _ in sorted(ent_rows[ent_id], key=lambda item: item[0]):
                afid = fid + sh
                if afid > end_frame:
                    continue
                if afid >= snap_frame:
                    t_idx = afid - snap_frame
                    raw[e_idx, t_idx, 0] = x
                    raw[e_idx, t_idx, 1] = y
                    raw[e_idx, t_idx, 2] = s
                    valid[e_idx, t_idx] = True
                else:
                    fallback_xy[ent_id] = (x, y, s)
        else:
            # Sparse event-only entity: place known event coordinates at consensus event frames & interpolate
            placed_any = False
            for fid, x, y, s, ev in sorted(ent_rows[ent_id], key=lambda item: item[0]):
                afid = consensus_ev_frame.get(ev, snap_frame if fid == 1 else None)
                if afid is None:
                    continue
                t_idx = min(post_len - 1, max(0, afid - snap_frame))
                raw[e_idx, t_idx, 0] = x
                raw[e_idx, t_idx, 1] = y
                raw[e_idx, t_idx, 2] = s
                valid[e_idx, t_idx] = True
                placed_any = True
            if not placed_any and ent_rows[ent_id]:
                _, x, y, s, _ = ent_rows[ent_id][0]
                fallback_xy[ent_id] = (x, y, s)

        if valid[e_idx].any():
            raw[e_idx] = fill_missing_frames(raw[e_idx], valid[e_idx])
            if ent_id not in dense_ents and post_len > 1:
                # Recompute speed from interpolated trajectory (10 Hz) when sparse rows had s=0
                dx = np.gradient(raw[e_idx, :, 0]) * 10.0
                dy = np.gradient(raw[e_idx, :, 1]) * 10.0
                raw[e_idx, :, 2] = np.hypot(dx, dy).astype(np.float32)
        elif ent_id in fallback_xy:
            raw[e_idx, :, 0] = fallback_xy[ent_id][0]
            raw[e_idx, :, 1] = fallback_xy[ent_id][1]
            raw[e_idx, :, 2] = fallback_xy[ent_id][2]

    # 5. Detect ALL raw sensor & recording defects in NFL tracking data:
    #   (a) sideline_ball    : Spare football on sideline bench tracked instead of game ball
    #   (b) frozen_ball      : Football RFID chip frozen (<1.5yd path during pass play)
    #   (c) frame_sync_error : Incomplete/missing entity frames or inconsistent ball_snap frameId across entities
    #   (d) frozen_player    : Dead player RFID chip (<0.25yd movement over >=18 post-snap frames on non-spike play)
    ball_idx = ent_to_tmp["football"]
    ball_x0 = float(raw[ball_idx, 0, 0])
    ball_y0 = float(raw[ball_idx, 0, 1])

    off_ents = team_entities[off_team]
    def_ents = team_entities[def_team]
    off_snap_x = [float(raw[ent_to_tmp[e], 0, 0]) for e in off_ents]
    off_snap_y = [float(raw[ent_to_tmp[e], 0, 1]) for e in off_ents]
    min_off_snap_d = min(float(np.hypot(ox - ball_x0, oy - ball_y0)) for ox, oy in zip(off_snap_x, off_snap_y))

    ball_path = float(np.sum(np.hypot(np.diff(raw[ball_idx, :, 0]), np.diff(raw[ball_idx, :, 1])))) if post_len > 1 else 0.0
    has_pass_ev = any(
        ev in consensus_ev_frame
        for ev in (
            "pass_forward",
            "pass_arrived",
            "pass_outcome_caught",
            "pass_outcome_incomplete",
            "pass_outcome_interception",
            "pass_outcome_touchdown",
        )
    )

    all_snap_fids_check = [fid for e in ent_rows for (fid, _, _, _, ev) in ent_rows[e] if ev == "ball_snap"]
    frame_sync_glitch = (
        (len(counts_list) != NUM_NODES)
        or (min(counts_list) != max(counts_list))
        or (len(set(all_snap_fids_check)) > 1)
        or (len(all_snap_fids_check) > 0 and len(all_snap_fids_check) != NUM_NODES)
    )

    sideline_glitch = (ball_y0 < 0.5) or (ball_y0 > FIELD_WIDTH - 0.5) or (min_off_snap_d > 8.5)
    frozen_glitch = (post_len >= 18) and has_pass_ev and (ball_path < 1.5)

    frozen_player_glitch = False
    if post_len >= 18 and ("qb_spike" not in consensus_ev_frame):
        for e in off_ents + def_ents:
            pi = ent_to_tmp[e]
            p_path = float(np.sum(np.hypot(np.diff(raw[pi, :, 0]), np.diff(raw[pi, :, 1]))))
            if p_path < 0.25:
                frozen_player_glitch = True
                break

    is_ball_glitch = sideline_glitch or frozen_glitch or frame_sync_glitch or frozen_player_glitch
    if sideline_glitch:
        glitch_reason = "sideline_ball"
    elif frozen_glitch:
        glitch_reason = "frozen_ball"
    elif frame_sync_glitch:
        glitch_reason = "frame_sync_error"
    elif frozen_player_glitch:
        glitch_reason = "frozen_player"
    else:
        glitch_reason = ""

    # Safe reference origin: never center players on a sideline bench spare ball
    if sideline_glitch:
        origin_x0 = float(np.max(off_snap_x))
        origin_y0 = float(np.median(off_snap_y))
    else:
        origin_x0 = ball_x0
        origin_y0 = ball_y0

    raw[:, :, 0] -= origin_x0
    raw[:, :, 1] -= origin_y0

    # Canonical node ordering:
    #   0: football
    #   1: QB (or offense player closest to snap origin)
    #   2..6: remaining 5 offense players sorted by (y_snap, x_snap)
    #   7..13: 7 defense players sorted by (y_snap, x_snap)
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

    order_indices = [ent_to_tmp[e] for e in ordered_ents]
    seq_lvc = np.transpose(raw[order_indices], (1, 0, 2))  # (L, 14, 3)

    seq_tvc = resample_sequence(seq_lvc, target_frames)
    seq_ctv = np.transpose(seq_tvc, (2, 0, 1)).astype(np.float32)
    return seq_ctv, post_len, snap_frame, origin_x0, origin_y0, is_ball_glitch, glitch_reason


def preprocess_dataset(
    csv_path: Path,
    out_path: Path,
    target_frames: int = 64,
    end_mode: str = "end",
    drop_ball_glitches: bool = True,
) -> None:
    t0 = time.time()
    print(f"[preprocess] Reading {csv_path} (end_mode='{end_mode}', drop_ball_glitches={drop_ball_glitches}) ...")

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
    num_plays_raw = len(play_keys)
    print(f"[preprocess] Loaded {num_plays_raw} plays in {time.time() - t0:.1f}s. Building tensors (T={target_frames}, V={NUM_NODES}) ...")

    seq_list: List[np.ndarray] = []
    gids_list: List[int] = []
    pids_list: List[int] = []
    olen_list: List[int] = []
    snap_list: List[int] = []
    ox_list: List[float] = []
    oy_list: List[float] = []
    dropped_glitches: List[Tuple[int, int, str]] = []

    for key in play_keys:
        seq_ctv, post_len, snap_fid, ox0, oy0, is_glitch, reason = process_single_play(
            plays_rows[key], target_frames, end_mode=end_mode
        )
        del plays_rows[key]
        if is_glitch and drop_ball_glitches:
            dropped_glitches.append((key[0], key[1], reason))
            continue
        seq_list.append(seq_ctv)
        gids_list.append(key[0])
        pids_list.append(key[1])
        olen_list.append(post_len)
        snap_list.append(snap_fid)
        ox_list.append(ox0)
        oy_list.append(oy0)

    if dropped_glitches:
        by_reason = Counter(r for _, _, r in dropped_glitches)
        print(
            f"[preprocess] Excluded {len(dropped_glitches)} plays with corrupted raw RFID ball tracking "
            f"{dict(by_reason)}; sample={dropped_glitches[:6]}"
        )

    data = np.stack(seq_list, axis=0).astype(np.float32)
    game_ids = np.array(gids_list, dtype=np.int64)
    play_ids = np.array(pids_list, dtype=np.int64)
    orig_lengths = np.array(olen_list, dtype=np.int32)
    snap_frames = np.array(snap_list, dtype=np.int32)
    origin_x0 = np.array(ox_list, dtype=np.float32)
    origin_y0 = np.array(oy_list, dtype=np.float32)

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
        origin_x0=origin_x0,
        origin_y0=origin_y0,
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
    parser.add_argument(
        "--end-mode",
        type=str,
        default="end",
        choices=["end", "pass_arrived"],
        help="Time window endpoint: 'end' (end of play) or 'pass_arrived' (pass arrival / outcome, no YAC)",
    )
    parser.add_argument(
        "--keep-ball-glitches",
        action="store_true",
        help="Keep plays with defective raw RFID ball tracking (still centers safely on offense origin)",
    )
    args = parser.parse_args()
    preprocess_dataset(
        args.csv,
        args.out,
        target_frames=args.frames,
        end_mode=args.end_mode,
        drop_ball_glitches=not args.keep_ball_glitches,
    )


if __name__ == "__main__":
    main()
