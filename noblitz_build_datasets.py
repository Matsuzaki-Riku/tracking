"""
Build matched No-Blitz Developing Pass (`numberOfPassRushers <= 4`, `N = 2,492`) base tensors:
  1. `data/nfl_plays_T64_noblitz_arrived.npz`  : `ball_snap` -> `pass_arrived` (resampled T=64, V=14)
  2. `data/nfl_plays_T64_noblitz_prethrow.npz` : `ball_snap` -> `pass_forward` (resampled T=64, V=14)

Guarantees 1-to-1 play alignment (`game_ids`, `play_ids`, canonical 14-node ordering at `ball_snap`)
between `arrived` and `prethrow` so all downstream 5-Fold CV splits are 100% matched.
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from preprocess import (
    FIELD_LENGTH,
    FIELD_WIDTH,
    NUM_NODES,
    _mode_frame,
    fill_missing_frames,
    resample_sequence,
)


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
THROW_EVENTS = {"pass_forward", "pass_shovel"}


def extract_prethrow_single_play(
    rows: List[Tuple[int, float, float, float, str, str, str, str]],
    target_frames: int = 64,
) -> Tuple[np.ndarray, int, bool]:
    """
    Extract `ball_snap` -> `pass_forward` trajectory resampled to (3, target_frames, 14)
    using the exact same canonical node ordering at `ball_snap` as preprocess.py.
    Returns (seq_ctv_yards, prethrow_len, had_explicit_throw_event).
    """
    play_dir = rows[0][7]
    flip = play_dir == "left"

    entity_meta: Dict[str, Tuple[str, str]] = {}
    ent_rows: Dict[str, List[Tuple[int, float, float, float, str]]] = defaultdict(list)
    for fid, x, y, s, ev, nfl_id, pos, team, _ in rows:
        if flip:
            x = FIELD_LENGTH - x
            y = FIELD_WIDTH - y
        ent_id = "football" if team == "football" else nfl_id
        if ent_id not in entity_meta:
            entity_meta[ent_id] = (team, pos)
        ent_rows[ent_id].append((fid, x, y, s, ev))

    snap_fids = [fid for e in ent_rows for (fid, _, _, _, ev) in ent_rows[e] if ev == "ball_snap"]
    snap_frame = int(_mode_frame(snap_fids)) if snap_fids else min(r[0] for r in rows)

    ev_fids: Dict[str, List[int]] = defaultdict(list)
    max_frame = snap_frame
    for e in ent_rows:
        for fid, _, _, _, ev in ent_rows[e]:
            if fid > max_frame:
                max_frame = fid
            if ev and ev != "None":
                ev_fids[ev].append(fid)

    consensus_ev = {ev: int(_mode_frame(fs)) for ev, fs in ev_fids.items() if fs}
    throw_cands = [f for ev in THROW_EVENTS if (f := consensus_ev.get(ev)) is not None and f > snap_frame]
    had_throw = len(throw_cands) > 0

    if throw_cands:
        end_frame = min(throw_cands)
    else:
        # Fallback: 6 frames (0.6s) before arrival/end, keeping at least 12 post-snap frames
        arr_f = consensus_ev.get("pass_arrived", max_frame)
        end_frame = max(snap_frame + 12, arr_f - 6)
    end_frame = min(max_frame, max(snap_frame + 4, end_frame))

    team_entities: Dict[str, List[str]] = defaultdict(list)
    for ent_id, (team, _) in entity_meta.items():
        team_entities[team].append(ent_id)
    non_ball = [t for t in team_entities if t != "football"]
    t0, t1 = non_ball[0], non_ball[1]
    off_team, def_team = (t0, t1) if len(team_entities[t0]) == 6 else (t1, t0)

    post_len = max(2, end_frame - snap_frame + 1)
    ent_ids = list(entity_meta.keys())
    ent_to_tmp = {e: i for i, e in enumerate(ent_ids)}
    raw = np.zeros((len(ent_ids), post_len, 3), dtype=np.float32)
    valid = np.zeros((len(ent_ids), post_len), dtype=bool)

    for e_idx, ent_id in enumerate(ent_ids):
        for fid, x, y, s, _ in sorted(ent_rows[ent_id], key=lambda item: item[0]):
            if snap_frame <= fid <= end_frame:
                ti = fid - snap_frame
                raw[e_idx, ti] = (x, y, s)
                valid[e_idx, ti] = True
        if valid[e_idx].any():
            raw[e_idx] = fill_missing_frames(raw[e_idx], valid[e_idx])

    ball_idx = ent_to_tmp["football"]
    ox0 = float(raw[ball_idx, 0, 0])
    oy0 = float(raw[ball_idx, 0, 1])
    raw[:, :, 0] -= ox0
    raw[:, :, 1] -= oy0

    off_ents = team_entities[off_team]
    def_ents = team_entities[def_team]
    qb_cands = [e for e in off_ents if entity_meta[e][1] == "QB"]
    pool = qb_cands if qb_cands else off_ents
    qb_ent = min(pool, key=lambda e: float(raw[ent_to_tmp[e], 0, 0] ** 2 + raw[ent_to_tmp[e], 0, 1] ** 2))

    other_off = sorted(
        [e for e in off_ents if e != qb_ent],
        key=lambda e: (float(raw[ent_to_tmp[e], 0, 1]), float(raw[ent_to_tmp[e], 0, 0])),
    )
    sorted_def = sorted(
        def_ents,
        key=lambda e: (float(raw[ent_to_tmp[e], 0, 1]), float(raw[ent_to_tmp[e], 0, 0])),
    )
    ordered = ["football", qb_ent] + other_off + sorted_def
    assert len(ordered) == NUM_NODES
    order_idx = [ent_to_tmp[e] for e in ordered]

    seq_lvc = np.transpose(raw[order_idx], (1, 0, 2))
    seq_tvc = resample_sequence(seq_lvc, target_frames)
    seq_ctv = np.transpose(seq_tvc, (2, 0, 1)).astype(np.float32)
    return seq_ctv, post_len, had_throw


def main() -> None:
    t0 = time.time()
    dev_npz = np.load(BASE_DIR / "data/nfl_plays_T64_developing_pass.npz")
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")

    meta = pd.DataFrame({"gameId": dev_npz["game_ids"], "playId": dev_npz["play_ids"]}).merge(
        plays_df[["gameId", "playId", "numberOfPassRushers", "epa", "playResult", "passResult"]],
        on=["gameId", "playId"],
        how="left",
    )
    rushers = pd.to_numeric(meta["numberOfPassRushers"], errors="coerce").fillna(4.0).to_numpy()
    keep_mask = rushers <= 4.0
    keep_indices = np.flatnonzero(keep_mask)

    gids = dev_npz["game_ids"][keep_indices]
    pids = dev_npz["play_ids"][keep_indices]
    print(f"[noblitz_data] Filtered developing_pass {len(meta)} -> No-Blitz (rushers<=4) N={len(gids)} plays.")

    # 1. Save No-Blitz Arrived tensor (rescaled cleanly to its own RMS/mean/std, or preserving exact yard recovery)
    xy_rms_old = float(dev_npz["xy_rms"])
    s_mean_old = float(dev_npz["s_mean"])
    s_std_old = float(dev_npz["s_std"])

    arr_yards = dev_npz["data"][keep_indices].astype(np.float32).copy()
    arr_yards[:, 0:2] *= xy_rms_old
    arr_yards[:, 2] = arr_yards[:, 2] * s_std_old + s_mean_old

    arr_xy_rms = float(np.sqrt(np.mean(arr_yards[:, 0:2] ** 2)))
    arr_s_mean = float(np.mean(arr_yards[:, 2]))
    arr_s_std = float(np.std(arr_yards[:, 2]))

    arr_norm = arr_yards.copy()
    arr_norm[:, 0:2] /= arr_xy_rms + 1e-6
    arr_norm[:, 2] = (arr_norm[:, 2] - arr_s_mean) / (arr_s_std + 1e-6)

    out_arr = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
    np.savez_compressed(
        out_arr,
        data=arr_norm,
        game_ids=gids,
        play_ids=pids,
        orig_lengths=dev_npz["orig_lengths"][keep_indices],
        snap_frames=dev_npz["snap_frames"][keep_indices],
        origin_x0=dev_npz["origin_x0"][keep_indices],
        origin_y0=dev_npz["origin_y0"][keep_indices],
        xy_rms=np.float32(arr_xy_rms),
        s_mean=np.float32(arr_s_mean),
        s_std=np.float32(arr_s_std),
    )
    print(f"[noblitz_data] Saved arrived tensor {arr_norm.shape} (xy_rms={arr_xy_rms:.3f}) -> {out_arr}")

    # 2. Build No-Blitz Pre-Throw (`ball_snap` -> `pass_forward`) tensor in exact key order
    key_to_pos = {(int(g), int(p)): idx for idx, (g, p) in enumerate(zip(gids, pids))}
    plays_rows: Dict[Tuple[int, int], list] = defaultdict(list)
    src_csv = DATA_DIR / "tracking_openfield_developing_pass.csv"

    with src_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = (int(row["gameId"]), int(row["playId"]))
            if k in key_to_pos:
                plays_rows[k].append(
                    (
                        int(row["frameId"]),
                        float(row["x"]),
                        float(row["y"]),
                        float(row["s"]),
                        row["event"],
                        row["nflId"],
                        row["position"],
                        row["team"],
                        row["playDirection"],
                    )
                )

    pre_yards = np.empty((len(gids), 3, 64, NUM_NODES), dtype=np.float32)
    pre_lens = np.empty(len(gids), dtype=np.int32)
    explicit_cnt = 0

    for idx, (g, p) in enumerate(zip(gids, pids)):
        seq_ctv, plen, had_ev = extract_prethrow_single_play(plays_rows[(int(g), int(p))], target_frames=64)
        pre_yards[idx] = seq_ctv
        pre_lens[idx] = plen
        explicit_cnt += int(had_ev)

    pre_xy_rms = float(np.sqrt(np.mean(pre_yards[:, 0:2] ** 2)))
    pre_s_mean = float(np.mean(pre_yards[:, 2]))
    pre_s_std = float(np.std(pre_yards[:, 2]))

    pre_norm = pre_yards.copy()
    pre_norm[:, 0:2] /= pre_xy_rms + 1e-6
    pre_norm[:, 2] = (pre_norm[:, 2] - pre_s_mean) / (pre_s_std + 1e-6)

    out_pre = BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz"
    np.savez_compressed(
        out_pre,
        data=pre_norm,
        game_ids=gids,
        play_ids=pids,
        orig_lengths=pre_lens,
        snap_frames=dev_npz["snap_frames"][keep_indices],
        origin_x0=dev_npz["origin_x0"][keep_indices],
        origin_y0=dev_npz["origin_y0"][keep_indices],
        xy_rms=np.float32(pre_xy_rms),
        s_mean=np.float32(pre_s_mean),
        s_std=np.float32(pre_s_std),
    )
    print(
        f"[noblitz_data] Saved pre-throw tensor {pre_norm.shape} "
        f"(explicit pass_forward={explicit_cnt}/{len(gids)} [{explicit_cnt/len(gids)*100:.1f}%], "
        f"median len={int(np.median(pre_lens))} frames={np.median(pre_lens)*0.1:.1f}s, xy_rms={pre_xy_rms:.3f}) "
        f"in {time.time() - t0:.1f}s -> {out_pre}"
    )


if __name__ == "__main__":
    main()
