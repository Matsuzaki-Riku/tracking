"""
Label NFL tracking data (All Plays N=9,941 & No-Blitz N=2,492) with geometric
offense/defense tactics + official `plays.csv` tactical columns.

Outputs (non-destructive, written to `data/tactic_labeled/`):
  - `play_tactic_labels_all9941.csv`
  - `play_tactic_labels_noblitz2492.csv`
  - `nfl_plays_T64_tactic_labeled.npz`
  - `nfl_plays_T64_noblitz_arrived_tactic_labeled.npz`
  - `tracking_all9941_tactic_labeled.csv`
  - `tracking_noblitz2492_tactic_labeled.csv`
  - `tactic_labeling_summary.json`
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
PLAYS_CSV = DATA_DIR / "plays.csv"
TRACKING_CSV = DATA_DIR / "tracking_filtered.csv"
OUT_DIR = BASE_DIR / "data/tactic_labeled"

OFF_FORM_ID_MAP = {
    "3x1_Trips": 0,
    "2x2_Balanced": 1,
    "Condensed_Bunch": 2,
    "Other": 3,
}
DEF_SHELL_ID_MAP = {
    "1High_Press (Cov1/P3)": 0,
    "1High_Off (Cov3)": 1,
    "2High_Press (Cov2)": 2,
    "2High_Off (Cov4/T2)": 3,
}
SHELL_2_ID_MAP = {
    "1-High": 0,
    "2-High": 1,
}

OFFICIAL_COLS = [
    "offenseFormation",
    "personnelO",
    "personnelD",
    "defendersInTheBox",
    "numberOfPassRushers",
    "typeDropback",
    "passResult",
    "playResult",
    "epa",
]


def classify_tactics_full(npz_path: Path, plays_df: pd.DataFrame) -> pd.DataFrame:
    """Exact geometric classification from `same_tactic_success_vs_failure_study.py` + official plays.csv cols."""
    z = np.load(npz_path)
    arr = z["data"].astype(np.float32).copy()
    arr[:, 0:2] *= float(z["xy_rms"])  # (N, 3, 64, 14) in yards relative to snap ball (0, 0)

    off_x0 = arr[:, 0, 0, 2:7]
    off_y0 = arr[:, 1, 0, 2:7]
    def_x0 = arr[:, 0, 0, 7:14]
    def_x12 = arr[:, 0, 12, 7:14]

    n_left0 = ((off_x0 > -3.0) & (off_y0 > 1.5)).sum(axis=1).astype(np.int64)
    n_right0 = ((off_x0 > -3.0) & (off_y0 < -1.5)).sum(axis=1).astype(np.int64)
    off_spread = off_y0.max(axis=1) - off_y0.min(axis=1)

    off_form = np.where(
        off_spread < 22.0,
        "Condensed_Bunch",
        np.where(
            ((n_left0 >= 3) & (n_right0 <= 1)) | ((n_right0 >= 3) & (n_left0 <= 1)),
            "3x1_Trips",
            np.where((n_left0 == 2) & (n_right0 == 2), "2x2_Balanced", "Other"),
        ),
    )

    n_deep12 = (def_x12 >= 11.0).sum(axis=1).astype(np.int64)
    cb_depth0 = 0.5 * (def_x0[:, 0] + def_x0[:, 6])  # boundary CBs: nodes 7 and 13
    def_shell = np.where(
        n_deep12 >= 2,
        np.where(cb_depth0 < 5.5, "2High_Press (Cov2)", "2High_Off (Cov4/T2)"),
        np.where(cb_depth0 < 5.5, "1High_Press (Cov1/P3)", "1High_Off (Cov3)"),
    )
    shell_2 = np.where(n_deep12 >= 2, "2-High", "1-High")

    # Unsupervised offensive route-concept clusters (K=4), mirrored so strong side is +y
    sign = np.where(n_left0 >= n_right0, 1.0, -1.0)[:, None]
    frames = [0, 12, 24, 36]
    feat_list = []
    for t in frames:
        feat_list.append(arr[:, 0, t, 2:7])
        feat_list.append(arr[:, 1, t, 2:7] * sign)
    F_route = StandardScaler().fit_transform(np.concatenate(feat_list, axis=1))
    km = KMeans(n_clusters=4, random_state=42, n_init=20).fit(F_route)
    cid = km.labels_

    mid_depth = arr[:, 0, 36, 2:7].mean(axis=1)
    c_stats = []
    for c in range(4):
        m = cid == c
        c_stats.append((c, float(off_spread[m].mean()), float(mid_depth[m].mean())))
    c_stats_sorted = sorted(c_stats, key=lambda x: x[1])
    route_names_map = {}
    med_dp = np.median([x[2] for x in c_stats])
    for rank, (c, _, dp) in enumerate(c_stats_sorted):
        if rank == 0:
            route_names_map[c] = f"Route_C{rank}(Tight/{dp:.1f}yd)"
        elif rank == 3:
            route_names_map[c] = f"Route_C{rank}(Wide/{dp:.1f}yd)"
        else:
            tag = "Vert" if dp >= med_dp else "Int"
            route_names_map[c] = f"Route_C{rank}({tag}/{dp:.1f}yd)"
    route_cluster = np.array([route_names_map[c] for c in cid])

    matchup_tactic = np.array([f"{o} x {s}" for o, s in zip(off_form, shell_2)])
    matchup_tactic_fine = np.array([f"{o} x {d}" for o, d in zip(off_form, def_shell)])

    df = pd.DataFrame(
        {
            "gameId": z["game_ids"].astype(np.int64),
            "playId": z["play_ids"].astype(np.int64),
            "off_form": off_form,
            "off_form_id": np.array([OFF_FORM_ID_MAP[v] for v in off_form], dtype=np.int64),
            "def_shell": def_shell,
            "def_shell_id": np.array([DEF_SHELL_ID_MAP[v] for v in def_shell], dtype=np.int64),
            "shell_2": shell_2,
            "shell_2_id": np.array([SHELL_2_ID_MAP[v] for v in shell_2], dtype=np.int64),
            "matchup_tactic": matchup_tactic,
            "matchup_tactic_fine": matchup_tactic_fine,
            "route_cluster": route_cluster,
            "off_spread0_yd": np.round(off_spread, 3).astype(np.float32),
            "cb_depth0_yd": np.round(cb_depth0, 3).astype(np.float32),
            "n_deep12": n_deep12,
            "n_left0": n_left0,
            "n_right0": n_right0,
        }
    )

    # Preserve exact NPZ play order on left merge
    df = df.merge(
        plays_df[["gameId", "playId"] + OFFICIAL_COLS],
        on=["gameId", "playId"],
        how="left",
        validate="1:1",
    )
    epa_num = pd.to_numeric(df["epa"], errors="coerce")
    pr_num = pd.to_numeric(df["playResult"], errors="coerce")
    df["is_breakdown"] = ((epa_num.fillna(0.0) >= 1.5) | (pr_num.fillna(0.0) >= 20.0)).astype(np.int64)
    return df


def save_labeled_npz(src_npz: Path, dst_npz: Path, labels_df: pd.DataFrame) -> None:
    """Save a non-destructive copy of src_npz with all tactic label arrays (pickle-free)."""
    z = np.load(src_npz)
    assert np.array_equal(z["game_ids"].astype(np.int64), labels_df["gameId"].to_numpy(np.int64))
    assert np.array_equal(z["play_ids"].astype(np.int64), labels_df["playId"].to_numpy(np.int64))

    out_dict: Dict[str, np.ndarray] = {k: z[k] for k in z.files}

    str_cols = [
        "off_form",
        "def_shell",
        "shell_2",
        "matchup_tactic",
        "matchup_tactic_fine",
        "route_cluster",
        "offenseFormation",
        "personnelO",
        "personnelD",
        "typeDropback",
        "passResult",
    ]
    int_cols = ["off_form_id", "def_shell_id", "shell_2_id", "n_deep12", "n_left0", "n_right0", "is_breakdown"]
    float_cols = ["off_spread0_yd", "cb_depth0_yd", "defendersInTheBox", "numberOfPassRushers", "playResult", "epa"]

    for col in str_cols:
        out_dict[col] = labels_df[col].fillna("").astype(str).to_numpy(dtype=str)
    for col in int_cols:
        out_dict[col] = pd.to_numeric(labels_df[col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    for col in float_cols:
        out_dict[col] = pd.to_numeric(labels_df[col], errors="coerce").to_numpy(dtype=np.float32)

    np.savez_compressed(dst_npz, **out_dict)


def stream_label_tracking_csv(labels_map: Dict[str, pd.DataFrame], out_paths: Dict[str, Path], chunksize: int = 500_000) -> Dict[str, Dict[str, int]]:
    """Stream tracking_filtered.csv once and write frame-level labeled CSVs for all scopes."""
    stats: Dict[str, Dict[str, int]] = {k: {"rows": 0} for k in labels_map}
    unique_sets: Dict[str, set] = {k: set() for k in labels_map}
    first_chunk: Dict[str, bool] = {k: True for k in labels_map}

    # Remove stale partial files if rerunning
    for p in out_paths.values():
        if p.exists():
            p.unlink()

    t0 = time.time()
    for ci, chunk in enumerate(pd.read_csv(TRACKING_CSV, chunksize=chunksize, low_memory=False)):
        chunk["gameId"] = chunk["gameId"].astype(np.int64)
        chunk["playId"] = chunk["playId"].astype(np.int64)

        for scope, ldf in labels_map.items():
            merged = chunk.merge(ldf, on=["gameId", "playId"], how="inner")
            if len(merged) == 0:
                continue
            merged.to_csv(
                out_paths[scope],
                mode="w" if first_chunk[scope] else "a",
                header=first_chunk[scope],
                index=False,
            )
            first_chunk[scope] = False
            stats[scope]["rows"] += int(len(merged))
            keys = zip(merged["gameId"].to_numpy(), merged["playId"].to_numpy())
            unique_sets[scope].update(keys)

        if (ci + 1) % 5 == 0:
            print(f"  processed {(ci + 1) * chunksize:,} tracking rows ({time.time() - t0:.1f}s)")

    for scope in labels_map:
        stats[scope]["unique_plays"] = len(unique_sets[scope])
    print(f"  finished streaming tracking CSV in {time.time() - t0:.1f}s")
    return stats


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plays_df = pd.read_csv(PLAYS_CSV)
    plays_df["gameId"] = plays_df["gameId"].astype(np.int64)
    plays_df["playId"] = plays_df["playId"].astype(np.int64)

    scopes = [
        ("all9941", BASE_DIR / "data/nfl_plays_T64.npz", "nfl_plays_T64_tactic_labeled.npz"),
        ("noblitz2492", BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz", "nfl_plays_T64_noblitz_arrived_tactic_labeled.npz"),
    ]

    labels_map: Dict[str, pd.DataFrame] = {}
    tracking_out_paths: Dict[str, Path] = {}
    summary: Dict = {"scopes": {}}

    for scope, src_npz, dst_npz_name in scopes:
        print(f"\n[{scope}] Classifying tactics from {src_npz.name} ...")
        ldf = classify_tactics_full(src_npz, plays_df)
        labels_map[scope] = ldf

        play_csv_path = OUT_DIR / f"play_tactic_labels_{scope}.csv"
        ldf.to_csv(play_csv_path, index=False)
        print(f"  saved play-level CSV: {play_csv_path} ({len(ldf):,} rows)")

        dst_npz_path = OUT_DIR / dst_npz_name
        save_labeled_npz(src_npz, dst_npz_path, ldf)
        print(f"  saved labeled NPZ:    {dst_npz_path} ({dst_npz_path.stat().st_size / 1e6:.1f} MB)")

        tracking_out_paths[scope] = OUT_DIR / f"tracking_{scope}_tactic_labeled.csv"

        ct = pd.crosstab(ldf["off_form"], ldf["def_shell"])
        summary["scopes"][scope] = {
            "n_plays": int(len(ldf)),
            "n_breakdowns": int(ldf["is_breakdown"].sum()),
            "play_csv": str(play_csv_path),
            "labeled_npz": str(dst_npz_path),
            "labeled_tracking_csv": str(tracking_out_paths[scope]),
            "off_form_counts": {str(k): int(v) for k, v in ldf["off_form"].value_counts().items()},
            "def_shell_counts": {str(k): int(v) for k, v in ldf["def_shell"].value_counts().items()},
            "shell_2_counts": {str(k): int(v) for k, v in ldf["shell_2"].value_counts().items()},
            "route_cluster_counts": {str(k): int(v) for k, v in ldf["route_cluster"].value_counts().items()},
            "offenseFormation_official_counts": {str(k): int(v) for k, v in ldf["offenseFormation"].fillna("MISSING").value_counts().items()},
            "crosstab_off_form_x_def_shell": {
                str(r): {str(c): int(ct.loc[r, c]) for c in ct.columns} for r in ct.index
            },
        }

    print("\n[Streaming] Joining tactic labels onto tracking_filtered.csv ...")
    trk_stats = stream_label_tracking_csv(labels_map, tracking_out_paths, chunksize=500_000)

    for scope in labels_map:
        p = tracking_out_paths[scope]
        summary["scopes"][scope]["tracking_rows"] = trk_stats[scope]["rows"]
        summary["scopes"][scope]["tracking_unique_plays"] = trk_stats[scope]["unique_plays"]
        summary["scopes"][scope]["tracking_csv_mb"] = round(p.stat().st_size / 1e6, 1)
        summary["scopes"][scope]["labeled_npz_mb"] = round(Path(summary["scopes"][scope]["labeled_npz"]).stat().st_size / 1e6, 1)
        summary["scopes"][scope]["play_csv_mb"] = round(Path(summary["scopes"][scope]["play_csv"]).stat().st_size / 1e6, 2)
        print(f"  [{scope}] tracking rows={trk_stats[scope]['rows']:,}, unique_plays={trk_stats[scope]['unique_plays']:,}, size={summary['scopes'][scope]['tracking_csv_mb']} MB")

    sum_path = OUT_DIR / "tactic_labeling_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved summary -> {sum_path} ({time.time() - t_start:.1f}s total)")


if __name__ == "__main__":
    main()
