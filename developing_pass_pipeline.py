"""
Open-Field Developing Pass Pipeline (`developing_pass_pipeline.py`):

Builds on top of the sensor-cleaned Open-Field Thrown Pass dataset (N=4,142):
  - Formation      : `offenseFormation == "SHOTGUN"`
  - Dropback       : `typeDropback == "TRADITIONAL"`
  - Filter (1)     : Exclude Sacks & Penalties (`passResult in {"C", "I", "IN"}`, `penaltyCodes` is NaN)
  - Filter (2)     : Exclude Red Zone (`yards_to_endzone > 20`)
  - Filter (3)     : Exclude all 4 raw RFID sensor & frame-sync errors (N=4,163 -> 4,142)
  - Filter (4) NEW : Exclude Quick-Short Passes (`time_to_throw <= 2.2s` AND `air_yards <= 5.0yd`)
                     across BOTH Normal and Breakdown plays so post-catch YAC-driven quick screens /
                     checkdowns / hitches do not contaminate pre-arrival coverage breakdown analysis.
  - Time window    : `ball_snap` -> `pass_arrived` (resampled to T=64 / T_sem=16)

Total matched clean developing passes: 3,289 plays (623 Defensive Breakdowns = 18.9%, 2,666 Normal = 81.1%).

Outputs (newly saved without overwriting previous experiments):
  - Filtered CSV   : `/home/riku/data/nfl/tracking_openfield_developing_pass.csv`
  - Tensors        : `data/nfl_plays_T64_developing_pass.npz`, `data/nfl_tactical_graph_developing_pass.npz`
  - Checkpoint     : `checkpoints/semantic_satdgformer_developing_pass.pt` (default 120 epochs)
  - 4D Tensor      : `outputs/developing_pass/semantic_4d_tensor.npz` `(3289, 14, 16, 32)`
  - TULCA & UMAP VA: `outputs/developing_pass/tulca_va/`
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from preprocess import preprocess_dataset
from visualize_embeddings import (
    PASS_RESULT_LABELS,
    build_breakdown_series,
    prepare_categorical_series,
    scatter_categorical,
    scatter_continuous,
)


def extract_developing_pass_csv(
    openfield_npz: Path,
    source_openfield_csv: Path,
    out_csv: Path,
    max_quick_ttt_sec: float = 2.2,
    max_quick_air_yds: float = 5.0,
) -> int:
    """
    Exclude quick-short passes (`time_to_throw <= max_quick_ttt_sec` AND `air_yards <= max_quick_air_yds`)
    from the sensor-cleaned Open-Field Thrown Pass dataset.
    """
    t0 = time.time()
    tr = np.load(openfield_npz)
    gids = tr["game_ids"].astype(np.int64)
    pids = tr["play_ids"].astype(np.int64)
    post_lens = tr["orig_lengths"].astype(np.int32)
    X_yd = tr["data"].astype(np.float64) * float(tr["xy_rms"])
    air_yards = X_yd[:, 0, -1, 0]  # Ball x relative to LOS at arrival (yards)

    clean_keys_meta = {
        (int(g), int(p)): (int(plen), float(ay))
        for g, p, plen, ay in zip(gids, pids, post_lens, air_yards)
    }

    # Scan football rows in source_openfield_csv to get exact ball_snap and pass_forward/pass_shovel frames
    snap_frame_map: dict[tuple[int, int], int] = {}
    throw_frame_map: dict[tuple[int, int], int] = {}

    with source_openfield_csv.open("r", newline="") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            if row["team"] != "football":
                continue
            key = (int(row["gameId"]), int(row["playId"]))
            if key not in clean_keys_meta:
                continue
            ev = row["event"]
            if ev == "ball_snap":
                fid = int(row["frameId"])
                if key not in snap_frame_map or fid < snap_frame_map[key]:
                    snap_frame_map[key] = fid
            elif ev in ("pass_forward", "pass_shovel"):
                fid = int(row["frameId"])
                if key not in throw_frame_map or fid < throw_frame_map[key]:
                    throw_frame_map[key] = fid

    keep_keys: set[tuple[int, int]] = set()
    excluded_quick_short = 0
    for key, (plen, ay) in clean_keys_meta.items():
        sf = snap_frame_map.get(key)
        tf = throw_frame_map.get(key)
        if sf is not None and tf is not None and tf >= sf:
            ttt_sec = (tf - sf) * 0.1
        else:
            ttt_sec = max(0.5, plen * 0.1 - 0.6)

        if (ttt_sec <= max_quick_ttt_sec + 1e-6) and (ay <= max_quick_air_yds + 1e-6):
            excluded_quick_short += 1
        else:
            keep_keys.add(key)

    print(
        f"[developing_csv] From {len(clean_keys_meta):,} clean Open-Field plays, "
        f"excluded {excluded_quick_short:,} quick-short passes "
        f"(TTT <= {max_quick_ttt_sec:.1f}s & AirYards <= {max_quick_air_yds:.1f}yd) -> "
        f"keeping {len(keep_keys):,} developing pass plays."
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    kept_rows = 0
    matched_plays: set[tuple[int, int]] = set()

    with source_openfield_csv.open("r", newline="") as fin, out_csv.open("w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        gid_idx = header.index("gameId")
        pid_idx = header.index("playId")

        for row in reader:
            key = (int(row[gid_idx]), int(row[pid_idx]))
            if key in keep_keys:
                writer.writerow(row)
                kept_rows += 1
                matched_plays.add(key)

    print(
        f"[developing_csv] Wrote {kept_rows:,} rows ({len(matched_plays):,} plays) to {out_csv} "
        f"({out_csv.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )
    return len(matched_plays)


def run_step(cmd: list[str], desc: str) -> None:
    print(f"\n=== {desc} ===")
    print("Command:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def generate_developing_umap_tsne(
    sem_npz: Path,
    plays_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> None:
    print("\n=== Generating Developing Pass UMAP & t-SNE Visualization ===")
    d = np.load(sem_npz)
    X_sem_4d = d["X_semantic"].astype(np.float32)  # (N, 14, 16, 32)
    game_ids = d["game_ids"]
    play_ids = d["play_ids"]

    off_vec = X_sem_4d[:, 1:7, :, :].mean(axis=(1, 2))
    def_vec = X_sem_4d[:, 7:14, :, :].mean(axis=(1, 2))
    late_vec = X_sem_4d[:, 1:, 8:, :].mean(axis=(1, 2))
    X_play = StandardScaler().fit_transform(np.concatenate([off_vec, def_vec, late_vec], axis=1))

    plays_df = pd.read_csv(
        plays_csv,
        usecols=["gameId", "playId", "personnelO", "passResult", "epa", "playResult"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")

    umap_xy = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(X_play)
    pca_x = PCA(n_components=min(40, X_play.shape[1]), random_state=seed).fit_transform(X_play)
    tsne_xy = TSNE(n_components=2, perplexity=35.0, init="pca", learning_rate="auto", random_state=seed, n_jobs=-1).fit_transform(pca_x)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"Open-Field Developing Passes (No Quick-Short TTT<=2.2s & Air<=5yd, N={len(X_play):,}) — UMAP & t-SNE",
        fontsize=14.0,
        fontweight="bold",
        y=0.98,
    )

    bd_s, bd_order, _, _ = build_breakdown_series(meta)
    pass_s, pass_order = prepare_categorical_series(meta["passResult"], top_k=5, label_map=PASS_RESULT_LABELS)
    pers_o, pers_o_order = prepare_categorical_series(meta["personnelO"], top_k=5)
    epa_vals = pd.to_numeric(meta["epa"], errors="coerce").to_numpy()

    arr_bd = bd_s.to_numpy()
    for cat, col, sz, al in zip(bd_order, ["#4C72B0", "#D62728"], [6, 12], [0.30, 0.72]):
        m = arr_bd == cat
        axes[0, 0].scatter(
            umap_xy[m, 0], umap_xy[m, 1], s=sz, alpha=al, color=col,
            edgecolors="none", rasterized=True, label=f"{cat} ({int(m.sum())})",
        )
    axes[0, 0].set_title("UMAP — Defensive Breakdown", fontsize=12, fontweight="bold", pad=8)
    axes[0, 0].set_xlabel("UMAP-1", fontsize=10)
    axes[0, 0].set_ylabel("UMAP-2", fontsize=10)
    axes[0, 0].grid(True, linestyle="--", alpha=0.25)
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.88, markerscale=2.0)

    scatter_categorical(
        axes[0, 1], umap_xy, pass_s, pass_order,
        title="UMAP — Pass Result (Complete / Incomplete / INT)", xlabel="UMAP-1", ylabel="UMAP-2",
    )
    scatter_categorical(
        axes[1, 0], tsne_xy, pers_o, pers_o_order,
        title="t-SNE — Offensive Personnel", xlabel="t-SNE-1", ylabel="t-SNE-2",
    )
    scatter_continuous(
        axes[1, 1], tsne_xy, epa_vals,
        title="t-SNE — EPA (clipped to [-2.5, 2.5])",
        xlabel="t-SNE-1", ylabel="t-SNE-2",
        vmin=-2.5, vmax=2.5, cbar_label="Expected Points Added (EPA)",
    )

    out_png = out_dir / "5_developing_pass_umap_tsne.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


def main() -> None:
    base_dir = Path("/home/riku/SA_TDGFormer")
    parser = argparse.ArgumentParser(
        description="Run Open-Field Developing Pass (No Quick-Short TTT<=2.2s & Air<=5yd) Semantic SA-TDGFormer + TULCA pipeline."
    )
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--openfield-npz", type=Path, default=base_dir / "data/nfl_plays_T64_openfield_pass.npz")
    parser.add_argument("--source-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_shotgun_openfield_pass.csv"))
    parser.add_argument("--filtered-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_openfield_developing_pass.csv"))
    parser.add_argument("--plays-npz", type=Path, default=base_dir / "data/nfl_plays_T64_developing_pass.npz")
    parser.add_argument("--graph-npz", type=Path, default=base_dir / "data/nfl_tactical_graph_developing_pass.npz")
    parser.add_argument("--sem-npz", type=Path, default=base_dir / "outputs/developing_pass/semantic_4d_tensor.npz")
    parser.add_argument("--ckpt-path", type=Path, default=base_dir / "checkpoints/semantic_satdgformer_developing_pass.pt")
    parser.add_argument("--tulca-dir", type=Path, default=base_dir / "outputs/developing_pass/tulca_va")
    parser.add_argument("--max-quick-ttt", type=float, default=2.2)
    parser.add_argument("--max-quick-air", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--end-mode", type=str, default="pass_arrived", choices=["end", "pass_arrived"])
    args = parser.parse_args()

    t_all = time.time()
    py = sys.executable

    # Step 1: Extract 3,289 Open-Field Developing Pass CSV (excluding quick-short passes)
    extract_developing_pass_csv(
        args.openfield_npz,
        args.source_csv,
        args.filtered_csv,
        max_quick_ttt_sec=args.max_quick_ttt,
        max_quick_air_yds=args.max_quick_air,
    )

    # Step 2: Preprocess (`ball_snap` -> `pass_arrived`, T=64)
    preprocess_dataset(args.filtered_csv, args.plays_npz, target_frames=64, end_mode=args.end_mode)

    # Step 3: Build translation-invariant tactical graph
    run_step(
        [
            py, "-u", str(base_dir / "tactical_graph.py"),
            "--in-npz", str(args.plays_npz),
            "--out-npz", str(args.graph_npz),
        ],
        "Step 3: Build Developing Pass Tactical Relational Graph",
    )

    # Step 4: Train Semantic SA-TDGFormer SSL (120 epochs) & export 4th-order tensor
    run_step(
        [
            py, "-u", str(base_dir / "semantic_satdgformer.py"),
            "--graph-npz", str(args.graph_npz),
            "--out-npz", str(args.sem_npz),
            "--ckpt-path", str(args.ckpt_path),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
        ],
        f"Step 4: Train Developing Pass Semantic SA-TDGFormer SSL ({args.epochs} epochs) & Export 4th-Order Tensor",
    )

    # Step 5: Run 4th-order TULCA Comparative Analysis & Visual Analytics
    run_step(
        [
            py, "-u", str(base_dir / "tulca_analysis.py"),
            "--graph-npz", str(args.graph_npz),
            "--sem-npz", str(args.sem_npz),
            "--plays-csv", str(args.plays_csv),
            "--out-dir", str(args.tulca_dir),
        ],
        "Step 5: Run Developing Pass 4th-Order TULCA Comparative Analysis & UMAP VA",
    )

    # Step 6: Generate Developing Pass UMAP & t-SNE overview
    generate_developing_umap_tsne(args.sem_npz, args.plays_csv, args.tulca_dir)

    print(f"\n[developing_pass_pipeline] ALL STEPS COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
