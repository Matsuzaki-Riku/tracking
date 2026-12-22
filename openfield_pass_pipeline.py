"""
Open-Field Thrown Pass Pipeline (`openfield_pass_pipeline.py`):

Applies the refined tactical filter on top of SHOTGUN + TRADITIONAL (`ball_snap` -> `pass_arrived`):
  - Formation      : `offenseFormation == "SHOTGUN"`
  - Dropback       : `typeDropback == "TRADITIONAL"`
  - Filter (1)     : Exclude Sacks & Penalties -> `passResult in {"C", "I", "IN"}` and `penaltyCodes` is NaN
  - Filter (2)     : Exclude Red Zone -> distance to opponent endzone > 20 yards (`yds_to_endzone > 20`)
  - Time window    : `ball_snap` -> `pass_arrived` (excludes post-catch YAC, resampled to T=64 / T_sem=16)

Total matched tracked plays: 4,163 plays (702 Defensive Breakdowns = 16.9%, 3,461 Normal = 83.1%).

Outputs (newly saved without overwriting previous experiments):
  - Filtered CSV   : `/home/riku/data/nfl/tracking_shotgun_openfield_pass.csv`
  - Tensors        : `data/nfl_plays_T64_openfield_pass.npz`, `data/nfl_tactical_graph_openfield_pass.npz`
  - Checkpoint     : `checkpoints/semantic_satdgformer_openfield_pass.pt` (default 120 epochs)
  - 4D Tensor      : `outputs/openfield_pass/semantic_4d_tensor.npz` `(4163, 14, 16, 32)`
  - TULCA & UMAP VA: `outputs/openfield_pass/tulca_va/`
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


def compute_yards_to_endzone(df: pd.DataFrame) -> np.ndarray:
    """Compute distance (1..99 yards) from line of scrimmage to opponent's endzone."""
    yl = pd.to_numeric(df["yardlineNumber"], errors="coerce").fillna(50.0).to_numpy()
    same_side = (df["possessionTeam"].astype(str) == df["yardlineSide"].astype(str)).to_numpy()
    dist = np.where(same_side, 100.0 - yl, yl)
    dist = np.where(yl == 50.0, 50.0, dist)
    return dist


def extract_openfield_pass_csv(
    plays_csv: Path,
    source_tracking_csv: Path,
    out_csv: Path,
) -> int:
    """
    Filter tracking CSV to keep strictly:
      - offenseFormation == 'SHOTGUN'
      - typeDropback == 'TRADITIONAL'
      - passResult in {'C', 'I', 'IN'} (no Sacks)
      - penaltyCodes is null (no Penalties)
      - yards_to_endzone > 20 (no Red Zone)
    """
    t0 = time.time()
    plays_df = pd.read_csv(
        plays_csv,
        usecols=[
            "gameId",
            "playId",
            "offenseFormation",
            "typeDropback",
            "passResult",
            "penaltyCodes",
            "possessionTeam",
            "yardlineSide",
            "yardlineNumber",
        ],
    )
    yds_to_ez = compute_yards_to_endzone(plays_df)

    cond = (
        (plays_df["offenseFormation"].astype(str).str.upper() == "SHOTGUN")
        & (plays_df["typeDropback"].astype(str).str.upper() == "TRADITIONAL")
        & (plays_df["passResult"].isin(["C", "I", "IN"]))
        & (plays_df["penaltyCodes"].isna())
        & (yds_to_ez > 20.0)
    )

    sub_df = plays_df[cond]
    valid_keys = set(zip(sub_df["gameId"].astype(int), sub_df["playId"].astype(int)))
    print(
        f"[openfield_csv] Selected {len(valid_keys):,} plays from {plays_csv.name} "
        f"(SHOTGUN + TRADITIONAL, Thrown Pass C/I/IN, No Penalty, Open-Field >20yd to EZ)"
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    kept_rows = 0
    matched_plays = set()

    with source_tracking_csv.open("r", newline="") as fin, out_csv.open("w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)

        gid_idx = header.index("gameId")
        pid_idx = header.index("playId")

        for row in reader:
            key = (int(row[gid_idx]), int(row[pid_idx]))
            if key in valid_keys:
                writer.writerow(row)
                kept_rows += 1
                matched_plays.add(key)

    print(
        f"[openfield_csv] Wrote {kept_rows:,} rows ({len(matched_plays):,} tracked plays) to {out_csv} "
        f"({out_csv.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )
    return len(matched_plays)


def run_step(cmd: list[str], desc: str) -> None:
    print(f"\n=== {desc} ===")
    print("Command:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def generate_openfield_umap_tsne(
    sem_npz: Path,
    plays_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> None:
    print("\n=== Generating Open-Field Thrown Pass UMAP & t-SNE Visualization ===")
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
        f"Open-Field Shotgun Pocket Passes (No Sack/Penalty/RedZone, N={len(X_play):,}) — UMAP & t-SNE",
        fontsize=14.5,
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

    out_png = out_dir / "5_openfield_pass_umap_tsne.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


def main() -> None:
    base_dir = Path("/home/riku/SA_TDGFormer")
    default_src_csv = Path("/home/riku/data/nfl/tracking_shotgun_traditional.csv")
    if not default_src_csv.exists():
        default_src_csv = Path("/home/riku/data/nfl/tracking_filtered.csv")

    parser = argparse.ArgumentParser(
        description="Run Open-Field Thrown Pass (No Sack/Penalty/RedZone) Semantic SA-TDGFormer + TULCA pipeline."
    )
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--source-csv", type=Path, default=default_src_csv)
    parser.add_argument("--filtered-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_shotgun_openfield_pass.csv"))
    parser.add_argument("--plays-npz", type=Path, default=base_dir / "data/nfl_plays_T64_openfield_pass.npz")
    parser.add_argument("--graph-npz", type=Path, default=base_dir / "data/nfl_tactical_graph_openfield_pass.npz")
    parser.add_argument("--sem-npz", type=Path, default=base_dir / "outputs/openfield_pass/semantic_4d_tensor.npz")
    parser.add_argument("--ckpt-path", type=Path, default=base_dir / "checkpoints/semantic_satdgformer_openfield_pass.pt")
    parser.add_argument("--tulca-dir", type=Path, default=base_dir / "outputs/openfield_pass/tulca_va")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--end-mode", type=str, default="pass_arrived", choices=["end", "pass_arrived"])
    args = parser.parse_args()

    t_all = time.time()
    py = sys.executable

    # Step 1: Extract 4,163 Open-Field Thrown Pass CSV
    extract_openfield_pass_csv(args.plays_csv, args.source_csv, args.filtered_csv)

    # Step 2: Preprocess (`ball_snap` -> `pass_arrived`, T=64)
    preprocess_dataset(args.filtered_csv, args.plays_npz, target_frames=64, end_mode=args.end_mode)

    # Step 3: Build translation-invariant tactical graph
    run_step(
        [
            py, "-u", str(base_dir / "tactical_graph.py"),
            "--in-npz", str(args.plays_npz),
            "--out-npz", str(args.graph_npz),
        ],
        "Step 3: Build Open-Field Thrown Pass Tactical Relational Graph",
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
        f"Step 4: Train Open-Field Semantic SA-TDGFormer SSL ({args.epochs} epochs) & Export 4th-Order Tensor",
    )

    # Step 5: Run 4th-order TULCA Comparative Analysis & Visual Analytics (including 7_defensive_breakdown_umap.png)
    run_step(
        [
            py, "-u", str(base_dir / "tulca_analysis.py"),
            "--graph-npz", str(args.graph_npz),
            "--sem-npz", str(args.sem_npz),
            "--plays-csv", str(args.plays_csv),
            "--out-dir", str(args.tulca_dir),
        ],
        "Step 5: Run Open-Field 4th-Order TULCA Comparative Analysis & UMAP VA",
    )

    # Step 6: Generate Open-Field UMAP & t-SNE overview
    generate_openfield_umap_tsne(args.sem_npz, args.plays_csv, args.tulca_dir)

    print(f"\n[openfield_pass_pipeline] ALL STEPS COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
