"""
Shotgun-Only End-to-End Pipeline (`shotgun_pipeline.py`):

1. Extracts plays with `offenseFormation == "SHOTGUN"` from `/home/riku/data/nfl/plays.csv`
   and filters `/home/riku/data/nfl/tracking_filtered.csv` into `/home/riku/data/nfl/tracking_shotgun.csv`.
2. Preprocesses Shotgun plays into `(N_sg, 3, 64, 14)` -> `data/nfl_plays_T64_shotgun.npz`.
3. Builds translation-invariant tactical relational graphs -> `data/nfl_tactical_graph_shotgun.npz`.
4. Trains Distance-Edge Semantic SA-TDGFormer SSL exclusively on Shotgun plays and exports
   the 4th-order tensor `(N_sg, 14, 16, 32)` -> `outputs/shotgun/semantic_4d_tensor.npz`.
5. Runs 4th-order TULCA comparative verification & Visual Analytics -> `outputs/shotgun/tulca_va/`
   plus Shotgun-specific UMAP & t-SNE manifold visualization (`5_shotgun_umap_tsne.png`).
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
import seaborn as sns
import umap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from preprocess import preprocess_dataset
from visualize_embeddings import PASS_RESULT_LABELS, prepare_categorical_series, scatter_categorical, scatter_continuous


def extract_shotgun_csv(
    plays_csv: Path,
    tracking_csv: Path,
    out_csv: Path,
    formation: str = "SHOTGUN",
) -> int:
    """Stream-filter tracking_filtered.csv to keep only plays matching `offenseFormation == formation`."""
    t0 = time.time()
    plays_df = pd.read_csv(plays_csv, usecols=["gameId", "playId", "offenseFormation"])
    sg_df = plays_df[plays_df["offenseFormation"].astype(str).str.upper() == formation.upper()]
    valid_keys = set(zip(sg_df["gameId"].astype(int), sg_df["playId"].astype(int)))
    print(f"[shotgun_csv] Found {len(valid_keys):,} plays with offenseFormation == '{formation}' in {plays_csv.name}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    kept_rows = 0
    matched_plays = set()

    with tracking_csv.open("r", newline="") as fin, out_csv.open("w", newline="") as fout:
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
        f"[shotgun_csv] Wrote {kept_rows:,} rows ({len(matched_plays):,} tracked plays) to {out_csv} "
        f"({out_csv.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )
    return len(matched_plays)


def run_step(cmd: list[str], desc: str) -> None:
    print(f"\n=== {desc} ===")
    print("Command:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def generate_shotgun_umap_tsne(
    sem_npz: Path,
    plays_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> None:
    """
    Visualize Shotgun-only play representations (pooled across V, T from the 4th-order semantic tensor)
    using UMAP and t-SNE colored by Personnel Grouping, Pass Result, Dropback Type, and EPA.
    """
    print("\n=== Generating Shotgun-Only UMAP & t-SNE Visualization ===")
    d = np.load(sem_npz)
    X_sem_4d = d["X_semantic"].astype(np.float32)  # (N_sg, 14, 16, 32)
    game_ids = d["game_ids"]
    play_ids = d["play_ids"]

    # Concatenate Offense mean (nodes 1..6), Defense mean (nodes 7..13), Ball (node 0), and Temporal late-phase mean
    off_vec = X_sem_4d[:, 1:7, :, :].mean(axis=(1, 2))      # (N, 32)
    def_vec = X_sem_4d[:, 7:14, :, :].mean(axis=(1, 2))     # (N, 32)
    late_vec = X_sem_4d[:, 1:, 8:, :].mean(axis=(1, 2))     # (N, 32)
    X_play = StandardScaler().fit_transform(np.concatenate([off_vec, def_vec, late_vec], axis=1))  # (N, 96)

    plays_df = pd.read_csv(
        plays_csv,
        usecols=["gameId", "playId", "personnelO", "passResult", "typeDropback", "epa", "playResult"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")

    umap_xy = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(X_play)
    pca_x = PCA(n_components=min(40, X_play.shape[1]), random_state=seed).fit_transform(X_play)
    tsne_xy = TSNE(n_components=2, perplexity=35.0, init="pca", learning_rate="auto", random_state=seed, n_jobs=-1).fit_transform(pca_x)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"Shotgun-Only Semantic Play Embeddings (N={len(X_play):,}) — UMAP & t-SNE",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    pers_s, pers_order = prepare_categorical_series(meta["personnelO"], top_k=5)
    pass_s, pass_order = prepare_categorical_series(meta["passResult"], top_k=5, label_map=PASS_RESULT_LABELS)
    drop_s, drop_order = prepare_categorical_series(meta["typeDropback"], top_k=5)
    epa_vals = pd.to_numeric(meta["epa"], errors="coerce").to_numpy()

    scatter_categorical(
        axes[0, 0], umap_xy, pers_s, pers_order,
        title="UMAP — Offensive Personnel (within SHOTGUN)", xlabel="UMAP-1", ylabel="UMAP-2",
    )
    scatter_categorical(
        axes[0, 1], umap_xy, pass_s, pass_order,
        title="UMAP — Pass Result (within SHOTGUN)", xlabel="UMAP-1", ylabel="UMAP-2",
    )
    scatter_categorical(
        axes[1, 0], tsne_xy, drop_s, drop_order,
        title="t-SNE — Dropback Type (within SHOTGUN)", xlabel="t-SNE-1", ylabel="t-SNE-2",
    )
    scatter_continuous(
        axes[1, 1], tsne_xy, epa_vals,
        title="t-SNE — EPA (clipped to [-2.5, 2.5], within SHOTGUN)",
        xlabel="t-SNE-1", ylabel="t-SNE-2",
        vmin=-2.5, vmax=2.5, cbar_label="Expected Points Added (EPA)",
    )

    out_png = out_dir / "5_shotgun_umap_tsne.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


def main() -> None:
    base_dir = Path("/home/riku/SA_TDGFormer")
    parser = argparse.ArgumentParser(description="Run Shotgun-only Semantic SA-TDGFormer + 4D TULCA pipeline.")
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--tracking-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_filtered.csv"))
    parser.add_argument("--shotgun-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_shotgun.csv"))
    parser.add_argument("--plays-npz", type=Path, default=base_dir / "data/nfl_plays_T64_shotgun.npz")
    parser.add_argument("--graph-npz", type=Path, default=base_dir / "data/nfl_tactical_graph_shotgun.npz")
    parser.add_argument("--sem-npz", type=Path, default=base_dir / "outputs/shotgun/semantic_4d_tensor.npz")
    parser.add_argument("--ckpt-path", type=Path, default=base_dir / "checkpoints/semantic_satdgformer_shotgun.pt")
    parser.add_argument("--tulca-dir", type=Path, default=base_dir / "outputs/shotgun/tulca_va")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    t_all = time.time()
    py = sys.executable

    # Step 1: Extract Shotgun-only tracking CSV
    extract_shotgun_csv(args.plays_csv, args.tracking_csv, args.shotgun_csv, formation="SHOTGUN")

    # Step 2: Preprocess Shotgun CSV into (N_sg, 3, 64, 14)
    preprocess_dataset(args.shotgun_csv, args.plays_npz, target_frames=64)

    # Step 3: Build translation-invariant tactical graph for Shotgun plays
    run_step(
        [
            py, "-u", str(base_dir / "tactical_graph.py"),
            "--in-npz", str(args.plays_npz),
            "--out-npz", str(args.graph_npz),
        ],
        "Step 3: Build Shotgun Tactical Relational Graph",
    )

    # Step 4: Train Semantic SA-TDGFormer SSL on Shotgun plays & export 4D tensor
    run_step(
        [
            py, "-u", str(base_dir / "semantic_satdgformer.py"),
            "--graph-npz", str(args.graph_npz),
            "--out-npz", str(args.sem_npz),
            "--ckpt-path", str(args.ckpt_path),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
        ],
        "Step 4: Train Shotgun Semantic SA-TDGFormer SSL & Export 4th-Order Tensor",
    )

    # Step 5: Run 4th-order TULCA Comparative Analysis & Visual Analytics on Shotgun plays
    run_step(
        [
            py, "-u", str(base_dir / "tulca_analysis.py"),
            "--graph-npz", str(args.graph_npz),
            "--sem-npz", str(args.sem_npz),
            "--plays-csv", str(args.plays_csv),
            "--out-dir", str(args.tulca_dir),
        ],
        "Step 5: Run Shotgun 4th-Order TULCA Comparative Analysis & VA",
    )

    # Step 6: Generate Shotgun-only UMAP & t-SNE visualization
    generate_shotgun_umap_tsne(args.sem_npz, args.plays_csv, args.tulca_dir)

    print(f"\n[shotgun_pipeline] ALL STEPS COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
