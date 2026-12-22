"""
Shotgun + Traditional Dropback End-to-End Pipeline (`shotgun_pipeline.py`):

Time window: `ball_snap` to `pass_arrived` (excluding post-catch YAC, resampled to T=64 frames, T_sem=16 phases).
Play filter: `offenseFormation == "SHOTGUN"` AND `typeDropback == "TRADITIONAL"`.

1. Extracts matching plays from `/home/riku/data/nfl/plays.csv` and filters
   `/home/riku/data/nfl/tracking_filtered.csv` into `/home/riku/data/nfl/tracking_shotgun_traditional.csv`.
2. Preprocesses plays (`ball_snap` -> end of play) into `(N, 3, 64, 14)` -> `data/nfl_plays_T64_shotgun_trad.npz`.
3. Builds translation-invariant tactical relational graphs -> `data/nfl_tactical_graph_shotgun_trad.npz`.
4. Trains Distance-Edge Semantic SA-TDGFormer SSL and exports the 4th-order tensor
   `(N, 14, 16, 32)` -> `outputs/shotgun_traditional/semantic_4d_tensor.npz`.
5. Runs 4th-order TULCA comparative verification & Visual Analytics -> `outputs/shotgun_traditional/tulca_va/`
   plus UMAP & t-SNE manifold visualization (`5_shotgun_traditional_umap_tsne.png`).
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


def extract_filtered_csv(
    plays_csv: Path,
    tracking_csv: Path,
    out_csv: Path,
    formation: str = "SHOTGUN",
    dropback: str = "TRADITIONAL",
) -> int:
    """
    Stream-filter tracking_filtered.csv to keep only plays matching
    `offenseFormation == formation` AND `typeDropback == dropback`.
    """
    t0 = time.time()
    plays_df = pd.read_csv(plays_csv, usecols=["gameId", "playId", "offenseFormation", "typeDropback"])
    cond = plays_df["offenseFormation"].astype(str).str.upper() == formation.upper()
    if dropback:
        cond = cond & (plays_df["typeDropback"].astype(str).str.upper() == dropback.upper())

    sub_df = plays_df[cond]
    valid_keys = set(zip(sub_df["gameId"].astype(int), sub_df["playId"].astype(int)))
    print(
        f"[filter_csv] Found {len(valid_keys):,} plays with offenseFormation=='{formation}' "
        f"& typeDropback=='{dropback}' in {plays_csv.name}"
    )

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
        f"[filter_csv] Wrote {kept_rows:,} rows ({len(matched_plays):,} tracked plays) to {out_csv} "
        f"({out_csv.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )
    return len(matched_plays)


def run_step(cmd: list[str], desc: str) -> None:
    print(f"\n=== {desc} ===")
    print("Command:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def generate_umap_tsne(
    sem_npz: Path,
    plays_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> None:
    """
    Visualize SHOTGUN + TRADITIONAL play representations using UMAP and t-SNE
    colored by Offensive Personnel, Defensive Personnel, Pass Result, and EPA.
    """
    print("\n=== Generating SHOTGUN + TRADITIONAL UMAP & t-SNE Visualization ===")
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
        usecols=["gameId", "playId", "personnelO", "personnelD", "passResult", "epa", "playResult"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")

    umap_xy = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.15, metric="cosine", random_state=seed).fit_transform(X_play)
    pca_x = PCA(n_components=min(40, X_play.shape[1]), random_state=seed).fit_transform(X_play)
    tsne_xy = TSNE(n_components=2, perplexity=35.0, init="pca", learning_rate="auto", random_state=seed, n_jobs=-1).fit_transform(pca_x)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"SHOTGUN + TRADITIONAL Semantic Play Embeddings (N={len(X_play):,}) — UMAP & t-SNE",
        fontsize=15,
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
        title="UMAP — Pass Result", xlabel="UMAP-1", ylabel="UMAP-2",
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

    out_png = out_dir / "5_shotgun_traditional_umap_tsne.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


def main() -> None:
    base_dir = Path("/home/riku/SA_TDGFormer")
    parser = argparse.ArgumentParser(description="Run SHOTGUN + TRADITIONAL Semantic SA-TDGFormer + 4D TULCA pipeline.")
    parser.add_argument("--formation", type=str, default="SHOTGUN")
    parser.add_argument("--dropback", type=str, default="TRADITIONAL")
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--tracking-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_filtered.csv"))
    parser.add_argument("--filtered-csv", type=Path, default=Path("/home/riku/data/nfl/tracking_shotgun_traditional.csv"))
    parser.add_argument("--plays-npz", type=Path, default=base_dir / "data/nfl_plays_T64_shotgun_trad.npz")
    parser.add_argument("--graph-npz", type=Path, default=base_dir / "data/nfl_tactical_graph_shotgun_trad.npz")
    parser.add_argument("--sem-npz", type=Path, default=base_dir / "outputs/shotgun_traditional/semantic_4d_tensor.npz")
    parser.add_argument("--ckpt-path", type=Path, default=base_dir / "checkpoints/semantic_satdgformer_shotgun_trad.pt")
    parser.add_argument("--tulca-dir", type=Path, default=base_dir / "outputs/shotgun_traditional/tulca_va")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--end-mode",
        type=str,
        default="pass_arrived",
        choices=["end", "pass_arrived"],
        help="Time window endpoint: 'pass_arrived' (snap to pass arrival, no YAC) or 'end'",
    )
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    py = sys.executable

    # Step 1: Extract SHOTGUN + TRADITIONAL tracking CSV (reuse if already present)
    if args.force_extract or not args.filtered_csv.exists():
        extract_filtered_csv(
            args.plays_csv,
            args.tracking_csv,
            args.filtered_csv,
            formation=args.formation,
            dropback=args.dropback,
        )
    else:
        print(f"[filter_csv] Reusing existing {args.filtered_csv}")

    # Step 2: Preprocess (`ball_snap` -> `pass_arrived`, resampled to T=64)
    preprocess_dataset(args.filtered_csv, args.plays_npz, target_frames=64, end_mode=args.end_mode)

    # Step 3: Build translation-invariant tactical graph
    run_step(
        [
            py, "-u", str(base_dir / "tactical_graph.py"),
            "--in-npz", str(args.plays_npz),
            "--out-npz", str(args.graph_npz),
        ],
        "Step 3: Build SHOTGUN + TRADITIONAL Tactical Relational Graph",
    )

    # Step 4: Train Semantic SA-TDGFormer SSL & export 4th-order tensor
    run_step(
        [
            py, "-u", str(base_dir / "semantic_satdgformer.py"),
            "--graph-npz", str(args.graph_npz),
            "--out-npz", str(args.sem_npz),
            "--ckpt-path", str(args.ckpt_path),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
        ],
        "Step 4: Train SHOTGUN + TRADITIONAL Semantic SA-TDGFormer SSL & Export 4th-Order Tensor",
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
        "Step 5: Run SHOTGUN + TRADITIONAL 4th-Order TULCA Comparative Analysis & VA",
    )

    # Step 6: Generate UMAP & t-SNE visualization
    generate_umap_tsne(args.sem_npz, args.plays_csv, args.tulca_dir)

    print(f"\n[shotgun_pipeline] ALL STEPS COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
