"""
UMAP and t-SNE visualization of SA-TDGFormer 512-dim NFL play feature vectors.

Outputs (saved under /home/riku/SA_TDGFormer/outputs/):
  - embeddings_2d.csv               : 2D UMAP & t-SNE coordinates + play metadata for all 9,985 plays
  - plots/umap_overview.png         : 2x2 UMAP colored by offenseFormation, passResult, typeDropback, EPA
  - plots/tsne_overview.png         : 2x2 t-SNE colored by offenseFormation, passResult, typeDropback, EPA
  - plots/umap_vs_tsne.png          : Side-by-side UMAP vs t-SNE (offenseFormation & passResult)
  - plots/stream_comparison_umap.png: Gnet (256d) vs Tnet (256d) vs Fused (512d) UMAP comparison
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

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


PASS_RESULT_LABELS = {
    "C": "Complete (C)",
    "I": "Incomplete (I)",
    "S": "Sack (S)",
    "IN": "Interception (IN)",
    "R": "Run/Other (R)",
}


def build_breakdown_series(df: pd.DataFrame) -> Tuple[pd.Series, List[str], pd.Series, List[str]]:
    """
    Build binary and 4-subtype Defensive Breakdown labels from `epa` and `playResult`.
    """
    epa = pd.to_numeric(df["epa"], errors="coerce").fillna(0.0)
    yds = pd.to_numeric(df["playResult"], errors="coerce").fillna(0.0)
    is_epa = epa >= 1.5
    is_yds = yds >= 20.0
    is_bd = is_epa | is_yds

    bin_labels = np.where(is_bd, "Defensive Breakdown (EPA≥1.5 or ≥20yd)", "Normal / Held Defense")
    bin_order = ["Normal / Held Defense", "Defensive Breakdown (EPA≥1.5 or ≥20yd)"]

    sub_labels = np.full(len(df), "Normal / Held Defense", dtype=object)
    sub_labels[is_epa & (~is_yds)] = "High EPA (EPA≥1.5, <20yd)"
    sub_labels[(~is_epa) & is_yds] = "20+ yd Gain (EPA<1.5)"
    sub_labels[is_epa & is_yds] = "Explosive (≥20yd & EPA≥1.5)"
    sub_order = [
        "Normal / Held Defense",
        "High EPA (EPA≥1.5, <20yd)",
        "20+ yd Gain (EPA<1.5)",
        "Explosive (≥20yd & EPA≥1.5)",
    ]
    return pd.Series(bin_labels, index=df.index), bin_order, pd.Series(sub_labels, index=df.index), sub_order


def prepare_categorical_series(series: pd.Series, top_k: int = 6, label_map: dict | None = None) -> Tuple[pd.Series, List[str]]:
    s = series.fillna("Unknown").astype(str)
    if label_map:
        s = s.map(lambda v: label_map.get(v, v))
    counts = s.value_counts()
    top_cats = list(counts.index[:top_k])
    if len(counts) > top_k:
        s = s.where(s.isin(top_cats), other="Other")
        order = top_cats + ["Other"]
    else:
        order = top_cats
    return s, order


def scatter_categorical(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: pd.Series,
    order: List[str],
    title: str,
    xlabel: str,
    ylabel: str,
    palette_name: str = "tab10",
) -> None:
    colors = sns.color_palette(palette_name, n_colors=len(order))
    arr_labels = labels.to_numpy()
    # Plot largest category first so minority classes remain visible on top
    for cat, color in zip(order, colors):
        mask = arr_labels == cat
        count = int(mask.sum())
        if count == 0:
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=6,
            alpha=0.55,
            color=color,
            edgecolors="none",
            rasterized=True,
            label=f"{cat} ({count})",
        )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(
        loc="upper right",
        fontsize=8,
        frameon=True,
        framealpha=0.88,
        markerscale=2.2,
        borderpad=0.4,
    )


def scatter_continuous(
    ax: plt.Axes,
    coords: np.ndarray,
    values: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    vmin: float = -2.5,
    vmax: float = 2.5,
    cbar_label: str = "EPA",
) -> None:
    valid = np.isfinite(values)
    # Shuffle draw order so extreme values don't systematically hide behind others
    rng = np.random.default_rng(42)
    idx = np.flatnonzero(valid)
    rng.shuffle(idx)
    sc = ax.scatter(
        coords[idx, 0],
        coords[idx, 1],
        c=np.clip(values[idx], vmin, vmax),
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
        s=6,
        alpha=0.55,
        edgecolors="none",
        rasterized=True,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.25)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label, fontsize=9)


def plot_method_overview(
    coords: np.ndarray,
    df: pd.DataFrame,
    method_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"SA-TDGFormer Play Embeddings (512-dim, N={len(coords):,}) — {method_name}",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    form_s, form_order = prepare_categorical_series(df["offenseFormation"], top_k=6)
    scatter_categorical(
        axes[0, 0], coords, form_s, form_order,
        title="Colored by Offense Formation",
        xlabel=f"{method_name}-1", ylabel=f"{method_name}-2",
    )

    pass_s, pass_order = prepare_categorical_series(df["passResult"], top_k=5, label_map=PASS_RESULT_LABELS)
    scatter_categorical(
        axes[0, 1], coords, pass_s, pass_order,
        title="Colored by Pass Result",
        xlabel=f"{method_name}-1", ylabel=f"{method_name}-2",
    )

    drop_s, drop_order = prepare_categorical_series(df["typeDropback"], top_k=6)
    scatter_categorical(
        axes[1, 0], coords, drop_s, drop_order,
        title="Colored by Dropback Type",
        xlabel=f"{method_name}-1", ylabel=f"{method_name}-2",
    )

    epa_vals = pd.to_numeric(df["epa"], errors="coerce").to_numpy()
    scatter_continuous(
        axes[1, 1], coords, epa_vals,
        title="Colored by EPA (clipped to [-2.5, 2.5])",
        xlabel=f"{method_name}-1", ylabel=f"{method_name}-2",
        vmin=-2.5, vmax=2.5, cbar_label="Expected Points Added (EPA)",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_umap_vs_tsne(
    umap_coords: np.ndarray,
    tsne_coords: np.ndarray,
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"UMAP vs t-SNE Comparison — SA-TDGFormer 512-dim Play Embeddings (N={len(umap_coords):,})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    form_s, form_order = prepare_categorical_series(df["offenseFormation"], top_k=6)
    pass_s, pass_order = prepare_categorical_series(df["passResult"], top_k=5, label_map=PASS_RESULT_LABELS)

    scatter_categorical(
        axes[0, 0], umap_coords, form_s, form_order,
        title="UMAP — Offense Formation", xlabel="UMAP-1", ylabel="UMAP-2",
    )
    scatter_categorical(
        axes[0, 1], tsne_coords, form_s, form_order,
        title="t-SNE — Offense Formation", xlabel="t-SNE-1", ylabel="t-SNE-2",
    )
    scatter_categorical(
        axes[1, 0], umap_coords, pass_s, pass_order,
        title="UMAP — Pass Result", xlabel="UMAP-1", ylabel="UMAP-2",
    )
    scatter_categorical(
        axes[1, 1], tsne_coords, pass_s, pass_order,
        title="t-SNE — Pass Result", xlabel="t-SNE-1", ylabel="t-SNE-2",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_stream_comparison(
    umap_g: np.ndarray,
    umap_t: np.ndarray,
    umap_fused: np.ndarray,
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(21, 12), dpi=200)
    fig.suptitle(
        f"SA-TDGFormer Stream Comparison (UMAP, N={len(umap_fused):,}): Gnet vs Tnet vs Fused",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    form_s, form_order = prepare_categorical_series(df["offenseFormation"], top_k=6)
    pass_s, pass_order = prepare_categorical_series(df["passResult"], top_k=5, label_map=PASS_RESULT_LABELS)

    streams = [
        ("Gnet Only (256-dim)", umap_g),
        ("Tnet Only (256-dim)", umap_t),
        ("Fused Gnet+Tnet (512-dim)", umap_fused),
    ]

    for col_idx, (title_prefix, coords) in enumerate(streams):
        scatter_categorical(
            axes[0, col_idx], coords, form_s, form_order,
            title=f"{title_prefix} — Offense Formation",
            xlabel="UMAP-1", ylabel="UMAP-2",
        )
        scatter_categorical(
            axes[1, col_idx], coords, pass_s, pass_order,
            title=f"{title_prefix} — Pass Result",
            xlabel="UMAP-1", ylabel="UMAP-2",
        )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_defensive_breakdown_umap(
    umap_fused: np.ndarray,
    umap_g: np.ndarray,
    umap_t: np.ndarray,
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    bin_s, bin_order, sub_s, sub_order = build_breakdown_series(df)
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=200)
    fig.suptitle(
        f"Defensive Breakdown UMAP Visualization — SA-TDGFormer Play Embeddings (N={len(umap_fused):,})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Custom high-contrast palettes so Breakdown stands out clearly over Normal plays
    bin_colors = ["#4C72B0", "#D62728"]
    sub_colors = ["#95A5A6", "#F39C12", "#8E44AD", "#D62728"]

    for ax, coords, title in [
        (axes[0, 0], umap_fused, "Fused Gnet+Tnet (512-dim) — Binary Breakdown"),
        (axes[1, 0], umap_g, "Gnet Only (256-dim) — Binary Breakdown"),
        (axes[1, 1], umap_t, "Tnet Only (256-dim) — Binary Breakdown"),
    ]:
        arr = bin_s.to_numpy()
        for cat, col, sz, al in zip(bin_order, bin_colors, [5, 11], [0.30, 0.72]):
            m = arr == cat
            ax.scatter(
                coords[m, 0], coords[m, 1], s=sz, alpha=al, color=col,
                edgecolors="none", rasterized=True, label=f"{cat} ({int(m.sum())})",
            )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, markerscale=2.0)

    arr_sub = sub_s.to_numpy()
    for cat, col, sz, al in zip(sub_order, sub_colors, [5, 11, 12, 13], [0.26, 0.72, 0.75, 0.80]):
        m = arr_sub == cat
        if int(m.sum()) == 0:
            continue
        axes[0, 1].scatter(
            umap_fused[m, 0], umap_fused[m, 1], s=sz, alpha=al, color=col,
            edgecolors="none", rasterized=True, label=f"{cat} ({int(m.sum())})",
        )
    axes[0, 1].set_title("Fused Gnet+Tnet (512-dim) — Breakdown Subtypes", fontsize=12, fontweight="bold", pad=8)
    axes[0, 1].set_xlabel("UMAP-1")
    axes[0, 1].set_ylabel("UMAP-2")
    axes[0, 1].grid(True, linestyle="--", alpha=0.25)
    axes[0, 1].legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9, markerscale=2.0)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize SA-TDGFormer play embeddings with UMAP and t-SNE.")
    parser.add_argument("--features-npz", type=Path, default=Path("/home/riku/SA_TDGFormer/outputs/play_features.npz"))
    parser.add_argument("--plays-csv", type=Path, default=Path("/home/riku/data/nfl/plays.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/riku/SA_TDGFormer/outputs"))
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.15)
    parser.add_argument("--tsne-perplexity", type=float, default=40.0)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-cached-csv", action="store_true", help="Reuse cached coordinates in embeddings_2d.csv")
    args = parser.parse_args()

    t0 = time.time()
    plots_dir = args.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "embeddings_2d.csv"

    if args.from_cached_csv and out_csv.exists():
        print(f"[load] Reusing cached 2D coordinates from {out_csv} ...")
        coord_df = pd.read_csv(out_csv)
        meta_df = coord_df
        umap_fused = coord_df[["umap_x", "umap_y"]].to_numpy()
        tsne_fused = coord_df[["tsne_x", "tsne_y"]].to_numpy()
        umap_g = coord_df[["umap_g_x", "umap_g_y"]].to_numpy()
        umap_t = coord_df[["umap_t_x", "umap_t_y"]].to_numpy()
        plt.style.use("seaborn-v0_8-whitegrid")
        plot_defensive_breakdown_umap(umap_fused, umap_g, umap_t, meta_df, plots_dir / "defensive_breakdown_umap.png")
        print(f"[done] Cached Defensive Breakdown UMAP generated in {time.time() - t0:.1f}s!")
        return

    # 1. Load features and metadata
    npz = np.load(args.features_npz)
    game_ids = npz["game_ids"].astype(np.int64)
    play_ids = npz["play_ids"].astype(np.int64)
    X_fused = npz["features"].astype(np.float32)  # (N, 512)
    X_g = npz["h_g"].astype(np.float32)           # (N, 256)
    X_t = npz["h_t"].astype(np.float32)           # (N, 256)
    print(f"[load] Loaded {X_fused.shape[0]} plays: fused={X_fused.shape}, h_g={X_g.shape}, h_t={X_t.shape}")

    keys_df = pd.DataFrame({"gameId": game_ids, "playId": play_ids})
    plays_cols = ["gameId", "playId", "offenseFormation", "passResult", "typeDropback", "epa", "playResult", "down", "yardsToGo"]
    plays_df = pd.read_csv(args.plays_csv, usecols=plays_cols)
    meta_df = keys_df.merge(plays_df, on=["gameId", "playId"], how="left")

    # 2. Standardize features so Gnet (std~0.55) and Tnet (std~0.08) contribute equally
    X_fused_std = StandardScaler().fit_transform(X_fused)
    X_g_std = StandardScaler().fit_transform(X_g)
    X_t_std = StandardScaler().fit_transform(X_t)

    # PCA pre-reduction for denoised, fast t-SNE
    pca_dim = min(args.pca_dim, X_fused_std.shape[1])
    pca = PCA(n_components=pca_dim, random_state=args.seed)
    X_fused_pca = pca.fit_transform(X_fused_std)
    print(f"[pca] PCA({pca_dim}) explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

    # 3. Run UMAP on Fused (512d), Gnet (256d), Tnet (256d)
    t_u = time.time()
    print(f"[umap] Running UMAP (n_neighbors={args.umap_neighbors}, min_dist={args.umap_min_dist}, metric=cosine) on fused features ...")
    umap_fused = umap.UMAP(
        n_components=2,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=args.seed,
    ).fit_transform(X_fused_std)
    print(f"[umap] Fused UMAP done in {time.time() - t_u:.1f}s")

    t_ug = time.time()
    print("[umap] Running UMAP on Gnet (256d) and Tnet (256d) for stream comparison ...")
    umap_g = umap.UMAP(
        n_components=2,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=args.seed,
    ).fit_transform(X_g_std)
    umap_t = umap.UMAP(
        n_components=2,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=args.seed,
    ).fit_transform(X_t_std)
    print(f"[umap] Stream comparison UMAPs done in {time.time() - t_ug:.1f}s")

    # 4. Run t-SNE on PCA-reduced standardized 512d features
    t_ts = time.time()
    print(f"[tsne] Running t-SNE (perplexity={args.tsne_perplexity}, init=pca) on PCA-{pca_dim} features ...")
    tsne_fused = TSNE(
        n_components=2,
        perplexity=args.tsne_perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=args.seed,
        n_jobs=-1,
    ).fit_transform(X_fused_pca)
    print(f"[tsne] t-SNE done in {time.time() - t_ts:.1f}s")

    # 5. Save 2D embedding coordinates + metadata to CSV
    out_csv = args.out_dir / "embeddings_2d.csv"
    coord_df = meta_df.copy()
    coord_df["umap_x"] = umap_fused[:, 0]
    coord_df["umap_y"] = umap_fused[:, 1]
    coord_df["tsne_x"] = tsne_fused[:, 0]
    coord_df["tsne_y"] = tsne_fused[:, 1]
    coord_df["umap_g_x"] = umap_g[:, 0]
    coord_df["umap_g_y"] = umap_g[:, 1]
    coord_df["umap_t_x"] = umap_t[:, 0]
    coord_df["umap_t_y"] = umap_t[:, 1]
    coord_df.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"[save] Saved 2D coordinates to {out_csv} ({out_csv.stat().st_size / 1e6:.2f} MB)")

    # 6. Generate figures
    plt.style.use("seaborn-v0_8-whitegrid")
    plot_method_overview(umap_fused, meta_df, "UMAP", plots_dir / "umap_overview.png")
    plot_method_overview(tsne_fused, meta_df, "t-SNE", plots_dir / "tsne_overview.png")
    plot_umap_vs_tsne(umap_fused, tsne_fused, meta_df, plots_dir / "umap_vs_tsne.png")
    plot_stream_comparison(umap_g, umap_t, umap_fused, meta_df, plots_dir / "stream_comparison_umap.png")
    plot_defensive_breakdown_umap(umap_fused, umap_g, umap_t, meta_df, plots_dir / "defensive_breakdown_umap.png")

    print(f"[done] All visualizations completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
