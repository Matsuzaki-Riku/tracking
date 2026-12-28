"""
Construct translation- and coordinate-noise-invariant Spatio-Temporal Tactical Graphs
from preprocessed NFL tracking tensors (data/nfl_plays_T64.npz).

For every play (N=9985), node/role (V=14), and frame (T=64):
  1. Recovers physical metric coordinates (yards) and speeds (yd/s).
  2. Computes 8 node-level tactical relational features (C_rel=8) with NO raw (x, y) coordinates:
       ch 0: pressure         - Continuous opponent spatial pressure sum exp(-d^2 / (2 * 4.5^2))
       ch 1: min_opp_dist     - Nearest opponent separation distance (cushion) / 15.0
       ch 2: closing_speed    - Rate of opponent cushion shrinkage (-d(min_opp_dist)/dt)
       ch 3: pass_occlusion   - QB-to-receiver passing lane occlusion by defenders in [0, 1]
       ch 4: dist_qb          - Distance from QB / 20.0 (route/coverage depth)
       ch 5: dist_ball        - Distance from Football / 20.0 (ball convergence)
       ch 6: vel_to_ball      - Velocity component directed toward the Football / 10.0
       ch 7: team_spacing     - Nearest teammate distance / 15.0 (bunch/stack vs island)
  3. Downsamples temporal edge matrices to T_sem=16 phases (E_sem: (N, 4, 16, 14, 14) float16)
     encoding:
       edge 0: Intra-team distance affinity exp(-d^2 / (2 * 8^2))
       edge 1: Cross-team coverage/pressure affinity exp(-d^2 / (2 * 6^2))
       edge 2: Cross-team closing-speed interaction
       edge 3: Ball-centric proximity affinity

Saves `data/trips3x1_tactical_graph.npz` (relative to `3by1/`) for Semantic SA-TDGFormer & TULCA.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch


FEATURE_NAMES_REL = [
    "spatial_pressure",
    "nearest_opp_cushion",
    "opp_closing_speed",
    "pass_lane_occlusion",
    "dist_from_qb",
    "dist_from_ball",
    "vel_toward_ball",
    "teammate_spacing",
]

NODE_ROLE_NAMES = [
    "Ball",
    "QB",
    "Off_1(L)",
    "Off_2",
    "Off_3",
    "Off_4",
    "Off_5(R)",
    "Def_1(L)",
    "Def_2",
    "Def_3",
    "Def_4",
    "Def_5",
    "Def_6",
    "Def_7(R)",
]


@torch.no_grad()
def compute_tactical_batch(
    pos_xy: torch.Tensor,
    speed: torch.Tensor,
    t_sem: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU computation of relational node features and dynamic distance edges.
    pos_xy: (B, 2, T=64, V=14) in physical yards (centered at snap, facing right)
    speed : (B, T=64, V=14) in physical yd/s

    Returns:
      x_rel : (B, 8, T=64, V=14) float32
      e_sem : (B, 4, t_sem=16, V=14, V=14) float32
    """
    B, _, T, V = pos_xy.shape
    device = pos_xy.device

    # Pairwise displacement & Euclidean distance: (B, T, V, V)
    # p: (B, T, V, 2)
    p = pos_xy.permute(0, 2, 3, 1).contiguous()
    diff = p.unsqueeze(3) - p.unsqueeze(2)  # p_i - p_j: (B, T, V_i, V_j, 2)
    dist_sq = (diff ** 2).sum(dim=-1)       # (B, T, V, V)
    dist = torch.sqrt(dist_sq + 1e-6)       # (B, T, V, V)

    # Node velocity vector approximated from trajectory differences (10 Hz scale preserved relatively)
    vel = torch.zeros_like(p)
    vel[:, 1:, :, :] = (p[:, 1:, :, :] - p[:, :-1, :, :]) * 10.0
    vel[:, 0, :, :] = vel[:, 1, :, :]

    # Masks for Offense (1..6) and Defense (7..13)
    is_off = torch.zeros(V, dtype=torch.bool, device=device)
    is_def = torch.zeros(V, dtype=torch.bool, device=device)
    is_off[1:7] = True
    is_def[7:14] = True

    opp_mask = (is_off.unsqueeze(1) & is_def.unsqueeze(0)) | (is_def.unsqueeze(1) & is_off.unsqueeze(0))  # (V, V)
    # For Ball (node 0), treat defenders (7..13) as opposing contest players
    opp_mask[0, 7:14] = True

    same_mask = (is_off.unsqueeze(1) & is_off.unsqueeze(0)) | (is_def.unsqueeze(1) & is_def.unsqueeze(0))
    same_mask.fill_diagonal_(False)
    same_mask[0, 1:7] = True  # Ball's nearest offensive player

    opp_mask_4d = opp_mask.view(1, 1, V, V)
    same_mask_4d = same_mask.view(1, 1, V, V)

    # ch 0: Spatial Pressure Index = sum_{u in Opp(v)} exp(-d^2 / (2 * 4.5^2))
    opp_gauss = torch.exp(-dist_sq / (2.0 * (4.5 ** 2))) * opp_mask_4d.float()
    pressure = opp_gauss.sum(dim=-1)  # (B, T, V)

    # ch 1: Nearest-Opponent Separation (cushion)
    large = torch.full_like(dist, 1e4)
    opp_dists = torch.where(opp_mask_4d, dist, large)
    min_opp_dist = opp_dists.min(dim=-1).values  # (B, T, V)

    # ch 2: Opponent Closing Speed = -d(min_opp_dist)/dt
    closing = torch.zeros_like(min_opp_dist)
    closing[:, 1:, :] = (min_opp_dist[:, :-1, :] - min_opp_dist[:, 1:, :]) * 10.0
    closing[:, 0, :] = closing[:, 1, :]

    # ch 3: Pass-Lane Occlusion Score (QB=1 to Receivers=2..6 vs Defenders=7..13)
    qb_pos = p[:, :, 1:2, :]    # (B, T, 1, 2)
    rec_pos = p[:, :, 2:7, :]   # (B, T, 5, 2)
    def_pos = p[:, :, 7:14, :]  # (B, T, 7, 2)

    seg = rec_pos - qb_pos                                   # (B, T, 5, 2)
    seg_len_sq = (seg ** 2).sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, T, 5, 1)
    # Vector from QB to each Defender: (B, T, 1, 7, 2)
    rel_def = def_pos.unsqueeze(2) - qb_pos.unsqueeze(3)     # (B, T, 5_bcast, 7, 2) via seg.unsqueeze(3)
    proj_u = (rel_def * seg.unsqueeze(3)).sum(dim=-1) / seg_len_sq    # (B, T, 5, 7)
    proj_clamped = proj_u.clamp(0.05, 0.98)
    closest_pt = qb_pos.unsqueeze(3) + proj_clamped.unsqueeze(-1) * seg.unsqueeze(3)  # (B, T, 5, 7, 2)
    perp_dist_sq = ((def_pos.unsqueeze(2) - closest_pt) ** 2).sum(dim=-1)             # (B, T, 5, 7)
    in_corridor = ((proj_u > 0.05) & (proj_u < 1.05)).float()
    pair_occ = torch.exp(-perp_dist_sq / (2.0 * (2.5 ** 2))) * in_corridor            # (B, T, 5, 7)

    rec_occ = pair_occ.max(dim=-1).values      # (B, T, 5) occlusion experienced by each receiver
    def_occ = pair_occ.max(dim=2).values       # (B, T, 7) max passing lane occluded by each defender
    qb_occ = rec_occ.mean(dim=-1, keepdim=True)  # (B, T, 1) average window tightness faced by QB
    ball_occ = qb_occ.clone()

    pass_occlusion = torch.cat([ball_occ, qb_occ, rec_occ, def_occ], dim=-1)  # (B, T, 14)

    # ch 4 & ch 5: Distance from QB and Distance from Ball
    dist_qb = dist[:, :, :, 1] / 20.0
    dist_ball = dist[:, :, :, 0] / 20.0

    # ch 6: Velocity component directed toward Ball
    to_ball = p[:, :, 0:1, :] - p  # (B, T, V, 2)
    to_ball_unit = to_ball / (torch.norm(to_ball, dim=-1, keepdim=True) + 1e-4)
    vel_to_ball = (vel * to_ball_unit).sum(dim=-1) / 10.0  # (B, T, V)

    # ch 7: Nearest Teammate Spacing
    same_dists = torch.where(same_mask_4d, dist, large)
    team_spacing = same_dists.min(dim=-1).values / 15.0

    x_rel = torch.stack(
        [
            pressure,
            min_opp_dist / 15.0,
            closing / 10.0,
            pass_occlusion,
            dist_qb,
            dist_ball,
            vel_to_ball,
            team_spacing,
        ],
        dim=1,
    )  # (B, 8, T, V)

    # Dynamic Distance & Closing-Speed Graph Edges pooled to T_sem=16 phases
    # Pairwise closing rate: -d(dist)/dt
    pair_closing = torch.zeros_like(dist)
    pair_closing[:, 1:, :, :] = ((dist[:, :-1, :, :] - dist[:, 1:, :, :]) * 10.0).clamp(min=0.0)
    pair_closing[:, 0, :, :] = pair_closing[:, 1, :, :]

    # Pool dist_sq and pair_closing over temporal chunks (T // t_sem = 4)
    chunk = T // t_sem
    dist_sq_sem = dist_sq.view(B, t_sem, chunk, V, V).mean(dim=2)
    closing_sem = pair_closing.view(B, t_sem, chunk, V, V).mean(dim=2)

    intra_mask = same_mask.clone()
    intra_mask.fill_diagonal_(True)
    intra_e = torch.exp(-dist_sq_sem / (2.0 * (8.0 ** 2))) * intra_mask.view(1, 1, V, V).float()
    intra_e = intra_e / intra_e.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    cross_e = torch.exp(-dist_sq_sem / (2.0 * (6.0 ** 2))) * opp_mask.view(1, 1, V, V).float()
    cross_e = cross_e / cross_e.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    close_e = (closing_sem / 8.0) * torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * opp_mask.view(1, 1, V, V).float()

    ball_mask = torch.zeros(V, V, device=device)
    ball_mask[:, 0] = 1.0
    ball_mask[0, :] = 1.0
    ball_e = torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * ball_mask.view(1, 1, V, V)
    ball_e = ball_e / ball_e.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e_sem = torch.stack([intra_e, cross_e, close_e, ball_e], dim=1)  # (B, 4, t_sem, V, V)
    return x_rel, e_sem


def main() -> None:
    parser = argparse.ArgumentParser(description="Build translation-invariant tactical spatio-temporal graphs.")
    _pkg_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--in-npz", type=Path, default=_pkg_root / "data/trips3x1_T64_trips_left_canonical.npz")
    parser.add_argument("--out-npz", type=Path, default=_pkg_root / "data/trips3x1_tactical_graph.npz")
    parser.add_argument("--t-sem", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    d = np.load(args.in_npz)
    raw_norm = d["data"].astype(np.float32)  # (N, 3, 64, 14)
    xy_rms = float(d["xy_rms"])
    s_mean = float(d["s_mean"])
    s_std = float(d["s_std"])

    N, _, T, V = raw_norm.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[tactical_graph] Computing relational features & distance edges on {device} for {N} plays ...")

    x_rel_all = np.empty((N, 8, T, V), dtype=np.float32)
    e_sem_all = np.empty((N, 4, args.t_sem, V, V), dtype=np.float16)

    for start in range(0, N, args.batch_size):
        end = min(N, start + args.batch_size)
        batch = torch.from_numpy(raw_norm[start:end]).to(device)
        pos_xy = batch[:, 0:2, :, :] * xy_rms
        speed = batch[:, 2, :, :] * s_std + s_mean

        x_rel, e_sem = compute_tactical_batch(pos_xy, speed, t_sem=args.t_sem)
        x_rel_all[start:end] = x_rel.cpu().numpy()
        e_sem_all[start:end] = e_sem.half().cpu().numpy()

    # Keep physical unstandardized copy at T_sem=16 for interpretability correlation later
    chunk = T // args.t_sem
    x_rel_phys_t16 = x_rel_all.reshape(N, 8, args.t_sem, chunk, V).mean(axis=3).astype(np.float32)  # (N, 8, 16, 14)
    x_geom_t16 = raw_norm.reshape(N, 3, args.t_sem, chunk, V).mean(axis=3).astype(np.float32)      # (N, 3, 16, 14)

    # Standardize x_rel per channel for neural network input
    rel_mean = x_rel_all.mean(axis=(0, 2, 3), keepdims=True)
    rel_std = x_rel_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_rel_norm = ((x_rel_all - rel_mean) / rel_std).astype(np.float32)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        x_rel=x_rel_norm,                  # (N, 8, 64, 14) float32 standardized relational features
        x_rel_phys_t16=x_rel_phys_t16,     # (N, 8, 16, 14) float32 physical-scale tactical indicators
        x_geom_t16=x_geom_t16,             # (N, 3, 16, 14) float32 baseline raw geometry at T=16
        e_sem=e_sem_all,                   # (N, 4, 16, 14, 14) float16 dynamic distance edges
        rel_mean=rel_mean.squeeze().astype(np.float32),
        rel_std=rel_std.squeeze().astype(np.float32),
        game_ids=d["game_ids"],
        play_ids=d["play_ids"],
        feature_names=np.array(FEATURE_NAMES_REL),
        node_names=np.array(NODE_ROLE_NAMES),
    )

    print(f"[tactical_graph] Saved {args.out_npz} in {time.time() - t0:.1f}s!")
    for idx, fname in enumerate(FEATURE_NAMES_REL):
        print(
            f"  ch {idx} ({fname:22s}): phys_mean={rel_mean.squeeze()[idx]:.4f}, phys_std={rel_std.squeeze()[idx]:.4f}"
        )


if __name__ == "__main__":
    main()
