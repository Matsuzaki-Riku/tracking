"""
Single-Side Tracking Ablation & Perspective Pipeline (`single_side_pipeline.py`):

Applies the complete proposed framework (Translation-Invariant Tactical Graph ->
120-epoch Semantic SA-TDGFormer SSL -> 4th-Order Tensor TULCA Comparative Analysis & VA)
strictly using ONLY:
  1. `offense_ball` (V = 7): Football (0) + QB (1) + 5 Offensive Skill Players (2..6)
                             [ZERO defensive player tracking data used]
  2. `defense_ball` (V = 8): Football (0) + 7 Defensive Players (1..7)
                             [ZERO offensive player tracking data used]

And compares both perspectives side-by-side against the Full 14-Entity model (Offense + Defense + Ball)
on the identical clean Developing Pass population (`N = 3,289`, identical 5-Fold CV splits & 3x3x3 core).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorly as tl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tulca import TULCA

from models import TDCNLayer
from sample import MLPHead, symmetric_info_nce
from semantic_satdgformer import (
    DynamicDistanceGCNLayer,
    EdgeBiasedTnet,
    augment_tactical,
    sample_t16_mask,
    set_seed,
)
from tulca_analysis import (
    compute_fisher_ratio_2d,
    evaluate_tulca_cv,
    plot_mode_projections_va,
    project_core_to_2d,
    standardize_mode0,
)


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_ROOT = BASE_DIR / "outputs/developing_pass_single_side"

OFF_NODE_NAMES = ["Ball", "QB", "Off_1", "Off_2", "Off_3", "Off_4", "Off_5"]
DEF_NODE_NAMES = ["Ball", "Def_1", "Def_2", "Def_3", "Def_4", "Def_5", "Def_6", "Def_7"]

FEATURE_NAMES_OFF = [
    "teammate_density",
    "teammate_spacing",
    "spacing_expand_speed",
    "qb_ball_line_align",
    "dist_from_qb",
    "dist_from_ball",
    "vel_toward_ball",
    "radial_vel_from_qb",
]

FEATURE_NAMES_DEF = [
    "def_help_density",
    "nearest_def_spacing",
    "ball_closing_speed",
    "flight_lane_occlusion",
    "depth_from_snap_ball",
    "dist_from_ball",
    "vel_toward_ball",
    "defender_speed",
]


def build_single_side_adjacency(mode: str) -> torch.Tensor:
    """Build 3-partition physical adjacency A of shape (3, V, V) for offense_ball (V=7) or defense_ball (V=8)."""
    if mode == "offense_ball":
        V = 7
        A = torch.zeros(3, V, V, dtype=torch.float32)
        A[0] = torch.eye(V)
        # Partition 1: Offense intra-team (1..6) + Ball-QB snap link
        A[1, 0, 1] = 1.0
        A[1, 1, 0] = 1.0
        for i in range(1, V):
            for j in range(1, V):
                if i != j:
                    A[1, i, j] = 1.0
        # Partition 2: Ball (0) & QB (1) hub to skill receivers (2..6)
        for i in range(1, V):
            A[2, 0, i] = 1.0
            A[2, i, 0] = 1.0
        for i in range(2, V):
            A[2, 1, i] = 1.0
            A[2, i, 1] = 1.0
    elif mode == "defense_ball":
        V = 8
        A = torch.zeros(3, V, V, dtype=torch.float32)
        A[0] = torch.eye(V)
        # Partition 1: Defense intra-unit (1..7)
        A[1, 0, 0] = 1.0
        for i in range(1, V):
            for j in range(1, V):
                if i != j:
                    A[1, i, j] = 1.0
        # Partition 2: Ball (0) <-> All 7 Defenders (1..7)
        for i in range(1, V):
            A[2, 0, i] = 1.0
            A[2, i, 0] = 1.0
    else:
        raise ValueError(f"Unknown mode: {mode}")

    for k in (1, 2):
        A[k] = A[k] / A[k].sum(dim=-1, keepdim=True).clamp(min=1.0)
    return A


@torch.no_grad()
def compute_offense_ball_batch(
    pos_xy: torch.Tensor,
    speed: torch.Tensor,
    t_sem: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 8 translation-invariant offensive relational features & 4 dynamic edges
    using ONLY [Ball (0), QB (1), Off_1..5 (2..6)] (V = 7).
    """
    B, _, T, V = pos_xy.shape
    assert V == 7
    device = pos_xy.device

    p = pos_xy.permute(0, 2, 3, 1).contiguous()  # (B, T, 7, 2)
    diff = p.unsqueeze(3) - p.unsqueeze(2)
    dist_sq = (diff ** 2).sum(dim=-1)
    dist = torch.sqrt(dist_sq + 1e-6)

    vel = torch.zeros_like(p)
    vel[:, 1:, :, :] = (p[:, 1:, :, :] - p[:, :-1, :, :]) * 10.0
    vel[:, 0, :, :] = vel[:, 1, :, :]

    is_off = torch.zeros(V, dtype=torch.bool, device=device)
    is_off[1:7] = True
    same_mask = is_off.unsqueeze(1) & is_off.unsqueeze(0)
    same_mask.fill_diagonal_(False)
    same_mask[0, 1:7] = True  # Ball's nearest offensive player
    same_mask_4d = same_mask.view(1, 1, V, V)

    # ch 0: Teammate bunch/proximity density
    tm_gauss = torch.exp(-dist_sq / (2.0 * (6.0 ** 2))) * same_mask_4d.float()
    tm_density = tm_gauss.sum(dim=-1)

    # ch 1: Nearest teammate spacing (/15 yd)
    large = torch.full_like(dist, 1e4)
    min_tm_dist = torch.where(same_mask_4d, dist, large).min(dim=-1).values

    # ch 2: Teammate spacing expansion/divergence speed (/10 yd/s)
    expand_speed = torch.zeros_like(min_tm_dist)
    expand_speed[:, 1:, :] = (min_tm_dist[:, 1:, :] - min_tm_dist[:, :-1, :]) * 10.0
    expand_speed[:, 0, :] = expand_speed[:, 1, :]

    # ch 3: Alignment to QB -> Ball line segment (target corridor alignment)
    qb_pos = p[:, :, 1:2, :]    # (B, T, 1, 2)
    ball_pos = p[:, :, 0:1, :]  # (B, T, 1, 2)
    rec_pos = p[:, :, 2:7, :]   # (B, T, 5, 2)
    seg = ball_pos - qb_pos     # (B, T, 1, 2)
    seg_len = torch.sqrt((seg ** 2).sum(dim=-1, keepdim=True) + 1e-6)  # (B, T, 1, 1)
    seg_len_sq = (seg ** 2).sum(dim=-1, keepdim=True).clamp(min=1.0)
    flight_gate = ((seg_len - 1.2) / 3.0).clamp(0.0, 1.0).squeeze(-1)  # (B, T, 1)

    rel_rec = rec_pos - qb_pos  # (B, T, 5, 2)
    proj_u = ((rel_rec * seg).sum(dim=-1, keepdim=True) / seg_len_sq).clamp(0.0, 1.2)  # (B, T, 5, 1)
    closest_pt = qb_pos + proj_u * seg
    perp_sq = ((rec_pos - closest_pt) ** 2).sum(dim=-1)  # (B, T, 5)
    rec_align = torch.exp(-perp_sq / (2.0 * (3.5 ** 2))) * flight_gate
    max_align = rec_align.max(dim=-1, keepdim=True).values
    qb_ball_align = torch.cat([max_align, max_align, rec_align], dim=-1)  # (B, T, 7)

    # ch 4 & 5: Distance from QB and Distance from Ball
    dist_qb = dist[:, :, :, 1] / 20.0
    dist_ball = dist[:, :, :, 0] / 20.0

    # ch 6: Velocity component toward Ball
    to_ball = ball_pos - p
    to_ball_unit = to_ball / (torch.norm(to_ball, dim=-1, keepdim=True) + 1e-4)
    vel_to_ball = (vel * to_ball_unit).sum(dim=-1) / 10.0

    # ch 7: Radial velocity away from QB (route vertical stem expansion speed)
    from_qb = p - qb_pos
    from_qb_unit = from_qb / (torch.norm(from_qb, dim=-1, keepdim=True) + 1e-3)
    radial_vel_qb = (vel * from_qb_unit).sum(dim=-1) / 10.0

    x_rel = torch.stack(
        [
            tm_density,
            min_tm_dist / 15.0,
            expand_speed / 10.0,
            qb_ball_align,
            dist_qb,
            dist_ball,
            vel_to_ball,
            radial_vel_qb,
        ],
        dim=1,
    )  # (B, 8, T=64, V=7)

    # Dynamic edges at T_sem=16
    pair_closing = torch.zeros_like(dist)
    pair_closing[:, 1:, :, :] = ((dist[:, :-1, :, :] - dist[:, 1:, :, :]) * 10.0).clamp(min=0.0)
    pair_closing[:, 0, :, :] = pair_closing[:, 1, :, :]

    chunk = T // t_sem
    dist_sq_sem = dist_sq.view(B, t_sem, chunk, V, V).mean(dim=2)
    closing_sem = pair_closing.view(B, t_sem, chunk, V, V).mean(dim=2)

    intra_mask = same_mask.clone()
    intra_mask.fill_diagonal_(True)
    e0 = torch.exp(-dist_sq_sem / (2.0 * (8.0 ** 2))) * intra_mask.view(1, 1, V, V).float()
    e0 = e0 / e0.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    qb_mask = torch.zeros(V, V, device=device)
    qb_mask[:, 1] = 1.0
    qb_mask[1, :] = 1.0
    e1 = torch.exp(-dist_sq_sem / (2.0 * (12.0 ** 2))) * qb_mask.view(1, 1, V, V)
    e1 = e1 / e1.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e2 = (closing_sem / 8.0) * torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * same_mask.view(1, 1, V, V).float()

    ball_mask = torch.zeros(V, V, device=device)
    ball_mask[:, 0] = 1.0
    ball_mask[0, :] = 1.0
    e3 = torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * ball_mask.view(1, 1, V, V)
    e3 = e3 / e3.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e_sem = torch.stack([e0, e1, e2, e3], dim=1)  # (B, 4, 16, 7, 7)
    return x_rel, e_sem


@torch.no_grad()
def compute_defense_ball_batch(
    pos_xy: torch.Tensor,
    speed: torch.Tensor,
    t_sem: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 8 translation-invariant defensive relational features & 4 dynamic edges
    using ONLY [Ball (0), Def_1..7 (1..7)] (V = 8). ZERO offense/QB coordinates used.
    """
    B, _, T, V = pos_xy.shape
    assert V == 8
    device = pos_xy.device

    p = pos_xy.permute(0, 2, 3, 1).contiguous()  # (B, T, 8, 2)
    diff = p.unsqueeze(3) - p.unsqueeze(2)
    dist_sq = (diff ** 2).sum(dim=-1)
    dist = torch.sqrt(dist_sq + 1e-6)

    vel = torch.zeros_like(p)
    vel[:, 1:, :, :] = (p[:, 1:, :, :] - p[:, :-1, :, :]) * 10.0
    vel[:, 0, :, :] = vel[:, 1, :, :]

    is_def = torch.zeros(V, dtype=torch.bool, device=device)
    is_def[1:8] = True
    same_mask = is_def.unsqueeze(1) & is_def.unsqueeze(0)
    same_mask.fill_diagonal_(False)
    same_mask[0, 1:8] = True  # Ball's nearest defender
    same_mask_4d = same_mask.view(1, 1, V, V)

    # ch 0: Defender zone-pack / help proximity density
    def_gauss = torch.exp(-dist_sq / (2.0 * (6.0 ** 2))) * same_mask_4d.float()
    def_density = def_gauss.sum(dim=-1)

    # ch 1: Nearest defender teammate spacing (/15 yd) [higher = isolated island]
    large = torch.full_like(dist, 1e4)
    min_def_dist = torch.where(same_mask_4d, dist, large).min(dim=-1).values

    # ch 2: Ball closing speed (-d(dist_ball)/dt / 10 yd/s)
    dist_ball_raw = dist[:, :, :, 0]  # (B, T, 8)
    ball_closing = torch.zeros_like(dist_ball_raw)
    ball_closing[:, 1:, :] = (dist_ball_raw[:, :-1, :] - dist_ball_raw[:, 1:, :]) * 10.0
    ball_closing[:, 0, :] = ball_closing[:, 1, :]

    # ch 3: Ball flight-corridor occlusion (Snap Ball p_ball(0) -> Current Ball p_ball(t) vs Defenders 1..7)
    snap_ball = p[:, 0:1, 0:1, :]   # (B, 1, 1, 2)
    ball_pos = p[:, :, 0:1, :]      # (B, T, 1, 2)
    def_pos = p[:, :, 1:8, :]       # (B, T, 7, 2)
    seg = ball_pos - snap_ball      # (B, T, 1, 2)
    seg_len = torch.sqrt((seg ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    seg_len_sq = (seg ** 2).sum(dim=-1, keepdim=True).clamp(min=1.0)
    flight_gate = ((seg_len - 1.5) / 3.5).clamp(0.0, 1.0).squeeze(-1)  # (B, T, 1)

    rel_def = def_pos - snap_ball
    proj_u = ((rel_def * seg).sum(dim=-1, keepdim=True) / seg_len_sq).clamp(0.05, 1.0)
    closest_pt = snap_ball + proj_u * seg
    perp_sq = ((def_pos - closest_pt) ** 2).sum(dim=-1)  # (B, T, 7)
    in_corridor = ((proj_u.squeeze(-1) > 0.05) & (proj_u.squeeze(-1) < 1.08)).float()
    def_occ = torch.exp(-perp_sq / (2.0 * (3.0 ** 2))) * in_corridor * flight_gate
    ball_occ = def_occ.max(dim=-1, keepdim=True).values
    flight_occlusion = torch.cat([ball_occ, def_occ], dim=-1)  # (B, T, 8)

    # ch 4: Depth from snap-ball origin (/20 yd)
    depth_snap = torch.sqrt(((p - snap_ball) ** 2).sum(dim=-1) + 1e-6) / 20.0

    # ch 5: Distance from current Ball (/20 yd)
    dist_ball = dist_ball_raw / 20.0

    # ch 6: Velocity component toward current Ball
    to_ball = ball_pos - p
    to_ball_unit = to_ball / (torch.norm(to_ball, dim=-1, keepdim=True) + 1e-4)
    vel_to_ball = (vel * to_ball_unit).sum(dim=-1) / 10.0

    # ch 7: Entity movement speed (/10 yd/s)
    speed_norm = speed / 10.0

    x_rel = torch.stack(
        [
            def_density,
            min_def_dist / 15.0,
            ball_closing / 10.0,
            flight_occlusion,
            depth_snap,
            dist_ball,
            vel_to_ball,
            speed_norm,
        ],
        dim=1,
    )  # (B, 8, T=64, V=8)

    # Dynamic edges at T_sem=16
    pair_closing = torch.zeros_like(dist)
    pair_closing[:, 1:, :, :] = ((dist[:, :-1, :, :] - dist[:, 1:, :, :]) * 10.0).clamp(min=0.0)
    pair_closing[:, 0, :, :] = pair_closing[:, 1, :, :]

    chunk = T // t_sem
    dist_sq_sem = dist_sq.view(B, t_sem, chunk, V, V).mean(dim=2)
    closing_sem = pair_closing.view(B, t_sem, chunk, V, V).mean(dim=2)

    intra_mask = same_mask.clone()
    intra_mask.fill_diagonal_(True)
    e0 = torch.exp(-dist_sq_sem / (2.0 * (7.0 ** 2))) * intra_mask.view(1, 1, V, V).float()
    e0 = e0 / e0.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e1 = torch.exp(-dist_sq_sem / (2.0 * (14.0 ** 2))) * intra_mask.view(1, 1, V, V).float()
    e1 = e1 / e1.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e2 = (closing_sem / 8.0) * torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * same_mask.view(1, 1, V, V).float()

    ball_mask = torch.zeros(V, V, device=device)
    ball_mask[:, 0] = 1.0
    ball_mask[0, :] = 1.0
    e3 = torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * ball_mask.view(1, 1, V, V)
    e3 = e3 / e3.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e_sem = torch.stack([e0, e1, e2, e3], dim=1)  # (B, 4, 16, 8, 8)
    return x_rel, e_sem


class SingleSideDistanceEdgeGnet(nn.Module):
    def __init__(self, A_init: torch.Tensor, in_channels: int = 8, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        c_mid = out_dim // 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c_mid, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(c_mid),
            nn.GELU(),
            nn.Conv2d(c_mid, c_mid, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(c_mid),
            nn.GELU(),
        )
        self.gcn_layers = nn.ModuleList(
            [
                DynamicDistanceGCNLayer(c_mid, c_mid, A_init),
                DynamicDistanceGCNLayer(c_mid, out_dim, A_init),
                DynamicDistanceGCNLayer(out_dim, out_dim, A_init),
                DynamicDistanceGCNLayer(out_dim, out_dim, A_init),
            ]
        )
        self.tdcn_layers = nn.ModuleList(
            [
                TDCNLayer(c_mid, stride=1, dropout=dropout),
                TDCNLayer(out_dim, stride=1, dropout=dropout),
                TDCNLayer(out_dim, stride=1, dropout=dropout),
                TDCNLayer(out_dim, stride=1, dropout=dropout),
            ]
        )

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for gcn, tdcn in zip(self.gcn_layers, self.tdcn_layers):
            h = tdcn(gcn(h, e))
        return h


class SingleSideSemanticSATDGFormerSSL(nn.Module):
    """Exact variable-node counterpart of SemanticSATDGFormerSSL (`V=7` or `V=8`)."""

    def __init__(
        self,
        A_init: torch.Tensor,
        num_nodes: int,
        in_channels: int = 8,
        d_stream: int = 128,
        d_emb: int = 32,
        proj_dim: int = 128,
        t_sem: int = 16,
        tau: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_nodes = num_nodes
        self.d_emb = d_emb
        self.t_sem = t_sem
        self.tau = tau

        self.gnet = SingleSideDistanceEdgeGnet(A_init=A_init, in_channels=in_channels, out_dim=d_stream)
        self.tnet = EdgeBiasedTnet(in_channels=in_channels, out_dim=d_stream, num_nodes=num_nodes, t_sem=t_sem)

        self.gnet_ema = copy.deepcopy(self.gnet)
        for p in self.gnet_ema.parameters():
            p.requires_grad = False

        self.proj_g = MLPHead(d_stream, d_stream, proj_dim)
        self.proj_g_ema = copy.deepcopy(self.proj_g)
        for p in self.proj_g_ema.parameters():
            p.requires_grad = False

        self.proj_t = MLPHead(d_stream, d_stream, proj_dim)
        self.pred_t = MLPHead(proj_dim, proj_dim // 2, proj_dim)

        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)

        self.semantic_neck = nn.Sequential(
            nn.Conv2d(d_stream * 2, d_stream, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_stream),
            nn.GELU(),
            nn.Conv2d(d_stream, d_emb, kernel_size=1, bias=True),
        )
        self.semantic_norm = nn.LayerNorm(d_emb)

        self.tactical_decoder = nn.Sequential(
            nn.Conv2d(d_emb, d_emb * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(d_emb * 2, in_channels * 2, kernel_size=1),
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.995) -> None:
        for p_q, p_k in zip(self.gnet.parameters(), self.gnet_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)
        for p_q, p_k in zip(self.proj_g.parameters(), self.proj_g_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)

    def _compute_semantic_map(self, feat_g: torch.Tensor, feat_t: torch.Tensor) -> torch.Tensor:
        raw_sem = self.semantic_neck(torch.cat([feat_g, feat_t], dim=1))
        return self.semantic_norm(raw_sem.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def forward(self, x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, 0.5, 1.5)):
        lam_con, lam_distill, lam_tac = lambdas

        feat_g = self.gnet(x_v1, e_v1)
        h_g = feat_g.mean(dim=(2, 3))
        z_g = F.normalize(self.proj_g(h_g), dim=-1)

        with torch.no_grad():
            feat_g_ema = self.gnet_ema(x_v1, e_v1)
            h_g_ema = feat_g_ema.mean(dim=(2, 3))
            z_g_ema = F.normalize(self.proj_g_ema(h_g_ema), dim=-1)

        mask_t64 = mask_t16.repeat_interleave(x_v2.size(2) // mask_t16.size(2), dim=2)
        x_masked = x_v2 * (1.0 - mask_t64) + self.mask_token * mask_t64
        node_vis = 1.0 - 0.7 * mask_t16.unsqueeze(-1)
        e_masked = e_v2 * node_vis

        feat_t = self.tnet(x_masked, e_masked)
        h_t = feat_t.mean(dim=(2, 3))
        z_t = F.normalize(self.proj_t(h_t), dim=-1)
        p_t = F.normalize(self.pred_t(z_t), dim=-1)

        loss_con = symmetric_info_nce(z_g, z_t, tau=self.tau)
        loss_distill = (1.0 - (p_t * z_g_ema).sum(dim=-1)).mean()

        feat_g_masked = self.gnet(x_masked, e_masked)
        sem_masked = self._compute_semantic_map(feat_g_masked, feat_t)
        pred_tac = self.tactical_decoder(sem_masked)

        B, C, T, V = x_v2.shape
        x_t16 = x_v2.view(B, C, self.t_sem, T // self.t_sem, V).mean(dim=3)
        delta_future = torch.zeros_like(x_t16)
        delta_future[:, :, :-2, :] = x_t16[:, :, 2:, :] - x_t16[:, :, :-2, :]
        delta_future[:, :, -2:, :] = x_t16[:, :, -1:, :] - x_t16[:, :, -2:, :]
        target_tac = torch.cat([x_t16, delta_future], dim=1)

        sq_err = (pred_tac - target_tac).pow(2).mean(dim=1, keepdim=True)
        weights = mask_t16 + 0.15 * (1.0 - mask_t16)
        loss_tac = (sq_err * weights).sum() / (weights.sum() + 1e-6)

        loss_total = lam_con * loss_con + lam_distill * loss_distill + lam_tac * loss_tac
        return loss_total, {
            "con": float(loss_con.item()),
            "distill": float(loss_distill.item()),
            "tac": float(loss_tac.item()),
        }

    @torch.no_grad()
    def extract_4d_tensor(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        feat_g = self.gnet_ema(x, e)
        feat_t = self.tnet(x, e)
        sem = self._compute_semantic_map(feat_g, feat_t)
        return sem.permute(0, 3, 2, 1).contiguous()  # (B, V, T=16, D=32)


def build_and_save_single_side_graph(mode: str, plays_npz: Path, out_graph_npz: Path, t_sem: int = 16) -> None:
    t0 = time.time()
    d = np.load(plays_npz)
    raw_full = d["data"].astype(np.float32)  # (N, 3, 64, 14)
    xy_rms = float(d["xy_rms"])
    s_mean = float(d["s_mean"])
    s_std = float(d["s_std"])

    if mode == "offense_ball":
        node_idx = [0, 1, 2, 3, 4, 5, 6]
        node_names = OFF_NODE_NAMES
        feat_names = FEATURE_NAMES_OFF
        compute_fn = compute_offense_ball_batch
    elif mode == "defense_ball":
        node_idx = [0, 7, 8, 9, 10, 11, 12, 13]
        node_names = DEF_NODE_NAMES
        feat_names = FEATURE_NAMES_DEF
        compute_fn = compute_defense_ball_batch
    else:
        raise ValueError(mode)

    raw_sub = raw_full[:, :, :, node_idx]  # (N, 3, 64, V_sub)
    N, _, T, V = raw_sub.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_rel_all = np.empty((N, 8, T, V), dtype=np.float32)
    e_sem_all = np.empty((N, 4, t_sem, V, V), dtype=np.float16)

    for start in range(0, N, 512):
        end = min(N, start + 512)
        batch = torch.from_numpy(raw_sub[start:end]).to(device)
        pos_xy = batch[:, 0:2, :, :] * xy_rms
        speed = batch[:, 2, :, :] * s_std + s_mean
        xr, es = compute_fn(pos_xy, speed, t_sem=t_sem)
        x_rel_all[start:end] = xr.cpu().numpy()
        e_sem_all[start:end] = es.half().cpu().numpy()

    chunk = T // t_sem
    x_rel_phys_t16 = x_rel_all.reshape(N, 8, t_sem, chunk, V).mean(axis=3).astype(np.float32)
    x_geom_t16 = raw_sub.reshape(N, 3, t_sem, chunk, V).mean(axis=3).astype(np.float32)

    rel_mean = x_rel_all.mean(axis=(0, 2, 3), keepdims=True)
    rel_std = x_rel_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_rel_norm = ((x_rel_all - rel_mean) / rel_std).astype(np.float32)

    out_graph_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_graph_npz,
        x_rel=x_rel_norm,
        x_rel_phys_t16=x_rel_phys_t16,
        x_geom_t16=x_geom_t16,
        e_sem=e_sem_all,
        rel_mean=rel_mean.squeeze().astype(np.float32),
        rel_std=rel_std.squeeze().astype(np.float32),
        game_ids=d["game_ids"],
        play_ids=d["play_ids"],
        feature_names=np.array(feat_names),
        node_names=np.array(node_names),
    )
    print(f"[{mode}] Saved tactical graph V={V} -> {out_graph_npz} in {time.time() - t0:.1f}s")


def train_and_extract_single_side(
    mode: str,
    graph_npz: Path,
    ckpt_path: Path,
    out_sem_npz: Path,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    mask_ratio: float = 0.75,
    seed: int = 42,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    d = np.load(graph_npz)
    x_rel_gpu = torch.from_numpy(d["x_rel"].astype(np.float32)).to(device)
    e_sem_gpu = torch.from_numpy(d["e_sem"].astype(np.float32)).to(device)
    N, C_in, T, V = x_rel_gpu.shape
    T_s = e_sem_gpu.size(2)

    A_init = build_single_side_adjacency(mode)
    model = SingleSideSemanticSATDGFormerSSL(
        A_init=A_init,
        num_nodes=V,
        in_channels=C_in,
        d_stream=128,
        d_emb=32,
        proj_dim=128,
        t_sem=T_s,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{mode}] Training SingleSideSemanticSATDGFormerSSL (V={V}, params={n_params:,}) for {epochs} epochs on {device}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    warmup = 4
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / warmup
        if ep < warmup
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup))),
    )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_sem_npz.parent.mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    best_loss = float("inf")
    t0 = time.time()

    for epoch in range(epochs):
        ep_t0 = time.time()
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / 15.0)
        tot_s, con_s, dis_s, tac_s, steps = 0.0, 0.0, 0.0, 0.0, 0

        perm = torch.randperm(N, device=device)
        for s in range(0, N - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_rel_gpu[idx]
            eb = e_sem_gpu[idx]

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
            mask_t16 = sample_t16_mask(batch_size, T_s, V, ratio=mask_ratio, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = model(x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, lam_distill, 1.5))

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            model.update_ema(momentum=0.995)

            tot_s += float(loss.item())
            con_s += logs["con"]
            dis_s += logs["distill"]
            tac_s += logs["tac"]
            steps += 1

        scheduler.step()
        avg_tot = tot_s / steps
        row = {
            "epoch": epoch + 1,
            "loss_total": avg_tot,
            "loss_con": con_s / steps,
            "loss_distill": dis_s / steps,
            "loss_tac": tac_s / steps,
            "sec": time.time() - ep_t0,
        }
        history.append(row)
        if (epoch + 1) % 20 == 0 or epoch == 0 or epoch + 1 == epochs:
            print(
                f"  [{mode}] Epoch {epoch+1:3d}/{epochs} | total={row['loss_total']:.4f} "
                f"(con={row['loss_con']:.4f}, distill={row['loss_distill']:.4f}, tac={row['loss_tac']:.4f}) | {row['sec']:.2f}s"
            )
        if epoch >= 15 and avg_tot < best_loss:
            best_loss = avg_tot
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "metrics": row}, ckpt_path)

    print(f"[{mode}] Training finished in {time.time() - t0:.1f}s! Best loss={best_loss:.4f}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    chunks = []
    with torch.no_grad():
        for start in range(0, N, 256):
            end = min(N, start + 256)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                sem_4d = model.extract_4d_tensor(x_rel_gpu[start:end], e_sem_gpu[start:end])
            chunks.append(sem_4d.float().cpu().numpy())

    X_semantic = np.concatenate(chunks, axis=0)  # (N, V, 16, 32)
    np.savez_compressed(
        out_sem_npz,
        X_semantic=X_semantic,
        game_ids=d["game_ids"],
        play_ids=d["play_ids"],
        node_names=d["node_names"],
        train_history_json=json.dumps(history),
    )
    print(f"[{mode}] Exported 4D semantic tensor {X_semantic.shape} -> {out_sem_npz}")


def evaluate_single_side_tulca(
    mode: str,
    graph_npz: Path,
    sem_npz: Path,
    plays_csv: Path,
    out_dir: Path,
) -> Dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    g_npz = np.load(graph_npz)
    s_npz = np.load(sem_npz)
    game_ids = g_npz["game_ids"]
    play_ids = g_npz["play_ids"]
    node_names = [str(s) for s in g_npz["node_names"]]
    rel_names = [str(s) for s in g_npz["feature_names"]]

    X_geom = np.transpose(g_npz["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)       # (N, V, 16, 3)
    x_rel_phys_t16 = g_npz["x_rel_phys_t16"].astype(np.float32)                       # (N, 8, 16, V)
    X_tac_rule = np.transpose(x_rel_phys_t16, (0, 3, 2, 1)).astype(np.float32)        # (N, V, 16, 8)
    X_semantic = s_npz["X_semantic"].astype(np.float32)                               # (N, V, 16, 32)
    V = X_semantic.shape[1]

    plays_df = pd.read_csv(
        plays_csv,
        usecols=["gameId", "playId", "epa", "playResult", "passResult", "offenseFormation", "playDescription"],
    )
    meta = pd.DataFrame({"gameId": game_ids, "playId": play_ids}).merge(plays_df, on=["gameId", "playId"], how="left")
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yards = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()

    y_breakdown = ((epa >= 1.5) | (yards >= 20.0)).astype(np.int64)
    y_20yd = (yards >= 20.0).astype(np.int64)
    y_complete = (meta["passResult"].astype(str) == "C").astype(np.int64).to_numpy()

    # Exact matched positional noise protocol as tulca_analysis.py (xy_rms = 10.50 on developing_pass, using 11.25 standard)
    rng = np.random.default_rng(123)
    shift_xy = rng.normal(0.0, 3.0 / 11.25, size=(len(X_geom), 1, 1, 2)).astype(np.float32)
    jitter_xy = rng.normal(0.0, 1.0 / 11.25, size=(len(X_geom), V, 16, 2)).astype(np.float32)
    X_geom_noisy = X_geom.copy()
    X_geom_noisy[:, :, :, 0:2] += shift_xy + jitter_xy
    X_tac_noisy = X_tac_rule + rng.normal(0.0, 0.06, size=X_tac_rule.shape).astype(np.float32) * X_tac_rule.std(axis=(0, 1, 2), keepdims=True)
    X_sem_noisy = X_semantic + rng.normal(0.0, 0.04, size=X_semantic.shape).astype(np.float32) * X_semantic.std(axis=(0, 1, 2), keepdims=True)

    bench_breakdown = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_breakdown, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }
    bench_20yd = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_20yd, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_20yd, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_20yd, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }
    bench_complete = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_complete, n_components=(3, 3, 3)),
        "Rule Tactical(8d) + TULCA": evaluate_tulca_cv(X_tac_rule, y_complete, n_components=(3, 3, 3)),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_complete, n_components=(3, 3, 3)),
    }

    # Full-dataset TULCA fit for VA
    X_geom_std, _ = standardize_mode0(X_geom)
    X_sem_std, _ = standardize_mode0(X_semantic)

    gb_geom = float(0.30 * (X_geom_std.size / max(X_geom_std.shape[1:])))
    tulca_geom = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_geom, gamma_b=gb_geom)
    Z_geom_disc = tulca_geom.fit_transform(X_geom_std, y_breakdown)
    pts_geom_disc = project_core_to_2d(Z_geom_disc, y_breakdown)

    tulca_geom.alphas_ = [None] * 3
    tulca_geom.fit_with_new_weights(
        w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]),
        gamma_a=1e-3 * gb_geom, gamma_b=gb_geom,
    )
    Z_geom_cont = tulca_geom.transform(X_geom_std)
    pts_geom_cont = project_core_to_2d(Z_geom_cont, y_breakdown)

    gb_sem = float(0.30 * (X_sem_std.size / max(X_sem_std.shape[1:])))
    tulca_sem = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_sem, gamma_b=gb_sem)
    Z_sem_disc = tulca_sem.fit_transform(X_sem_std, y_breakdown)
    pts_sem_disc = project_core_to_2d(Z_sem_disc, y_breakdown)
    Ms_sem_disc = [M.copy() for M in tulca_sem.Ms_]

    tulca_sem.alphas_ = [None] * 3
    tulca_sem.fit_with_new_weights(
        w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]),
        gamma_a=1e-3 * gb_sem, gamma_b=gb_sem,
    )
    Z_sem_cont = tulca_sem.transform(X_sem_std)
    pts_sem_cont = project_core_to_2d(Z_sem_cont, y_breakdown)

    corrs = plot_mode_projections_va(
        Ms_sem_disc,
        node_names,
        pts_sem_disc[:, 0],
        x_rel_phys_t16,
        rel_names,
        out_dir / "2_tulca_mode_projections_va.png",
    )

    # Save spatiotemporal semantic vulnerability heatmap (V x 16)
    M_feat_top = Ms_sem_disc[2][:, 0]
    sem_comp1_st = np.tensordot(X_sem_std, M_feat_top, axes=([3], [0]))  # (N, V, 16)
    if sem_comp1_st[y_breakdown == 1].mean() < sem_comp1_st[y_breakdown == 0].mean():
        sem_comp1_st = -sem_comp1_st
    sem_diff = sem_comp1_st[y_breakdown == 1].mean(axis=0) - sem_comp1_st[y_breakdown == 0].mean(axis=0)

    np.savez_compressed(
        out_dir / "tulca_results.npz",
        game_ids=game_ids,
        play_ids=play_ids,
        y_breakdown=y_breakdown,
        Z_sem_disc=Z_sem_disc,
        Z_sem_cont=Z_sem_cont,
        Z_geom_disc=Z_geom_disc,
        M_pos=Ms_sem_disc[0],
        M_time=Ms_sem_disc[1],
        M_feat=Ms_sem_disc[2],
        pts_sem_disc=pts_sem_disc,
        pts_sem_cont=pts_sem_cont,
        pts_geom_disc=pts_geom_disc,
        sem_diff=sem_diff,
        node_names=np.array(node_names),
    )

    va_df = meta.copy()
    va_df["is_breakdown"] = y_breakdown
    va_df["sem_tulca_x"] = pts_sem_disc[:, 0]
    va_df["sem_tulca_y"] = pts_sem_disc[:, 1]
    va_df["sem_contrastive_x"] = pts_sem_cont[:, 0]
    va_df["sem_contrastive_y"] = pts_sem_cont[:, 1]
    va_df["geom_tulca_x"] = pts_geom_disc[:, 0]
    va_df["geom_tulca_y"] = pts_geom_disc[:, 1]
    va_df.to_csv(out_dir / "tulca_play_coordinates.csv", index=False, float_format="%.5f")

    report = {
        "perspective": mode,
        "num_nodes": V,
        "node_names": node_names,
        "feature_names": rel_names,
        "tensor_shapes": {
            "baseline_raw_geometry": list(X_geom.shape),
            "ablation_tactical_rules": list(X_tac_rule.shape),
            "proposed_semantic_ai": list(X_semantic.shape),
            "tulca_compressed_core": list(Z_sem_disc.shape),
        },
        "target_task_defensive_breakdown": {
            "cv_5fold_results": bench_breakdown,
            "full_2d_fisher_separation": {
                "raw_discriminant_tulca": round(compute_fisher_ratio_2d(pts_geom_disc, y_breakdown), 4),
                "semantic_discriminant_tulca": round(compute_fisher_ratio_2d(pts_sem_disc, y_breakdown), 4),
                "raw_contrastive_tulca": round(compute_fisher_ratio_2d(pts_geom_cont, y_breakdown), 4),
                "semantic_contrastive_tulca": round(compute_fisher_ratio_2d(pts_sem_cont, y_breakdown), 4),
            },
        },
        "secondary_task_20yd_big_play_cv5": bench_20yd,
        "secondary_task_pass_completion_cv5": bench_complete,
        "top_semantic_axis_tactical_correlations": corrs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "tulca_verification_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[{mode}] Saved TULCA report & VA outputs to {out_dir}")
    return report


def generate_three_perspective_comparison() -> None:
    """Compare Offense+Ball (V=7) vs Defense+Ball (V=8) vs Full All-Entities (V=14)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    full_rep = json.loads((BASE_DIR / "outputs/developing_pass/tulca_va/tulca_verification_report.json").read_text())
    off_rep = json.loads((OUT_ROOT / "offense_ball/tulca_verification_report.json").read_text())
    def_rep = json.loads((OUT_ROOT / "defense_ball/tulca_verification_report.json").read_text())

    full_res = np.load(BASE_DIR / "outputs/developing_pass/tulca_va/tulca_results.npz")
    off_res = np.load(OUT_ROOT / "offense_ball/tulca_results.npz")
    def_res = np.load(OUT_ROOT / "defense_ball/tulca_results.npz")
    y = full_res["y_breakdown"]

    # -------------------------------------------------------------------------
    # Figure 1: Quantitative 3-Perspective Benchmark (ROC-AUC, Noisy AUC, 2D Fisher)
    # -------------------------------------------------------------------------
    perspectives = [
        ("Offense + Ball Only\n(V = 7)", off_rep),
        ("Defense + Ball Only\n(V = 8)", def_rep),
        ("Full Offense + Defense + Ball\n(V = 14)", full_rep),
    ]
    methods = ["Raw (x,y,s) + TULCA", "Rule Tactical(8d) + TULCA", "Semantic AI(32d) + TULCA"]
    m_colors = ["#8C969E", "#55A868", "#D62728"]

    fig1, axes1 = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=200)
    fig1.suptitle(
        "Single-Side Tracking Ablation vs Full 14-Entity Model (N = 3,289 Developing Shotgun Passes)",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    x = np.arange(len(perspectives))
    w = 0.25

    # Panel A: Clean Breakdown 5-Fold ROC-AUC
    for i, (m_name, col) in enumerate(zip(methods, m_colors)):
        vals = [rep["target_task_defensive_breakdown"]["cv_5fold_results"][m_name]["roc_auc_mean"] for _, rep in perspectives]
        bars = axes1[0, 0].bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.9, label=m_name)
        for b, v in zip(bars, vals):
            axes1[0, 0].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes1[0, 0].set_xticks(x)
    axes1[0, 0].set_xticklabels([p for p, _ in perspectives], fontweight="bold")
    axes1[0, 0].set_ylim(0.50, 0.78)
    axes1[0, 0].set_ylabel("5-Fold ROC-AUC")
    axes1[0, 0].set_title("A. Defensive Breakdown 5-Fold ROC-AUC (Clean)", fontsize=11.8, fontweight="bold")
    axes1[0, 0].legend(loc="lower right", fontsize=8.8, frameon=True)

    # Panel B: Positional Shift/Jitter Noise 5-Fold ROC-AUC
    for i, (m_name, col) in enumerate(zip(methods, m_colors)):
        vals = [rep["target_task_defensive_breakdown"]["cv_5fold_results"][m_name]["noisy_shift_roc_auc_mean"] for _, rep in perspectives]
        bars = axes1[0, 1].bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.9, label=m_name)
        for b, v in zip(bars, vals):
            axes1[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes1[0, 1].set_xticks(x)
    axes1[0, 1].set_xticklabels([p for p, _ in perspectives], fontweight="bold")
    axes1[0, 1].set_ylim(0.50, 0.78)
    axes1[0, 1].set_ylabel("5-Fold ROC-AUC under ±3yd Shift + Jitter")
    axes1[0, 1].set_title("B. Positional Noise Robustness (±3yd Shift + ±1yd Jitter)", fontsize=11.8, fontweight="bold")
    axes1[0, 1].legend(loc="lower right", fontsize=8.8, frameon=True)

    # Panel C: Out-of-Sample 5-Fold 2D Fisher Separation (Breakdown)
    for i, (m_name, col) in enumerate(zip(methods, m_colors)):
        vals = [rep["target_task_defensive_breakdown"]["cv_5fold_results"][m_name]["fisher_2d_mean"] for _, rep in perspectives]
        bars = axes1[1, 0].bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.9, label=m_name)
        for b, v in zip(bars, vals):
            axes1[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes1[1, 0].set_xticks(x)
    axes1[1, 0].set_xticklabels([p for p, _ in perspectives], fontweight="bold")
    axes1[1, 0].set_ylim(0.0, 0.22)
    axes1[1, 0].set_ylabel("Out-of-Sample 2D Fisher Separation")
    axes1[1, 0].set_title("C. Unseen 5-Fold Test 2D Fisher Separation Ratio", fontsize=11.8, fontweight="bold")
    axes1[1, 0].legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel D: Pass Completion 5-Fold ROC-AUC
    for i, (m_name, col) in enumerate(zip(methods, m_colors)):
        vals = [rep["secondary_task_pass_completion_cv5"][m_name]["roc_auc_mean"] for _, rep in perspectives]
        bars = axes1[1, 1].bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.9, label=m_name)
        for b, v in zip(bars, vals):
            axes1[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes1[1, 1].set_xticks(x)
    axes1[1, 1].set_xticklabels([p for p, _ in perspectives], fontweight="bold")
    axes1[1, 1].set_ylim(0.50, 0.94)
    axes1[1, 1].set_ylabel("5-Fold ROC-AUC")
    axes1[1, 1].set_title("D. Secondary Task: Pass Completion 5-Fold ROC-AUC", fontsize=11.8, fontweight="bold")
    axes1[1, 1].legend(loc="lower right", fontsize=8.8, frameon=True)

    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    fig1.savefig(OUT_ROOT / "1_three_perspectives_benchmark.png", bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # Figure 2: 2x3 TULCA 2D Latent Space Comparison (Discriminant & Contrastive)
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 3, figsize=(19.5, 12.5), dpi=200)
    fig2.suptitle(
        "Proposed Semantic AI + 4th-Order TULCA 2D Latent Space: Offense+Ball vs Defense+Ball vs Full 14-Entity",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    panels2 = [
        (axes2[0, 0], off_res["pts_sem_disc"], "1A. Offense + Ball (V=7) — Discriminant TULCA"),
        (axes2[0, 1], def_res["pts_sem_disc"], "2A. Defense + Ball (V=8) — Discriminant TULCA"),
        (axes2[0, 2], full_res["pts_sem_disc"], "3A. Full Off+Def+Ball (V=14) — Discriminant TULCA"),
        (axes2[1, 0], off_res["pts_sem_cont"], "1B. Offense + Ball (V=7) — Contrastive TULCA"),
        (axes2[1, 1], def_res["pts_sem_cont"], "2B. Defense + Ball (V=8) — Contrastive TULCA"),
        (axes2[1, 2], full_res["pts_sem_cont"], "3B. Full Off+Def+Ball (V=14) — Contrastive TULCA"),
    ]
    m0 = y == 0
    m1 = y == 1
    for ax, pts, title in panels2:
        fr = compute_fisher_ratio_2d(pts, y)
        lo = np.percentile(pts, 0.4, axis=0)
        hi = np.percentile(pts, 99.6, axis=0)
        ax.scatter(pts[m0, 0], pts[m0, 1], s=6, alpha=0.26, color="#4C72B0", edgecolors="none", rasterized=True, label=f"Normal ({int(m0.sum())})")
        ax.scatter(pts[m1, 0], pts[m1, 1], s=12, alpha=0.68, color="#D62728", edgecolors="none", rasterized=True, label=f"Breakdown ({int(m1.sum())})")
        c0, c1 = pts[m0].mean(axis=0), pts[m1].mean(axis=0)
        ax.scatter([c0[0]], [c0[1]], s=140, marker="X", color="#1B3B6F", edgecolors="white", linewidths=1.4, zorder=6)
        ax.scatter([c1[0]], [c1[1]], s=150, marker="*", color="#8B0000", edgecolors="white", linewidths=1.4, zorder=6)
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], color="black", linestyle="--", linewidth=1.2, zorder=5)
        ax.set_xlim(lo[0] - 0.3, hi[0] + 0.3)
        ax.set_ylim(lo[1] - 0.3, hi[1] + 0.3)
        ax.set_title(f"{title}\n(2D Fisher Separation = {fr:.4f})", fontsize=11.3, fontweight="bold")
        ax.set_xlabel("TULCA CP-Factor 1")
        ax.set_ylabel("TULCA CP-Factor 2")
        ax.legend(loc="upper right", fontsize=8.3, frameon=True, markerscale=1.8)

    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(OUT_ROOT / "2_three_perspectives_tulca_2d_space.png", bbox_inches="tight")
    plt.close(fig2)

    # -------------------------------------------------------------------------
    # Figure 3: Spatio-Temporal Vulnerability Heatmaps & Temporal Weights (Off vs Def)
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(2, 3, figsize=(20, 11.5), dpi=200)
    fig3.suptitle(
        "What Offense-Only vs Defense-Only Semantic AI Learns: Position Factors, Time Curves & Δ Vulnerability",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    t_labels = [f"T{i}" for i in range(1, 17)]
    t_idx = np.arange(1, 17)

    # Row 0: Offense + Ball (V=7)
    sns.heatmap(
        off_res["M_pos"], ax=axes3[0, 0], cmap="RdBu_r", center=0.0, annot=True, fmt=".2f",
        yticklabels=[str(s) for s in off_res["node_names"]], xticklabels=["Comp 1", "Comp 2", "Comp 3"],
    )
    axes3[0, 0].set_title("1A. Offense+Ball: Position Weights M_pos (7×3)", fontsize=11.3, fontweight="bold")

    for k, (col, mk) in enumerate(zip(["#D62728", "#1F77B4", "#2CA02C"], ["o", "s", "^"])):
        axes3[0, 1].plot(t_idx, off_res["M_time"][:, k], color=col, marker=mk, linewidth=2.1, label=f"Time-Comp {k+1}")
    axes3[0, 1].axhline(0.0, color="gray", linestyle="--")
    axes3[0, 1].set_title("1B. Offense+Ball: Temporal Phase Weights M_time", fontsize=11.3, fontweight="bold")
    axes3[0, 1].set_xlabel("Post-Snap Phase (T1 → T16)")
    axes3[0, 1].legend(loc="best", fontsize=8.5)

    sns.heatmap(
        off_res["sem_diff"], ax=axes3[0, 2], cmap="RdBu_r", center=0.0,
        yticklabels=[str(s) for s in off_res["node_names"]], xticklabels=t_labels,
    )
    axes3[0, 2].set_title("1C. Offense+Ball: Δ Semantic Score (Breakdown − Normal)", fontsize=11.3, fontweight="bold")

    # Row 1: Defense + Ball (V=8)
    sns.heatmap(
        def_res["M_pos"], ax=axes3[1, 0], cmap="RdBu_r", center=0.0, annot=True, fmt=".2f",
        yticklabels=[str(s) for s in def_res["node_names"]], xticklabels=["Comp 1", "Comp 2", "Comp 3"],
    )
    axes3[1, 0].set_title("2A. Defense+Ball: Position Weights M_pos (8×3)", fontsize=11.3, fontweight="bold")

    for k, (col, mk) in enumerate(zip(["#D62728", "#1F77B4", "#2CA02C"], ["o", "s", "^"])):
        axes3[1, 1].plot(t_idx, def_res["M_time"][:, k], color=col, marker=mk, linewidth=2.1, label=f"Time-Comp {k+1}")
    axes3[1, 1].axhline(0.0, color="gray", linestyle="--")
    axes3[1, 1].set_title("2B. Defense+Ball: Temporal Phase Weights M_time", fontsize=11.3, fontweight="bold")
    axes3[1, 1].set_xlabel("Post-Snap Phase (T1 → T16)")
    axes3[1, 1].legend(loc="best", fontsize=8.5)

    sns.heatmap(
        def_res["sem_diff"], ax=axes3[1, 2], cmap="RdBu_r", center=0.0,
        yticklabels=[str(s) for s in def_res["node_names"]], xticklabels=t_labels,
    )
    axes3[1, 2].set_title("2C. Defense+Ball: Δ Semantic Score (Breakdown − Normal)", fontsize=11.3, fontweight="bold")

    fig3.tight_layout(rect=[0, 0, 1, 0.96])
    fig3.savefig(OUT_ROOT / "3_offense_vs_defense_mode_factors.png", bbox_inches="tight")
    plt.close(fig3)

    summary = {
        "offense_ball_V7": off_rep,
        "defense_ball_V8": def_rep,
        "full_off_def_ball_V14": full_rep,
    }
    (OUT_ROOT / "single_side_comparison_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[compare] Saved 3-perspective comparison figures & report to {OUT_ROOT}")


def run_one_mode(mode: str, epochs: int) -> None:
    plays_npz = BASE_DIR / "data/nfl_plays_T64_developing_pass.npz"
    plays_csv = DATA_DIR / "plays.csv"
    graph_npz = BASE_DIR / f"data/nfl_tactical_graph_developing_{mode}.npz"
    ckpt_path = BASE_DIR / f"checkpoints/semantic_satdgformer_developing_{mode}.pt"
    out_dir = OUT_ROOT / mode
    sem_npz = out_dir / "semantic_4d_tensor.npz"

    build_and_save_single_side_graph(mode, plays_npz, graph_npz)
    train_and_extract_single_side(mode, graph_npz, ckpt_path, sem_npz, epochs=epochs)
    evaluate_single_side_tulca(mode, graph_npz, sem_npz, plays_csv, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-side (Offense+Ball / Defense+Ball) SA-TDGFormer + TULCA pipeline.")
    parser.add_argument("--mode", type=str, default="all", choices=["offense_ball", "defense_ball", "compare", "all"])
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    if args.mode == "offense_ball":
        run_one_mode("offense_ball", args.epochs)
    elif args.mode == "defense_ball":
        run_one_mode("defense_ball", args.epochs)
    elif args.mode == "compare":
        generate_three_perspective_comparison()
    elif args.mode == "all":
        run_one_mode("offense_ball", args.epochs)
        run_one_mode("defense_ball", args.epochs)
        generate_three_perspective_comparison()


if __name__ == "__main__":
    main()
