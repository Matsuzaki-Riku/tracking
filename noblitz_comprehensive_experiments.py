"""
Comprehensive No-Blitz Developing Pass Experimental Suite (`noblitz_comprehensive_experiments.py`).

Population:
  Open-Field Developing Shotgun Passes strictly WITHOUT Blitz (`numberOfPassRushers <= 4`, `N = 2,492`,
  429 Defensive Breakdowns = 17.2%, 1,693 Completions = 67.9%).

Stages & Experiments:
  [Stage 1: Prior Analyses under Strict No-Blitz Control]
    - `full_14`         : Standard 14-entity (Ball + QB + 5 Off + 7 Def, snap->arrived, 8ch + 4 edges)
    - `team_profiles`   : 32 Offense & 4-DL Defense Team Tactical Profiles & ANOVA/Kruskal Effect Sizes
    - `offense_ball_7`  : Offense + Ball only (V=7, zero defense tracking)
    - `defense_ball_8`  : Defense + Ball only (V=8, zero offense tracking)

  [Stage 2: Data Reduction / Shortcut Elimination Experiments]
    - `players_only_13` : Ball completely removed (V=13: QB + 5 Off + 7 Def, 6 player-only ch + 3 edges)
    - `prethrow_14`     : Time truncated to `ball_snap -> pass_forward` (pre-throw only, median 2.7s)
    - `completions_14`  : Population purified to Completed Passes only (`passResult == "C"`, N=1,693)
    - `primitive_14`    : High-level human tactical indicators (`spatial_pressure`, `pass_lane_occlusion`)
                          removed from input (6 primitive distance/velocity ch only); tests emergent correlation!

  [Stage 3: Spatial Role & Model / SSL / Tensor Structure Ablations]
    - `outside_5`       : Outside 1-on-1 subspace (QB + Off_1,Off_5 + Def_1,Def_7, V=5, no ball)
    - `inside_9`        : Inside zone/slot subspace (QB + Off_2..4 + Def_2..6, V=9, no ball)
    - `gnet_only_14`    : ST-GCN stream only (no Transformer stream)
    - `tnet_only_14`    : Trajectory Transformer stream only (no ST-GCN stream)
    - `no_future_14`    : Without 0.8s future tactical delta prediction (current-state masked reconstruction only)
    - `no_mask_dae_14`  : Mask-free simplified unsupervised learning (Denoising Autoencoder: mask_ratio=0.0)
    - `flat_vs_tulca`   : 4th-Order TULCA (multilinear 3x3x3) vs Flattened 1D PCA+LogReg & Shrinkage-LDA

  [Stage 4: Multi-Task Label Switching (Generalizability) & Master Summary Figures]
    - Reuses the single label-free `full_14` 4D semantic tensor across 4 comparative TULCA tasks:
        1. Defensive Breakdown (`EPA >= 1.5 or Yards >= 20`)
        2. Strict 20+ Yard Explosive Gain (`Yards >= 20`)
        3. Coverage Scheme Identity (`Press-Man Teams [NE,DEN,KC]` vs `Soft-Zone/Dime Teams [IND,LAC,PHI]`)
        4. Situational Leverage (`3rd & 6+ Pass Alert` vs `1st Down Standard`)
    - Exports 5 publication-grade summary figures and `master_noblitz_report.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tulca import TULCA

from models import build_football_adjacency
from sample import MLPHead, symmetric_info_nce
from semantic_satdgformer import DynamicDistanceGCNLayer, EdgeBiasedTnet, augment_tactical, sample_t16_mask, set_seed
from single_side_pipeline import (
    DEF_NODE_NAMES,
    FEATURE_NAMES_DEF,
    FEATURE_NAMES_OFF,
    OFF_NODE_NAMES,
    build_single_side_adjacency,
    compute_defense_ball_batch,
    compute_offense_ball_batch,
)
from tactical_graph import FEATURE_NAMES_REL, NODE_ROLE_NAMES, compute_tactical_batch
from tulca_analysis import (
    compute_fisher_ratio_2d,
    evaluate_tulca_cv,
    project_core_to_2d,
    standardize_mode0,
)


BASE_DIR = Path("/home/riku/SA_TDGFormer")
DATA_DIR = Path("/home/riku/data/nfl")
OUT_DIR = BASE_DIR / "outputs/noblitz_suite"


# =============================================================================
# 1. Mathematically Equivalent Vectorized Fast ST-GCN + TDCN + Dual/Single SSL
# =============================================================================

class FastDynamicDistanceGCNLayer(nn.Module):
    """Vectorized equivalent of DynamicDistanceGCNLayer: fuses static+dynamic 1x1 convs & einsum."""

    def __init__(self, in_ch: int, out_ch: int, A_init: torch.Tensor, num_dyn_edges: int = 4):
        super().__init__()
        self.num_static = A_init.size(0)
        self.num_dyn = num_dyn_edges
        self.out_ch = out_ch
        total_k = self.num_static + self.num_dyn

        self.register_buffer("A_phys", A_init.clone())
        self.A_learn = nn.Parameter(torch.zeros_like(A_init))
        self.dyn_gates = nn.Parameter(torch.full((self.num_dyn,), 0.5))

        self.fused_conv = nn.Conv2d(in_ch, out_ch * total_k, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T_s, V), e: (B, num_dyn, T_s, V, V)
        B, _, T_s, V = x.shape
        total_k = self.num_static + self.num_dyn
        z_all = self.fused_conv(x).view(B, total_k, self.out_ch, T_s, V)

        A_st = (self.A_phys + self.A_learn).view(1, self.num_static, 1, V, V).expand(B, -1, T_s, -1, -1)
        E_dy = e * self.dyn_gates.view(1, self.num_dyn, 1, 1, 1).to(e.dtype)
        G = torch.cat([A_st.to(z_all.dtype), E_dy.to(z_all.dtype)], dim=1)  # (B, total_k, T_s, V, V)

        # z_all: (B, K, C, T_s, V) -> (B, K, T_s, C, V) @ G: (B, K, T_s, V, V) -> sum_K -> (B, C, T_s, V)
        z_bt = z_all.permute(0, 1, 3, 2, 4).contiguous()
        G_typed = G.to(z_bt.dtype)
        out = torch.matmul(z_bt, G_typed).sum(dim=1).permute(0, 2, 1, 3).contiguous()
        return self.act(self.bn(out) + self.down(x))


class FastTDCNLayer(nn.Module):
    """Vectorized equivalent of TDCNLayer: fuses the 4 branch 1x1 pre-projections."""

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        bc = channels // 4
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.d1 = nn.Sequential(
            nn.Conv2d(bc, bc, kernel_size=(5, 1), padding=(2, 0), dilation=(1, 1), bias=False),
            nn.BatchNorm2d(bc),
        )
        self.d2 = nn.Sequential(
            nn.Conv2d(bc, bc, kernel_size=(5, 1), padding=(4, 0), dilation=(2, 1), bias=False),
            nn.BatchNorm2d(bc),
        )
        self.d3 = nn.Sequential(
            nn.Conv2d(bc, bc, kernel_size=(5, 1), padding=(6, 0), dilation=(3, 1), bias=False),
            nn.BatchNorm2d(bc),
        )
        self.mp = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=1, padding=(1, 0)),
            nn.BatchNorm2d(bc),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Dropout(dropout),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1, c2, c3, c4 = self.pre(x).chunk(4, dim=1)
        out = torch.cat([self.d1(c1), self.d2(c2), self.d3(c3), self.mp(c4)], dim=1)
        return self.act(self.proj(out) + x)


class FastDistanceEdgeGnet(nn.Module):
    def __init__(self, A_init: torch.Tensor, in_channels: int = 8, num_dyn_edges: int = 4, out_dim: int = 128):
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
                DynamicDistanceGCNLayer(c_mid, c_mid, A_init, num_dyn_edges=num_dyn_edges),
                DynamicDistanceGCNLayer(c_mid, out_dim, A_init, num_dyn_edges=num_dyn_edges),
                DynamicDistanceGCNLayer(out_dim, out_dim, A_init, num_dyn_edges=num_dyn_edges),
                DynamicDistanceGCNLayer(out_dim, out_dim, A_init, num_dyn_edges=num_dyn_edges),
            ]
        )
        self.tdcn_layers = nn.ModuleList(
            [FastTDCNLayer(c_mid), FastTDCNLayer(out_dim), FastTDCNLayer(out_dim), FastTDCNLayer(out_dim)]
        )

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for gcn, tdcn in zip(self.gcn_layers, self.tdcn_layers):
            h = tdcn(gcn(h, e))
        return h


class FlexibleEdgeBiasedTnet(EdgeBiasedTnet):
    """EdgeBiasedTnet supporting arbitrary num_edge_ch (3 or 4) and num_nodes."""

    def __init__(self, in_channels: int, num_nodes: int, num_edge_ch: int = 4, out_dim: int = 128, t_sem: int = 16):
        super().__init__(in_channels=in_channels, out_dim=out_dim, num_nodes=num_nodes, t_sem=t_sem)
        if num_edge_ch != 4:
            for blk in self.blocks:
                blk.attn_s.edge_proj = nn.Linear(num_edge_ch, blk.attn_s.num_heads)


class ConfigurableSemanticSSL(nn.Module):
    """
    Unified Semantic SA-TDGFormer SSL supporting:
      - Arbitrary V, C_in, C_edge, A_init
      - `stream_mode`: "dual" (proposed), "gnet_only", "tnet_only"
      - `predict_future`: True (current + 0.8s future delta), False (current state only)
    """

    def __init__(
        self,
        A_init: torch.Tensor,
        num_nodes: int,
        in_channels: int = 8,
        num_edge_ch: int = 4,
        d_stream: int = 128,
        d_emb: int = 32,
        proj_dim: int = 128,
        t_sem: int = 16,
        stream_mode: str = "dual",
        predict_future: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_nodes = num_nodes
        self.d_emb = d_emb
        self.t_sem = t_sem
        self.stream_mode = stream_mode
        self.predict_future = predict_future
        self.tau = 0.1

        self.gnet = FastDistanceEdgeGnet(A_init, in_channels=in_channels, num_dyn_edges=num_edge_ch, out_dim=d_stream)
        self.tnet = FlexibleEdgeBiasedTnet(in_channels=in_channels, num_nodes=num_nodes, num_edge_ch=num_edge_ch, out_dim=d_stream, t_sem=t_sem)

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

        neck_in = d_stream * 2 if stream_mode == "dual" else d_stream
        self.semantic_neck = nn.Sequential(
            nn.Conv2d(neck_in, d_stream, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_stream),
            nn.GELU(),
            nn.Conv2d(d_stream, d_emb, kernel_size=1, bias=True),
        )
        self.semantic_norm = nn.LayerNorm(d_emb)

        out_ch = in_channels * 2 if predict_future else in_channels
        self.tactical_decoder = nn.Sequential(
            nn.Conv2d(d_emb, d_emb * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(d_emb * 2, out_ch, kernel_size=1),
        )

        self._ema_online = list(self.gnet.parameters()) + list(self.proj_g.parameters())
        self._ema_target = list(self.gnet_ema.parameters()) + list(self.proj_g_ema.parameters())

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.995) -> None:
        torch._foreach_lerp_(self._ema_target, self._ema_online, 1.0 - momentum)

    def _neck(self, fg: Optional[torch.Tensor], ft: Optional[torch.Tensor]) -> torch.Tensor:
        if self.stream_mode == "dual":
            inp = torch.cat([fg, ft], dim=1)
        elif self.stream_mode == "gnet_only":
            inp = fg
        elif self.stream_mode == "tnet_only":
            inp = ft
        else:
            raise ValueError(self.stream_mode)
        raw = self.semantic_neck(inp)
        return self.semantic_norm(raw.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def forward(self, x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, 0.5, 1.5)):
        lam_con, lam_distill, lam_tac = lambdas

        mask_t64 = mask_t16.repeat_interleave(x_v2.size(2) // mask_t16.size(2), dim=2)
        x_masked = x_v2 * (1.0 - mask_t64) + self.mask_token * mask_t64
        e_masked = e_v2 * (1.0 - 0.7 * mask_t16.unsqueeze(-1))

        if self.stream_mode == "dual":
            feat_g = self.gnet(x_v1, e_v1)
            z_g = F.normalize(self.proj_g(feat_g.mean(dim=(2, 3))), dim=-1)
            with torch.no_grad():
                feat_g_ema = self.gnet_ema(x_v1, e_v1)
                z_g_ema = F.normalize(self.proj_g_ema(feat_g_ema.mean(dim=(2, 3))), dim=-1)

            feat_t = self.tnet(x_masked, e_masked)
            z_t = F.normalize(self.proj_t(feat_t.mean(dim=(2, 3))), dim=-1)
            p_t = F.normalize(self.pred_t(z_t), dim=-1)

            loss_con = symmetric_info_nce(z_g, z_t, tau=self.tau)
            loss_distill = (1.0 - (p_t * z_g_ema).sum(dim=-1)).mean()
            feat_g_masked = self.gnet(x_masked, e_masked)
            sem_masked = self._neck(feat_g_masked, feat_t)
        elif self.stream_mode == "gnet_only":
            feat_g1 = self.gnet(x_v1, e_v1)
            z_g1 = F.normalize(self.proj_g(feat_g1.mean(dim=(2, 3))), dim=-1)
            with torch.no_grad():
                z_g_ema = F.normalize(self.proj_g_ema(self.gnet_ema(x_v1, e_v1).mean(dim=(2, 3))), dim=-1)
            feat_g2 = self.gnet(x_masked, e_masked)
            z_g2 = F.normalize(self.proj_t(feat_g2.mean(dim=(2, 3))), dim=-1)
            p_g2 = F.normalize(self.pred_t(z_g2), dim=-1)
            loss_con = symmetric_info_nce(z_g1, z_g2, tau=self.tau)
            loss_distill = (1.0 - (p_g2 * z_g_ema).sum(dim=-1)).mean()
            sem_masked = self._neck(feat_g2, None)
        elif self.stream_mode == "tnet_only":
            feat_t1 = self.tnet(x_v1, e_v1)
            z_t1 = F.normalize(self.proj_g(feat_t1.mean(dim=(2, 3))), dim=-1)
            feat_t2 = self.tnet(x_masked, e_masked)
            z_t2 = F.normalize(self.proj_t(feat_t2.mean(dim=(2, 3))), dim=-1)
            loss_con = symmetric_info_nce(z_t1, z_t2, tau=self.tau)
            loss_distill = torch.zeros_like(loss_con)
            sem_masked = self._neck(None, feat_t2)
        else:
            raise ValueError(self.stream_mode)

        pred_tac = self.tactical_decoder(sem_masked)
        B, C, T, V = x_v2.shape
        # Reconstruct CLEAN uncorrupted target_x2 (passed via x_v2 clean reference or denoised)
        x_t16 = x_v2.view(B, C, self.t_sem, T // self.t_sem, V).mean(dim=3)
        if self.predict_future:
            delta_future = torch.zeros_like(x_t16)
            delta_future[:, :, :-2, :] = x_t16[:, :, 2:, :] - x_t16[:, :, :-2, :]
            delta_future[:, :, -2:, :] = x_t16[:, :, -1:, :] - x_t16[:, :, -2:, :]
            target_tac = torch.cat([x_t16, delta_future], dim=1)
        else:
            target_tac = x_t16

        sq_err = (pred_tac - target_tac).pow(2).mean(dim=1, keepdim=True)
        weights = mask_t16 + 0.15 * (1.0 - mask_t16)
        loss_tac = (sq_err * weights).sum() / (weights.sum() + 1e-6)

        loss_total = lam_con * loss_con + lam_distill * loss_distill + lam_tac * loss_tac
        return loss_total, loss_con.detach(), loss_distill.detach(), loss_tac.detach()

    @torch.no_grad()
    def extract_4d_tensor(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        fg = self.gnet_ema(x, e) if self.stream_mode in ("dual", "gnet_only") else None
        ft = self.tnet(x, e) if self.stream_mode in ("dual", "tnet_only") else None
        sem = self._neck(fg, ft)
        return sem.permute(0, 3, 2, 1).contiguous()


# =============================================================================
# 2. Tactical Graph Builders for Ball-Removed (V=13 / Outside V=5 / Inside V=9)
# =============================================================================

PLAYER_ONLY_FEAT_NAMES = [
    "spatial_pressure",
    "nearest_opp_cushion",
    "opp_closing_speed",
    "pass_lane_occlusion",
    "dist_from_qb",
    "teammate_spacing",
]


def build_player_sub_adjacency(n_off_skill: int, n_def: int) -> torch.Tensor:
    """
    Nodes: 0 = QB, 1..n_off_skill = Receivers, 1+n_off_skill .. V-1 = Defenders. (NO Ball node)
    """
    V = 1 + n_off_skill + n_def
    A = torch.zeros(3, V, V, dtype=torch.float32)
    A[0] = torch.eye(V)
    off_idx = list(range(0, 1 + n_off_skill))
    def_idx = list(range(1 + n_off_skill, V))

    for i in off_idx:
        for j in off_idx:
            if i != j:
                A[1, i, j] = 1.0
    for i in def_idx:
        for j in def_idx:
            if i != j:
                A[1, i, j] = 1.0
    for i in off_idx:
        for j in def_idx:
            A[2, i, j] = 1.0
            A[2, j, i] = 1.0

    for k in (1, 2):
        A[k] = A[k] / A[k].sum(dim=-1, keepdim=True).clamp(min=1.0)
    return A


@torch.no_grad()
def compute_players_only_tactical_batch(
    pos_xy: torch.Tensor,
    n_off_skill: int,
    n_def: int,
    t_sem: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 6 pure player-relational features & 3 dynamic edges with ZERO ball coordinates.
    Nodes: 0 = QB, 1..n_off_skill = Offense skill, 1+n_off_skill..V-1 = Defenders.
    """
    B, _, T, V = pos_xy.shape
    assert V == 1 + n_off_skill + n_def
    device = pos_xy.device

    p = pos_xy.permute(0, 2, 3, 1).contiguous()
    diff = p.unsqueeze(3) - p.unsqueeze(2)
    dist_sq = (diff ** 2).sum(dim=-1)
    dist = torch.sqrt(dist_sq + 1e-6)

    is_off = torch.zeros(V, dtype=torch.bool, device=device)
    is_def = torch.zeros(V, dtype=torch.bool, device=device)
    is_off[0 : 1 + n_off_skill] = True
    is_def[1 + n_off_skill : V] = True

    opp_mask = (is_off.unsqueeze(1) & is_def.unsqueeze(0)) | (is_def.unsqueeze(1) & is_off.unsqueeze(0))
    same_mask = (is_off.unsqueeze(1) & is_off.unsqueeze(0)) | (is_def.unsqueeze(1) & is_def.unsqueeze(0))
    same_mask.fill_diagonal_(False)

    opp_4d = opp_mask.view(1, 1, V, V)
    same_4d = same_mask.view(1, 1, V, V)
    large = torch.full_like(dist, 1e4)

    # ch 0: Spatial pressure
    pressure = (torch.exp(-dist_sq / (2.0 * (4.5 ** 2))) * opp_4d.float()).sum(dim=-1)
    # ch 1: Nearest opponent cushion (/15 yd)
    min_opp = torch.where(opp_4d, dist, large).min(dim=-1).values
    # ch 2: Opponent closing speed (/10 yd/s)
    closing = torch.zeros_like(min_opp)
    closing[:, 1:, :] = (min_opp[:, :-1, :] - min_opp[:, 1:, :]) * 10.0
    closing[:, 0, :] = closing[:, 1, :]
    # ch 3: Pass-lane occlusion (QB=0 -> Receivers=1..1+n_off_skill vs Defenders)
    qb_pos = p[:, :, 0:1, :]
    rec_pos = p[:, :, 1 : 1 + n_off_skill, :]
    def_pos = p[:, :, 1 + n_off_skill : V, :]
    seg = rec_pos - qb_pos
    seg_len_sq = (seg ** 2).sum(dim=-1, keepdim=True).clamp(min=1.0)
    rel_def = def_pos.unsqueeze(2) - qb_pos.unsqueeze(3)
    proj_u = (rel_def * seg.unsqueeze(3)).sum(dim=-1) / seg_len_sq
    proj_clamped = proj_u.clamp(0.05, 0.98)
    closest_pt = qb_pos.unsqueeze(3) + proj_clamped.unsqueeze(-1) * seg.unsqueeze(3)
    perp_sq = ((def_pos.unsqueeze(2) - closest_pt) ** 2).sum(dim=-1)
    in_corr = ((proj_u > 0.05) & (proj_u < 1.05)).float()
    pair_occ = torch.exp(-perp_sq / (2.0 * (2.5 ** 2))) * in_corr
    rec_occ = pair_occ.max(dim=-1).values
    def_occ = pair_occ.max(dim=2).values
    qb_occ = rec_occ.mean(dim=-1, keepdim=True)
    pass_occ = torch.cat([qb_occ, rec_occ, def_occ], dim=-1)

    # ch 4: Distance from QB (/20 yd)
    dist_qb = dist[:, :, :, 0] / 20.0
    # ch 5: Teammate spacing (/15 yd)
    team_sp = torch.where(same_4d, dist, large).min(dim=-1).values / 15.0

    x_rel = torch.stack([pressure, min_opp / 15.0, closing / 10.0, pass_occ, dist_qb, team_sp], dim=1)

    # 3 pure player dynamic edges (no ball edge)
    pair_closing = torch.zeros_like(dist)
    pair_closing[:, 1:, :, :] = ((dist[:, :-1, :, :] - dist[:, 1:, :, :]) * 10.0).clamp(min=0.0)
    pair_closing[:, 0, :, :] = pair_closing[:, 1, :, :]

    chunk = T // t_sem
    dist_sq_sem = dist_sq.view(B, t_sem, chunk, V, V).mean(dim=2)
    closing_sem = pair_closing.view(B, t_sem, chunk, V, V).mean(dim=2)

    intra_m = same_mask.clone()
    intra_m.fill_diagonal_(True)
    e0 = torch.exp(-dist_sq_sem / (2.0 * (8.0 ** 2))) * intra_m.view(1, 1, V, V).float()
    e0 = e0 / e0.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e1 = torch.exp(-dist_sq_sem / (2.0 * (6.0 ** 2))) * opp_mask.view(1, 1, V, V).float()
    e1 = e1 / e1.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    e2 = (closing_sem / 8.0) * torch.exp(-dist_sq_sem / (2.0 * (10.0 ** 2))) * opp_mask.view(1, 1, V, V).float()
    e_sem = torch.stack([e0, e1, e2], dim=1)  # (B, 3, 16, V, V)
    return x_rel, e_sem


# =============================================================================
# 3. Unified Graph Construction, SSL Training & TULCA Evaluation Runner
# =============================================================================

def prepare_graph_tensors(
    plays_npz_path: Path,
    variant: str,
    play_filter_mask: Optional[np.ndarray] = None,
    t_sem: int = 16,
) -> Dict:
    d = np.load(plays_npz_path)
    raw = d["data"].astype(np.float32)
    gids = d["game_ids"]
    pids = d["play_ids"]
    if play_filter_mask is not None:
        raw = raw[play_filter_mask]
        gids = gids[play_filter_mask]
        pids = pids[play_filter_mask]

    xy_rms = float(d["xy_rms"])
    s_mean = float(d["s_mean"])
    s_std = float(d["s_std"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if variant in ("full_14", "prethrow_14", "completions_14", "primitive_14"):
        node_idx = list(range(14))
        node_names = list(NODE_ROLE_NAMES)
        feat_names = list(FEATURE_NAMES_REL)
        A_init = build_football_adjacency(14)
        mode_kind = "full14"
    elif variant == "offense_ball_7":
        node_idx = [0, 1, 2, 3, 4, 5, 6]
        node_names = list(OFF_NODE_NAMES)
        feat_names = list(FEATURE_NAMES_OFF)
        A_init = build_single_side_adjacency("offense_ball")
        mode_kind = "off7"
    elif variant == "defense_ball_8":
        node_idx = [0, 7, 8, 9, 10, 11, 12, 13]
        node_names = list(DEF_NODE_NAMES)
        feat_names = list(FEATURE_NAMES_DEF)
        A_init = build_single_side_adjacency("defense_ball")
        mode_kind = "def8"
    elif variant == "players_only_13":
        node_idx = list(range(1, 14))
        node_names = list(NODE_ROLE_NAMES[1:])
        feat_names = list(PLAYER_ONLY_FEAT_NAMES)
        A_init = build_player_sub_adjacency(5, 7)
        mode_kind = "players_5_7"
    elif variant == "outside_5":
        # QB (1), Outside WRs (2, 6), Outside DBs (7, 13)
        node_idx = [1, 2, 6, 7, 13]
        node_names = ["QB", "Off_1(OutR)", "Off_5(OutL)", "Def_1(OutR)", "Def_7(OutL)"]
        feat_names = list(PLAYER_ONLY_FEAT_NAMES)
        A_init = build_player_sub_adjacency(2, 2)
        mode_kind = "players_2_2"
    elif variant == "inside_9":
        # QB (1), Inside Off (3, 4, 5), Inside Def (8, 9, 10, 11, 12)
        node_idx = [1, 3, 4, 5, 8, 9, 10, 11, 12]
        node_names = ["QB", "Off_2(In)", "Off_3(Slot)", "Off_4(In)", "Def_2", "Def_3", "Def_4", "Def_5", "Def_6"]
        feat_names = list(PLAYER_ONLY_FEAT_NAMES)
        A_init = build_player_sub_adjacency(3, 5)
        mode_kind = "players_3_5"
    else:
        raise ValueError(variant)

    raw_sub = raw[:, :, :, node_idx]
    N, _, T, V = raw_sub.shape
    c_rel = 6 if mode_kind.startswith("players_") else 8
    c_edge = 3 if mode_kind.startswith("players_") else 4

    x_rel_all = np.empty((N, c_rel, T, V), dtype=np.float32)
    e_sem_all = np.empty((N, c_edge, t_sem, V, V), dtype=np.float16)

    for start in range(0, N, 512):
        end = min(N, start + 512)
        b = torch.from_numpy(raw_sub[start:end]).to(device)
        pos_xy = b[:, 0:2] * xy_rms
        speed = b[:, 2] * s_std + s_mean
        if mode_kind == "full14":
            xr, es = compute_tactical_batch(pos_xy, speed, t_sem=t_sem)
        elif mode_kind == "off7":
            xr, es = compute_offense_ball_batch(pos_xy, speed, t_sem=t_sem)
        elif mode_kind == "def8":
            xr, es = compute_defense_ball_batch(pos_xy, speed, t_sem=t_sem)
        elif mode_kind == "players_5_7":
            xr, es = compute_players_only_tactical_batch(pos_xy, 5, 7, t_sem=t_sem)
        elif mode_kind == "players_2_2":
            xr, es = compute_players_only_tactical_batch(pos_xy, 2, 2, t_sem=t_sem)
        elif mode_kind == "players_3_5":
            xr, es = compute_players_only_tactical_batch(pos_xy, 3, 5, t_sem=t_sem)
        x_rel_all[start:end] = xr.cpu().numpy()
        e_sem_all[start:end] = es.half().cpu().numpy()

    chunk = T // t_sem
    x_rel_phys_full = x_rel_all.reshape(N, c_rel, t_sem, chunk, V).mean(axis=3).astype(np.float32)
    x_geom_t16 = raw_sub.reshape(N, 3, t_sem, chunk, V).mean(axis=3).astype(np.float32)

    # Keep full 8ch physical metrics for emergent correlation test even when primitive_14 drops ch 0 & ch 3 from input!
    full_phys_for_corr = x_rel_phys_full.copy()
    full_feat_names_for_corr = list(feat_names)

    if variant == "primitive_14":
        # Remove human high-level indicators: ch 0 (spatial_pressure) and ch 3 (pass_lane_occlusion)
        keep_ch = [1, 2, 4, 5, 6, 7]
        x_rel_all = x_rel_all[:, keep_ch]
        x_rel_phys_t16 = x_rel_phys_full[:, keep_ch]
        feat_names = [feat_names[i] for i in keep_ch]
    else:
        x_rel_phys_t16 = x_rel_phys_full

    rel_mean = x_rel_all.mean(axis=(0, 2, 3), keepdims=True)
    rel_std = x_rel_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_rel_norm = ((x_rel_all - rel_mean) / rel_std).astype(np.float32)

    return {
        "x_rel": x_rel_norm,
        "x_rel_phys_t16": x_rel_phys_t16,
        "full_phys_for_corr": full_phys_for_corr,
        "full_feat_names_for_corr": full_feat_names_for_corr,
        "x_geom_t16": x_geom_t16,
        "e_sem": e_sem_all,
        "A_init": A_init,
        "game_ids": gids,
        "play_ids": pids,
        "node_names": node_names,
        "feature_names": feat_names,
        "has_ball_node0": variant in ("full_14", "prethrow_14", "completions_14", "primitive_14", "offense_ball_7", "defense_ball_8"),
    }


def train_ssl_and_evaluate(
    exp_id: str,
    bundle: Dict,
    plays_df: pd.DataFrame,
    epochs: int = 120,
    stream_mode: str = "dual",
    predict_future: bool = True,
    mask_ratio: float = 0.75,
    save_4d_tensor: bool = False,
) -> Dict:
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    x_rel_gpu = torch.from_numpy(bundle["x_rel"]).to(device)
    e_sem_gpu = torch.from_numpy(bundle["e_sem"].astype(np.float32)).to(device)
    N, C_in, T, V = x_rel_gpu.shape
    C_edge = e_sem_gpu.size(1)
    T_s = e_sem_gpu.size(2)

    model = ConfigurableSemanticSSL(
        A_init=bundle["A_init"],
        num_nodes=V,
        in_channels=C_in,
        num_edge_ch=C_edge,
        d_stream=128,
        d_emb=32,
        proj_dim=128,
        t_sem=T_s,
        stream_mode=stream_mode,
        predict_future=predict_future,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1.2e-3, weight_decay=1e-4, fused=(device.type == "cuda"))
    warmup = 4
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / warmup
        if ep < warmup
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup))),
    )

    batch_size = 128
    best_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / 15.0)
        tot_gpu = torch.zeros((), device=device)
        steps = 0
        perm = torch.randperm(N, device=device)

        for s in range(0, N - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_rel_gpu[idx]
            eb = e_sem_gpu[idx]

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            if mask_ratio <= 0.0:
                # Mask-free simplified DAE mode: apply stronger denoising corruption on input while reconstructing clean xb
                x_corrupt, e_corrupt = augment_tactical(xb, eb, noise_std=0.22, edge_drop=0.25, scale_jitter=0.12)
                # Feature channel dropout (20%)
                ch_keep = (torch.rand(batch_size, C_in, 1, 1, device=device) >= 0.20).to(xb.dtype)
                x_corrupt = x_corrupt * ch_keep
                mask_t16 = torch.zeros((batch_size, 1, T_s, V), device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    # Pass x_corrupt via mask mechanism or directly: when mask_t16=0, x_masked=x_corrupt, target=xb!
                    # Let's compute DAE loss cleanly against uncorrupted xb:
                    loss, _, _, _ = _forward_dae(model, x_v1, e_v1, x_corrupt, e_corrupt, xb, lam_distill)
            else:
                x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
                mask_t16 = sample_t16_mask(batch_size, T_s, V, ratio=mask_ratio, device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss, _, _, _ = model(x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, lam_distill, 1.5))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if stream_mode in ("dual", "gnet_only"):
                model.update_ema(momentum=0.995)

            tot_gpu += loss.detach()
            steps += 1

        scheduler.step()
        avg_tot = float((tot_gpu / steps).item())
        if epoch >= 15 and avg_tot < best_loss:
            best_loss = avg_tot
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) in (1, 60, epochs):
            print(f"  [{exp_id}] ep {epoch+1:3d}/{epochs} | loss={avg_tot:.4f} | elapsed={time.time()-t0:.1f}s")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    chunks = []
    with torch.no_grad():
        for start in range(0, N, 256):
            end = min(N, start + 256)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                sem_4d = model.extract_4d_tensor(x_rel_gpu[start:end], e_sem_gpu[start:end])
            chunks.append(sem_4d.float().cpu().numpy())
    X_semantic = np.concatenate(chunks, axis=0)  # (N, V, 16, 32)
    train_sec = time.time() - t0

    exp_dir = OUT_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    if save_4d_tensor:
        np.savez_compressed(
            exp_dir / "semantic_4d_tensor.npz",
            X_semantic=X_semantic,
            game_ids=bundle["game_ids"],
            play_ids=bundle["play_ids"],
            node_names=np.array(bundle["node_names"]),
        )

    # TULCA 5-Fold & Full-dataset evaluation
    X_geom = np.transpose(bundle["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_tac = np.transpose(bundle["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)

    meta = pd.DataFrame({"gameId": bundle["game_ids"], "playId": bundle["play_ids"]}).merge(
        plays_df[["gameId", "playId", "epa", "playResult", "passResult"]],
        on=["gameId", "playId"],
        how="left",
    )
    epa = pd.to_numeric(meta["epa"], errors="coerce").fillna(0.0).to_numpy()
    yards = pd.to_numeric(meta["playResult"], errors="coerce").fillna(0.0).to_numpy()
    y_bd = ((epa >= 1.5) | (yards >= 20.0)).astype(np.int64)
    y_20 = (yards >= 20.0).astype(np.int64)
    y_comp = (meta["passResult"].astype(str) == "C").astype(np.int64).to_numpy()

    rng = np.random.default_rng(123)
    shift_xy = rng.normal(0.0, 3.0 / 11.25, size=(N, 1, 1, 2)).astype(np.float32)
    jitter_xy = rng.normal(0.0, 1.0 / 11.25, size=(N, V, 16, 2)).astype(np.float32)
    X_geom_noisy = X_geom.copy()
    X_geom_noisy[:, :, :, 0:2] += shift_xy + jitter_xy
    X_tac_noisy = X_tac + rng.normal(0.0, 0.06, size=X_tac.shape).astype(np.float32) * X_tac.std(axis=(0, 1, 2), keepdims=True)
    X_sem_noisy = X_semantic + rng.normal(0.0, 0.04, size=X_semantic.shape).astype(np.float32) * X_semantic.std(axis=(0, 1, 2), keepdims=True)

    cv_bd = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_bd, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical + TULCA": evaluate_tulca_cv(X_tac, y_bd, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_bd, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }
    cv_20 = {
        "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_20, n_components=(3, 3, 3), noise_test_X=X_geom_noisy),
        "Rule Tactical + TULCA": evaluate_tulca_cv(X_tac, y_20, n_components=(3, 3, 3), noise_test_X=X_tac_noisy),
        "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_20, n_components=(3, 3, 3), noise_test_X=X_sem_noisy),
    }
    cv_comp = None
    if len(np.unique(y_comp)) == 2 and y_comp.min() == 0 and (y_comp == 0).sum() >= 20:
        cv_comp = {
            "Raw (x,y,s) + TULCA": evaluate_tulca_cv(X_geom, y_comp, n_components=(3, 3, 3)),
            "Rule Tactical + TULCA": evaluate_tulca_cv(X_tac, y_comp, n_components=(3, 3, 3)),
            "Semantic AI(32d) + TULCA": evaluate_tulca_cv(X_semantic, y_comp, n_components=(3, 3, 3)),
        }

    # Full-dataset TULCA (Discriminant & Contrastive) + Multilinear physical correlations
    X_geom_std, _ = standardize_mode0(X_geom)
    X_sem_std, _ = standardize_mode0(X_semantic)

    gb_g = float(0.30 * (X_geom_std.size / max(X_geom_std.shape[1:])))
    tg = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_g, gamma_b=gb_g)
    Zg_disc = tg.fit_transform(X_geom_std, y_bd)
    pts_g_disc = project_core_to_2d(Zg_disc, y_bd)
    tg.alphas_ = [None] * 3
    tg.fit_with_new_weights(w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]), gamma_a=1e-3 * gb_g, gamma_b=gb_g)
    pts_g_cont = project_core_to_2d(tg.transform(X_geom_std), y_bd)

    gb_s = float(0.30 * (X_sem_std.size / max(X_sem_std.shape[1:])))
    ts = TULCA(n_components=np.array([3, 3, 3]), gamma_a=1e-3 * gb_s, gamma_b=gb_s)
    Zs_disc = ts.fit_transform(X_sem_std, y_bd)
    pts_s_disc = project_core_to_2d(Zs_disc, y_bd)
    Ms_sem = [M.copy() for M in ts.Ms_]
    ts.alphas_ = [None] * 3
    ts.fit_with_new_weights(w_tg=np.array([0.0, 1.0]), w_bg=np.array([1.0, 0.0]), w_bw=np.array([1.0, 1.0]), gamma_a=1e-3 * gb_s, gamma_b=gb_s)
    Zs_cont = ts.transform(X_sem_std)
    pts_s_cont = project_core_to_2d(Zs_cont, y_bd)

    # Multilinearly weighted physical tactical correlations (excluding Ball slot if node 0 is Ball)
    start_v = 1 if bundle["has_ball_node0"] else 0
    M_pos, M_time = Ms_sem[0], Ms_sem[1]
    w_vt = np.abs(M_pos[start_v:, 0:1]) * np.abs(M_time[None, :, 0])
    w_vt = w_vt / (w_vt.sum() + 1e-12)
    phys_full = np.transpose(bundle["full_phys_for_corr"][:, :, :, start_v:], (0, 3, 2, 1))
    tac_w = np.tensordot(phys_full, w_vt, axes=([1, 2], [0, 1]))
    corrs = {
        fname: round(float(np.corrcoef(pts_s_disc[:, 0], tac_w[:, ci])[0, 1]), 4)
        for ci, fname in enumerate(bundle["full_feat_names_for_corr"])
    }

    np.savez_compressed(
        exp_dir / "tulca_results.npz",
        game_ids=bundle["game_ids"],
        play_ids=bundle["play_ids"],
        y_breakdown=y_bd,
        Z_sem_disc=Zs_disc,
        Z_sem_cont=Zs_cont,
        M_pos=M_pos,
        M_time=M_time,
        M_feat=Ms_sem[2],
        pts_sem_disc=pts_s_disc,
        pts_sem_cont=pts_s_cont,
        pts_geom_disc=pts_g_disc,
        node_names=np.array(bundle["node_names"]),
    )

    rep = {
        "exp_id": exp_id,
        "num_plays": int(N),
        "num_breakdowns": int(y_bd.sum()),
        "num_nodes": int(V),
        "in_channels": int(C_in),
        "stream_mode": stream_mode,
        "predict_future": predict_future,
        "mask_ratio": mask_ratio,
        "best_ssl_loss": round(best_loss, 4),
        "train_sec": round(train_sec, 1),
        "breakdown_cv5": cv_bd,
        "big20_cv5": cv_20,
        "completion_cv5": cv_comp,
        "full_2d_fisher": {
            "raw_disc": round(compute_fisher_ratio_2d(pts_g_disc, y_bd), 4),
            "sem_disc": round(compute_fisher_ratio_2d(pts_s_disc, y_bd), 4),
            "raw_cont": round(compute_fisher_ratio_2d(pts_g_cont, y_bd), 4),
            "sem_cont": round(compute_fisher_ratio_2d(pts_s_cont, y_bd), 4),
        },
        "top_axis_physical_correlations": corrs,
        "time_comp_peak_phase": int(np.argmax(np.abs(M_time[:, 0])) + 1),
    }
    (exp_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(
        f"[DONE {exp_id}] Sem ROC={cv_bd['Semantic AI(32d) + TULCA']['roc_auc_mean']:.4f} "
        f"(Noisy={cv_bd['Semantic AI(32d) + TULCA']['noisy_shift_roc_auc_mean']:.4f}) | "
        f"Unseen Fisher={cv_bd['Semantic AI(32d) + TULCA']['fisher_2d_mean']:.4f} (Raw={cv_bd['Raw (x,y,s) + TULCA']['fisher_2d_mean']:.4f})"
    )
    return rep


def _forward_dae(model: ConfigurableSemanticSSL, x_v1, e_v1, x_corrupt, e_corrupt, x_clean, lam_distill: float):
    """Mask-free Denoising Autoencoder forward pass reconstructing clean x_clean + delta_future."""
    feat_g = model.gnet(x_v1, e_v1)
    z_g = F.normalize(model.proj_g(feat_g.mean(dim=(2, 3))), dim=-1)
    with torch.no_grad():
        z_g_ema = F.normalize(model.proj_g_ema(model.gnet_ema(x_v1, e_v1).mean(dim=(2, 3))), dim=-1)

    feat_t = model.tnet(x_corrupt, e_corrupt)
    z_t = F.normalize(model.proj_t(feat_t.mean(dim=(2, 3))), dim=-1)
    p_t = F.normalize(model.pred_t(z_t), dim=-1)

    loss_con = symmetric_info_nce(z_g, z_t, tau=model.tau)
    loss_distill = (1.0 - (p_t * z_g_ema).sum(dim=-1)).mean()

    feat_g_corr = model.gnet(x_corrupt, e_corrupt)
    sem = model._neck(feat_g_corr, feat_t)
    pred = model.tactical_decoder(sem)

    B, C, T, V = x_clean.shape
    x_t16 = x_clean.view(B, C, model.t_sem, T // model.t_sem, V).mean(dim=3)
    delta = torch.zeros_like(x_t16)
    delta[:, :, :-2, :] = x_t16[:, :, 2:, :] - x_t16[:, :, :-2, :]
    delta[:, :, -2:, :] = x_t16[:, :, -1:, :] - x_t16[:, :, -2:, :]
    target = torch.cat([x_t16, delta], dim=1) if model.predict_future else x_t16
    loss_tac = (pred - target).pow(2).mean()
    loss_total = 1.0 * loss_con + lam_distill * loss_distill + 1.5 * loss_tac
    return loss_total, loss_con.detach(), loss_distill.detach(), loss_tac.detach()


# =============================================================================
# 4. Flattened PCA / Shrinkage-LDA vs 4th-Order TULCA Ablation
# =============================================================================

def run_flat_vs_tulca_ablation(plays_df: pd.DataFrame) -> Dict:
    bundle = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz", "full_14")
    sem_npz = np.load(OUT_DIR / "full_14/semantic_4d_tensor.npz")
    X_sem = sem_npz["X_semantic"].astype(np.float32)  # (2492, 14, 16, 32)
    N, V, T_s, D = X_sem.shape

    meta = pd.DataFrame({"gameId": bundle["game_ids"], "playId": bundle["play_ids"]}).merge(
        plays_df[["gameId", "playId", "epa", "playResult"]],
        on=["gameId", "playId"],
        how="left",
    )
    y = ((meta["epa"].fillna(0) >= 1.5) | (meta["playResult"].fillna(0) >= 20.0)).astype(np.int64).to_numpy()
    rng = np.random.default_rng(123)
    X_sem_noisy = X_sem + rng.normal(0.0, 0.04, size=X_sem.shape).astype(np.float32) * X_sem.std(axis=(0, 1, 2), keepdims=True)

    tulca_res = evaluate_tulca_cv(X_sem, y, n_components=(3, 3, 3), noise_test_X=X_sem_noisy)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pca27_rocs, pca27_noisy, pca27_fish = [], [], []
    lda_rocs, lda_noisy, lda_fish = [], [], []

    X_flat = X_sem.reshape(N, -1)
    X_flat_noisy = X_sem_noisy.reshape(N, -1)

    for tr, te in skf.split(np.zeros(N), y):
        sc = StandardScaler().fit(X_flat[tr])
        F_tr = sc.transform(X_flat[tr])
        F_te = sc.transform(X_flat[te])
        F_te_n = sc.transform(X_flat_noisy[te])

        # Method A: Flattened 27D PCA + LogisticRegression (same 27 dims as TULCA core!)
        pca = PCA(n_components=27, random_state=42).fit(F_tr)
        Z_tr = pca.transform(F_tr)
        Z_te = pca.transform(F_te)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(Z_tr, y[tr])
        pca27_rocs.append(float(roc_auc_score(y[te], clf.predict_proba(Z_te)[:, 1])))
        pca27_noisy.append(float(roc_auc_score(y[te], clf.predict_proba(pca.transform(F_te_n))[:, 1])))
        pca27_fish.append(compute_fisher_ratio_2d(Z_te[:, :2], y[te]))

        # Method B: Flattened Shrinkage LDA (1D discriminant + top orthogonal PC for 2D Fisher)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F_tr, y[tr])
        lda_rocs.append(float(roc_auc_score(y[te], lda.predict_proba(F_te)[:, 1])))
        lda_noisy.append(float(roc_auc_score(y[te], lda.predict_proba(F_te_n)[:, 1])))
        d1_te = lda.decision_function(F_te).reshape(-1, 1)
        pts_lda2 = np.column_stack([d1_te[:, 0], Z_te[:, 0]])
        lda_fish.append(compute_fisher_ratio_2d(pts_lda2, y[te]))

    res = {
        "Proposed_4D_TULCA_27d": tulca_res,
        "Flattened_1D_PCA27_LogReg": {
            "roc_auc_mean": round(float(np.mean(pca27_rocs)), 4),
            "noisy_shift_roc_auc_mean": round(float(np.mean(pca27_noisy)), 4),
            "fisher_2d_mean": round(float(np.mean(pca27_fish)), 4),
        },
        "Flattened_1D_Shrinkage_LDA_7168d": {
            "roc_auc_mean": round(float(np.mean(lda_rocs)), 4),
            "noisy_shift_roc_auc_mean": round(float(np.mean(lda_noisy)), 4),
            "fisher_2d_mean": round(float(np.mean(lda_fish)), 4),
        },
    }
    (OUT_DIR / "flat_vs_tulca_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("[DONE flat_vs_tulca]", json.dumps(res))
    return res


# =============================================================================
# 5. No-Blitz Team Profiles & Multi-Task Label Switching (Generalizability)
# =============================================================================

def run_noblitz_team_profiles(plays_df: pd.DataFrame, games_df: pd.DataFrame) -> Dict:
    bundle = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz", "full_14")
    t_res = np.load(OUT_DIR / "full_14/tulca_results.npz")

    df = pd.DataFrame(
        {
            "gameId": bundle["game_ids"],
            "playId": bundle["play_ids"],
            "is_breakdown": t_res["y_breakdown"],
            "sem_tulca_x": t_res["pts_sem_disc"][:, 0],
            "sem_tulca_y": t_res["pts_sem_disc"][:, 1],
            "sem_contrastive_x": t_res["pts_sem_cont"][:, 0],
            "geom_tulca_x": t_res["pts_geom_disc"][:, 0],
        }
    ).merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "passResult", "personnelO", "personnelD"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(
        games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr"]],
        on="gameId",
        how="left",
    )
    df["offTeam"] = df["possessionTeam"]
    df["defTeam"] = np.where(df["possessionTeam"] == df["homeTeamAbbr"], df["visitorTeamAbbr"], df["homeTeamAbbr"])

    xr = bundle["x_rel_phys_t16"]
    df["off_spacing_early_yd"] = xr[:, 7, 0:4, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_cush_early_yd"] = xr[:, 1, 0:4, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_cush_late_yd"] = xr[:, 1, 11:16, 2:7].mean(axis=(1, 2)) * 15.0
    df["rec_press_early"] = xr[:, 0, 0:5, 2:7].mean(axis=(1, 2))
    df["rec_occlusion"] = xr[:, 3, 6:15, 2:7].mean(axis=(1, 2))
    df["is_dime"] = df["personnelD"].fillna("").str.contains("6 DB|7 DB").astype(float)
    df["is_11pers"] = df["personnelO"].fillna("").str.contains("1 RB, 1 TE, 3 WR").astype(float)

    valid_defs = df["defTeam"].value_counts()[lambda s: s >= 25].index
    df_def = df[df["defTeam"].isin(valid_defs)]

    cols = [
        "is_dime",
        "rec_cush_early_yd",
        "rec_cush_late_yd",
        "rec_press_early",
        "rec_occlusion",
        "off_spacing_early_yd",
        "is_11pers",
        "sem_contrastive_x",
        "sem_tulca_y",
        "sem_tulca_x",
        "geom_tulca_x",
        "is_breakdown",
        "epa",
    ]

    def _stats(sub, gcol):
        out = {}
        for c in cols:
            gs = [g[c].dropna().to_numpy() for _, g in sub.groupby(gcol)]
            f_v, p_v = stats.f_oneway(*gs)
            ss_t = float(((sub[c] - sub[c].mean()) ** 2).sum())
            ss_b = float(sum(len(g) * ((g.mean() - sub[c].mean()) ** 2) for g in gs))
            out[c] = {"F": round(float(f_v), 3), "p": float(p_v), "eta2_pct": round(ss_b / (ss_t + 1e-12) * 100.0, 2)}
        return out

    res = {
        "n_plays_noblitz": int(len(df)),
        "n_off_teams": int(df["offTeam"].nunique()),
        "n_def_teams_ge25": int(len(valid_defs)),
        "offense_anova": _stats(df, "offTeam"),
        "defense_anova": _stats(df_def, "defTeam"),
    }
    t_dir = OUT_DIR / "team_profiles"
    t_dir.mkdir(parents=True, exist_ok=True)
    df.groupby("offTeam")[cols].mean().round(4).to_csv(t_dir / "noblitz_offense_teams.csv")
    df_def.groupby("defTeam")[cols].mean().round(4).to_csv(t_dir / "noblitz_defense_teams.csv")
    (t_dir / "noblitz_team_anova.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("[DONE noblitz_team_profiles] Def sem_contrastive_x:", res["defense_anova"]["sem_contrastive_x"], "vs geom:", res["defense_anova"]["geom_tulca_x"])
    return res


def run_label_switching_experiments(plays_df: pd.DataFrame, games_df: pd.DataFrame) -> Dict:
    """Reuse the single label-free `full_14` 4D semantic tensor across 4 comparative tasks."""
    bundle = prepare_graph_tensors(BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz", "full_14")
    X_geom = np.transpose(bundle["x_geom_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_tac = np.transpose(bundle["x_rel_phys_t16"], (0, 3, 2, 1)).astype(np.float32)
    X_sem = np.load(OUT_DIR / "full_14/semantic_4d_tensor.npz")["X_semantic"].astype(np.float32)

    meta = pd.DataFrame({"gameId": bundle["game_ids"], "playId": bundle["play_ids"]}).merge(
        plays_df[["gameId", "playId", "possessionTeam", "epa", "playResult", "down", "yardsToGo"]],
        on=["gameId", "playId"],
        how="left",
    ).merge(
        games_df[["gameId", "homeTeamAbbr", "visitorTeamAbbr"]],
        on="gameId",
        how="left",
    )
    meta["defTeam"] = np.where(meta["possessionTeam"] == meta["homeTeamAbbr"], meta["visitorTeamAbbr"], meta["homeTeamAbbr"])

    tasks = {
        "1_Defensive_Breakdown": (
            np.ones(len(meta), dtype=bool),
            ((meta["epa"].fillna(0) >= 1.5) | (meta["playResult"].fillna(0) >= 20.0)).astype(np.int64).to_numpy(),
        ),
        "2_Strict_20yd_Explosive": (
            np.ones(len(meta), dtype=bool),
            (meta["playResult"].fillna(0) >= 20.0).astype(np.int64).to_numpy(),
        ),
        "3_PressMan_vs_SoftZone_Scheme": (
            meta["defTeam"].isin(["NE", "DEN", "KC", "IND", "LAC", "PHI"]).to_numpy(),
            meta["defTeam"].isin(["NE", "DEN", "KC"]).astype(np.int64).to_numpy(),
        ),
        "4_3rdLong_vs_1stDown_Situation": (
            ((meta["down"] == 1) | ((meta["down"] == 3) & (meta["yardsToGo"] >= 6))).to_numpy(),
            ((meta["down"] == 3) & (meta["yardsToGo"] >= 6)).astype(np.int64).to_numpy(),
        ),
    }

    out = {}
    for t_name, (sub_mask, y_all) in tasks.items():
        idx = np.flatnonzero(sub_mask)
        y_sub = y_all[idx]
        cv_raw = evaluate_tulca_cv(X_geom[idx], y_sub, n_components=(3, 3, 3))
        cv_tac = evaluate_tulca_cv(X_tac[idx], y_sub, n_components=(3, 3, 3))
        cv_sem = evaluate_tulca_cv(X_sem[idx], y_sub, n_components=(3, 3, 3))
        out[t_name] = {
            "n_plays": int(len(idx)),
            "n_pos": int(y_sub.sum()),
            "Raw_TULCA": cv_raw,
            "Rule_TULCA": cv_tac,
            "Semantic_AI_TULCA": cv_sem,
        }
        print(f"  [LabelSwitch {t_name}] N={len(idx)} | Raw ROC={cv_raw['roc_auc_mean']:.4f} (Fish={cv_raw['fisher_2d_mean']:.4f}) -> Sem ROC={cv_sem['roc_auc_mean']:.4f} (Fish={cv_sem['fisher_2d_mean']:.4f})")

    (OUT_DIR / "label_switching_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


# =============================================================================
# 6. Master Summary Plots & Unified Report Generator
# =============================================================================

def generate_master_figures_and_report() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    exp_keys = [
        "full_14",
        "offense_ball_7",
        "defense_ball_8",
        "players_only_13",
        "prethrow_14",
        "completions_14",
        "primitive_14",
        "outside_5",
        "inside_9",
        "gnet_only_14",
        "tnet_only_14",
        "no_future_14",
        "no_mask_dae_14",
    ]
    reps = {k: json.loads((OUT_DIR / k / "report.json").read_text()) for k in exp_keys}
    flat_rep = json.loads((OUT_DIR / "flat_vs_tulca_report.json").read_text())
    team_rep = json.loads((OUT_DIR / "team_profiles/noblitz_team_anova.json").read_text())
    lbl_rep = json.loads((OUT_DIR / "label_switching_report.json").read_text())

    # -------------------------------------------------------------------------
    # Figure 1: Data Reduction & Entity Perspective Ablation Summary
    # -------------------------------------------------------------------------
    fig1, axes1 = plt.subplots(1, 3, figsize=(20, 6.6), dpi=200)
    fig1.suptitle(
        "No-Blitz Developing Passes (N = 2,492): Entity Perspectives & Data Reduction Ablations (5-Fold CV)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    persp_items = [
        ("Full 14-Entity\n(Off+Def+Ball)", "full_14"),
        ("Players Only\n(No Ball, V=13)", "players_only_13"),
        ("Defense+Ball\n(No Off, V=8)", "defense_ball_8"),
        ("Offense+Ball\n(No Def, V=7)", "offense_ball_7"),
        ("Pre-Throw Only\n(Snap→Throw)", "prethrow_14"),
        ("Completions\nOnly (N=1,693)", "completions_14"),
        ("Primitive 6ch\n(No High-Level)", "primitive_14"),
    ]
    x = np.arange(len(persp_items))
    w = 0.26
    methods = [("Raw (x,y,s) + TULCA", "#8C969E"), ("Rule Tactical + TULCA", "#55A868"), ("Semantic AI(32d) + TULCA", "#D62728")]

    for ax, metric_key, title, ylim in [
        (axes1[0], "roc_auc_mean", "A. Clean Breakdown 5-Fold ROC-AUC", (0.50, 0.89)),
        (axes1[1], "noisy_shift_roc_auc_mean", "B. Position Noise (±3yd Shift+Jitter) ROC-AUC", (0.48, 0.89)),
        (axes1[2], "fisher_2d_mean", "C. Unseen 5-Fold 2D Fisher Separation", (0.00, 0.54)),
    ]:
        for i, (m_name, col) in enumerate(methods):
            vals = [reps[k]["breakdown_cv5"][m_name][metric_key] for _, k in persp_items]
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.9, label=m_name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in persp_items], fontsize=8.4, fontweight="bold", rotation=15)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=11.8, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig1.tight_layout()
    fig1.savefig(OUT_DIR / "1_noblitz_data_reduction_benchmark.png", bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # Figure 2: Spatial Subspaces (Outside vs Inside) & AI Architecture / SSL / Tensor Ablations
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=200)
    fig2.suptitle(
        "No-Blitz Model, SSL Objective, Spatial Role & Tensor Structure Ablations (5-Fold Out-of-Sample CV)",
        fontsize=14.2,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: AI Stream & SSL Objective Ablation
    abl_items = [
        ("Proposed Full\n(Dual + 75%Mask + ΔFuture)", "full_14", "#D62728"),
        ("Gnet Only\n(ST-GCN Stream)", "gnet_only_14", "#1F77B4"),
        ("Tnet Only\n(Transformer Stream)", "tnet_only_14", "#FF7F0E"),
        ("No Future Δ\n(Current State Only)", "no_future_14", "#8E44AD"),
        ("No Mask (DAE)\n(Simplified SSL)", "no_mask_dae_14", "#2CA02C"),
    ]
    xa = np.arange(len(abl_items))
    roc_a = [reps[k]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["roc_auc_mean"] for _, k, _ in abl_items]
    noz_a = [reps[k]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["noisy_shift_roc_auc_mean"] for _, k, _ in abl_items]
    fsh_a = [reps[k]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["fisher_2d_mean"] for _, k, _ in abl_items]

    b1 = axes2[0].bar(xa - 0.18, roc_a, width=0.34, color="#2B5C8F", alpha=0.9, label="Clean 5-Fold ROC-AUC")
    b2 = axes2[0].bar(xa + 0.18, noz_a, width=0.34, color="#D62728", alpha=0.88, label="Noisy 5-Fold ROC-AUC")
    for b, v in list(zip(b1, roc_a)) + list(zip(b2, noz_a)):
        axes2[0].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes2[0].set_xticks(xa)
    axes2[0].set_xticklabels([l for l, _, _ in abl_items], fontsize=8.0, fontweight="bold", rotation=14)
    axes2[0].set_ylim(0.55, 0.76)
    axes2[0].set_title("A. AI Stream & SSL Objective Ablation (ROC-AUC)", fontsize=11.5, fontweight="bold")
    axes2[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: 2D Fisher across AI Ablations + Outside vs Inside + Flat vs 4D TULCA
    comp_b = [
        ("Proposed 4D\nTULCA (Full)", fsh_a[0], "#D62728"),
        ("Gnet Only\n+ 4D TULCA", fsh_a[1], "#1F77B4"),
        ("Tnet Only\n+ 4D TULCA", fsh_a[2], "#FF7F0E"),
        ("No Future Δ\n+ 4D TULCA", fsh_a[3], "#8E44AD"),
        ("No Mask DAE\n+ 4D TULCA", fsh_a[4], "#2CA02C"),
        ("Flattened 1D\nPCA-27", flat_rep["Flattened_1D_PCA27_LogReg"]["fisher_2d_mean"], "#7F8C8D"),
        ("Outside 1v1\n(V=5 NoBall)", reps["outside_5"]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["fisher_2d_mean"], "#E67E22"),
        ("Inside Zone\n(V=9 NoBall)", reps["inside_9"]["breakdown_cv5"]["Semantic AI(32d) + TULCA"]["fisher_2d_mean"], "#17BECF"),
    ]
    xb = np.arange(len(comp_b))
    bars_b = axes2[1].bar(xb, [v for _, v, _ in comp_b], color=[c for _, _, c in comp_b], alpha=0.9)
    for b, (_, v, _) in zip(bars_b, comp_b):
        axes2[1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes2[1].set_xticks(xb)
    axes2[1].set_xticklabels([l for l, _, _ in comp_b], fontsize=7.8, fontweight="bold", rotation=18)
    axes2[1].set_ylim(0.0, max(v for _, v, _ in comp_b) * 1.22)
    axes2[1].set_title("B. Out-of-Sample 2D Fisher Separation Across Variants", fontsize=11.5, fontweight="bold")

    # Panel C: Emergent Tactical Correlations (Full 14 vs No-Ball V=13 vs Primitive-Only 6ch!)
    corr_keys = ["pass_lane_occlusion", "spatial_pressure", "nearest_opp_cushion", "opp_closing_speed", "dist_from_qb", "teammate_spacing"]
    corr_lbls = ["Pass Occlusion", "Spatial Pressure", "Enemy Cushion", "Closing Speed", "Dist from QB", "Team Spacing"]
    yc = np.arange(len(corr_keys))
    hc = 0.25
    for idx_c, (k_exp, lbl_exp, col_c) in enumerate([
        ("full_14", "Full 14-Entity (8ch)", "#D62728"),
        ("players_only_13", "No-Ball Players Only (V=13)", "#1F77B4"),
        ("primitive_14", "Primitive 6ch (Occlusion/Pressure Hidden!)", "#2CA02C"),
    ]):
        c_dict = reps[k_exp]["top_axis_physical_correlations"]
        vals_c = [c_dict.get(ck, 0.0) for ck in corr_keys]
        axes2[2].barh(yc + (idx_c - 1) * hc, vals_c, height=hc, color=col_c, alpha=0.9, label=lbl_exp)
    axes2[2].axvline(0.0, color="black", linewidth=1.0)
    axes2[2].set_yticks(yc)
    axes2[2].set_yticklabels(corr_lbls, fontsize=9.0, fontweight="bold")
    axes2[2].set_xlim(-0.80, 0.85)
    axes2[2].set_xlabel("Pearson r with Top TULCA Semantic Axis")
    axes2[2].set_title("C. Tactical Axis Correlations (incl. Hidden High-Level Metrics!)", fontsize=11.5, fontweight="bold")
    axes2[2].legend(loc="lower right", fontsize=7.8, frameon=True)

    fig2.tight_layout()
    fig2.savefig(OUT_DIR / "2_noblitz_architecture_and_emergent_correlations.png", bbox_inches="tight")
    plt.close(fig2)

    # -------------------------------------------------------------------------
    # Figure 3: Multi-Task Label Switching & No-Blitz Team Variance
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=200)
    fig3.suptitle(
        "Generalizability of Single Label-Free 4D Semantic Tensor Across Tasks & No-Blitz Team Variance",
        fontsize=14.2,
        fontweight="bold",
        y=1.01,
    )
    t_names = list(lbl_rep.keys())
    t_short = ["1. Breakdown\n(N=2,492)", "2. 20+yd Gain\n(N=2,492)", "3. PressMan vs\nSoftZone (N=551)", "4. 3rd&Long vs\n1stDown (N=1,488)"]
    # Dynamic play counts in label
    t_short = [
        f"1. Breakdown\n(N={lbl_rep[t_names[0]]['n_plays']})",
        f"2. 20+yd Gain\n(N={lbl_rep[t_names[1]]['n_plays']})",
        f"3. Man vs Zone\nTeams (N={lbl_rep[t_names[2]]['n_plays']})",
        f"4. 3rd&6+ vs\n1stDown (N={lbl_rep[t_names[3]]['n_plays']})",
    ]
    xt = np.arange(len(t_names))
    for i, (m_k, m_lbl, col) in enumerate([
        ("Raw_TULCA", "Raw (x,y,s) + TULCA", "#8C969E"),
        ("Rule_TULCA", "Rule Tactical + TULCA", "#55A868"),
        ("Semantic_AI_TULCA", "Semantic AI(32d) + TULCA (Frozen)", "#D62728"),
    ]):
        v_roc = [lbl_rep[tn][m_k]["roc_auc_mean"] for tn in t_names]
        v_fsh = [lbl_rep[tn][m_k]["fisher_2d_mean"] for tn in t_names]
        b_r = axes3[0].bar(xt + (i - 1) * w, v_roc, width=w, color=col, alpha=0.9, label=m_lbl)
        b_f = axes3[1].bar(xt + (i - 1) * w, v_fsh, width=w, color=col, alpha=0.9, label=m_lbl)
        for b, v in zip(b_r, v_roc):
            axes3[0].text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        for b, v in zip(b_f, v_fsh):
            axes3[1].text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    axes3[0].set_xticks(xt)
    axes3[0].set_xticklabels(t_short, fontsize=8.8, fontweight="bold")
    axes3[0].set_ylim(0.50, 0.90)
    axes3[0].set_title("A. Multi-Task 5-Fold ROC-AUC (Zero Retraining)", fontsize=11.5, fontweight="bold")
    axes3[0].legend(loc="lower right", fontsize=8.0, frameon=True)

    axes3[1].set_xticks(xt)
    axes3[1].set_xticklabels(t_short, fontsize=8.8, fontweight="bold")
    axes3[1].set_ylim(0.0, max(lbl_rep[tn]["Semantic_AI_TULCA"]["fisher_2d_mean"] for tn in t_names) * 1.25)
    axes3[1].set_title("B. Multi-Task Out-of-Sample 2D Fisher Separation", fontsize=11.5, fontweight="bold")
    axes3[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel C: No-Blitz Defense Team Variance (eta^2 %)
    d_an = team_rep["defense_anova"]
    d_show = [
        ("is_dime", "Dime 6+DB Rate"),
        ("rec_cush_early_yd", "Early Cushion (T1-4)"),
        ("sem_contrastive_x", "Semantic Contrastive TULCA-1"),
        ("rec_press_early", "Early Spatial Pressure"),
        ("rec_cush_late_yd", "Late Cushion (T12-16)"),
        ("rec_occlusion", "Pass-Lane Occlusion"),
        ("sem_tulca_y", "Semantic Discriminant TULCA-2"),
        ("sem_tulca_x", "Semantic Discriminant TULCA-1"),
        ("geom_tulca_x", "Raw (x,y,s) TULCA-1"),
        ("is_breakdown", "Breakdown Rate (Outcome)"),
        ("epa", "EPA Allowed (Outcome)"),
    ][::-1]
    vals_d = [d_an[k]["eta2_pct"] for k, _ in d_show]
    p_d = [d_an[k]["p"] for k, _ in d_show]
    cols_d = ["#B0B7BF" if pv >= 0.05 else ("#D62728" if "sem_" in k else ("#7F8C8D" if "geom_" in k else "#2B5C8F")) for (k, _), pv in zip(d_show, p_d)]
    bars_d = axes3[2].barh([l for _, l in d_show], vals_d, color=cols_d, alpha=0.9)
    for b, v, pv in zip(bars_d, vals_d, p_d):
        sig = "***" if pv < 1e-4 else ("*" if pv < 0.05 else "n.s.")
        axes3[2].text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.1f}% ({sig})", va="center", fontsize=8.2)
    axes3[2].set_xlim(0, max(vals_d) * 1.24)
    axes3[2].set_xlabel("Defense Between-Team η² (%) [Strictly No-Blitz ≤4 Rushers]")
    axes3[2].set_title("C. No-Blitz Defense Team Variance Explained (η²)", fontsize=11.5, fontweight="bold")

    fig3.tight_layout()
    fig3.savefig(OUT_DIR / "3_noblitz_multitask_and_team_variance.png", bbox_inches="tight")
    plt.close(fig3)

    master = {
        "population": "No-Blitz Open-Field Developing Shotgun Passes (numberOfPassRushers <= 4, N = 2,492)",
        "experiments": reps,
        "flattened_vs_4d_tulca": flat_rep,
        "noblitz_team_anova": team_rep,
        "multitask_label_switching": lbl_rep,
    }
    (OUT_DIR / "master_noblitz_report.json").write_text(json.dumps(master, indent=2, ensure_ascii=False))
    print(f"[MASTER] Saved all figures and master_noblitz_report.json to {OUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="", choices=["", "stage1", "stage2", "stage3", "stage4"])
    parser.add_argument("--exp", type=str, default="")
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plays_df = pd.read_csv(DATA_DIR / "plays.csv")
    games_df = pd.read_csv(DATA_DIR / "games.csv")
    arr_npz = BASE_DIR / "data/nfl_plays_T64_noblitz_arrived.npz"
    pre_npz = BASE_DIR / "data/nfl_plays_T64_noblitz_prethrow.npz"

    if args.exp:
        e = args.exp
        if e == "full_14":
            train_ssl_and_evaluate("full_14", prepare_graph_tensors(arr_npz, "full_14"), plays_df, epochs=args.epochs, save_4d_tensor=True)
            run_noblitz_team_profiles(plays_df, games_df)
        elif e in ("offense_ball_7", "defense_ball_8", "players_only_13", "primitive_14", "outside_5", "inside_9"):
            train_ssl_and_evaluate(e, prepare_graph_tensors(arr_npz, e), plays_df, epochs=args.epochs)
        elif e == "prethrow_14":
            train_ssl_and_evaluate("prethrow_14", prepare_graph_tensors(pre_npz, "prethrow_14"), plays_df, epochs=args.epochs)
        elif e == "completions_14":
            d_arr = np.load(arr_npz)
            m_arr = pd.DataFrame({"gameId": d_arr["game_ids"], "playId": d_arr["play_ids"]}).merge(
                plays_df[["gameId", "playId", "passResult"]], on=["gameId", "playId"], how="left"
            )
            cm = (m_arr["passResult"].astype(str) == "C").to_numpy()
            train_ssl_and_evaluate("completions_14", prepare_graph_tensors(arr_npz, "completions_14", play_filter_mask=cm), plays_df, epochs=args.epochs)
        elif e == "gnet_only_14":
            train_ssl_and_evaluate(e, prepare_graph_tensors(arr_npz, "full_14"), plays_df, epochs=args.epochs, stream_mode="gnet_only")
        elif e == "tnet_only_14":
            train_ssl_and_evaluate(e, prepare_graph_tensors(arr_npz, "full_14"), plays_df, epochs=args.epochs, stream_mode="tnet_only")
        elif e == "no_future_14":
            train_ssl_and_evaluate(e, prepare_graph_tensors(arr_npz, "full_14"), plays_df, epochs=args.epochs, predict_future=False)
        elif e == "no_mask_dae_14":
            train_ssl_and_evaluate(e, prepare_graph_tensors(arr_npz, "full_14"), plays_df, epochs=args.epochs, mask_ratio=0.0)
        elif e == "flat_vs_tulca":
            run_flat_vs_tulca_ablation(plays_df)
        else:
            raise ValueError(f"Unknown --exp {e}")
        return

    if args.stage == "stage1":
        b_full = prepare_graph_tensors(arr_npz, "full_14")
        train_ssl_and_evaluate("full_14", b_full, plays_df, epochs=args.epochs, save_4d_tensor=True)
        run_noblitz_team_profiles(plays_df, games_df)

        b_off = prepare_graph_tensors(arr_npz, "offense_ball_7")
        train_ssl_and_evaluate("offense_ball_7", b_off, plays_df, epochs=args.epochs)

        b_def = prepare_graph_tensors(arr_npz, "defense_ball_8")
        train_ssl_and_evaluate("defense_ball_8", b_def, plays_df, epochs=args.epochs)

    elif args.stage == "stage2":
        b_p13 = prepare_graph_tensors(arr_npz, "players_only_13")
        train_ssl_and_evaluate("players_only_13", b_p13, plays_df, epochs=args.epochs)

        b_pre = prepare_graph_tensors(pre_npz, "prethrow_14")
        train_ssl_and_evaluate("prethrow_14", b_pre, plays_df, epochs=args.epochs)

        # Completions only filter (`passResult == "C"`)
        d_arr = np.load(arr_npz)
        m_arr = pd.DataFrame({"gameId": d_arr["game_ids"], "playId": d_arr["play_ids"]}).merge(
            plays_df[["gameId", "playId", "passResult"]], on=["gameId", "playId"], how="left"
        )
        comp_mask = (m_arr["passResult"].astype(str) == "C").to_numpy()
        b_comp = prepare_graph_tensors(arr_npz, "completions_14", play_filter_mask=comp_mask)
        train_ssl_and_evaluate("completions_14", b_comp, plays_df, epochs=args.epochs)

        b_prim = prepare_graph_tensors(arr_npz, "primitive_14")
        train_ssl_and_evaluate("primitive_14", b_prim, plays_df, epochs=args.epochs)

    elif args.stage == "stage3":
        b_out = prepare_graph_tensors(arr_npz, "outside_5")
        train_ssl_and_evaluate("outside_5", b_out, plays_df, epochs=args.epochs)

        b_in = prepare_graph_tensors(arr_npz, "inside_9")
        train_ssl_and_evaluate("inside_9", b_in, plays_df, epochs=args.epochs)

        b_full = prepare_graph_tensors(arr_npz, "full_14")
        train_ssl_and_evaluate("gnet_only_14", b_full, plays_df, epochs=args.epochs, stream_mode="gnet_only")
        train_ssl_and_evaluate("tnet_only_14", b_full, plays_df, epochs=args.epochs, stream_mode="tnet_only")
        train_ssl_and_evaluate("no_future_14", b_full, plays_df, epochs=args.epochs, predict_future=False)
        train_ssl_and_evaluate("no_mask_dae_14", b_full, plays_df, epochs=args.epochs, mask_ratio=0.0)

        run_flat_vs_tulca_ablation(plays_df)

    elif args.stage == "stage4":
        run_label_switching_experiments(plays_df, games_df)
        generate_master_figures_and_report()


if __name__ == "__main__":
    main()
