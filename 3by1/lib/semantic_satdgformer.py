"""
Distance-Edge Semantic SA-TDGFormer SSL (`semantic_satdgformer.py`):
Learns a noise-robust, translation-invariant high-order tactical semantic space
for every (Play, Position v, Time phase t), outputting the 4th-order tensor:

    X_semantic: (N=9985, V=14, T=16, D_emb=32)

Architecture highlights:
  - Input: 8-ch translation-invariant relational node features + 4-ch dynamic distance/closing edges
  - Stream 1 (DistanceEdgeGnet): Time-varying distance-edge ST-GCN + Multi-scale TDCN
  - Stream 2 (EdgeBiasedTnet): Spatio-Temporal Trajectory Transformer with pairwise distance-edge bias
  - Node-Time Semantic Bottleneck: Fuses Gnet_ema + Tnet per (v, t) into D_emb=32 semantic channels
  - SSL Objectives (label-free, extending sample.py & loop.py):
      1. Cross-stream Symmetric InfoNCE (z_g vs z_t)
      2. Asymmetric EMA Self-Distillation (Gnet_ema -> Tnet) with warmup
      3. Masked Current + Future Tactical State Prediction from the D_emb=32 bottleneck
         (predicting masked pressure, cushion, pass-lane occlusion & 0.8s-ahead tactical delta)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import TDCNLayer, build_football_adjacency
from sample import MLPHead, symmetric_info_nce


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DynamicDistanceGCNLayer(nn.Module):
    """
    Spatio-Temporal Graph Convolution combining:
      - 3 static/learnable role-topology partitions (self, intra-team, cross-team)
      - 4 dynamic time-varying distance/closing-speed edge channels E[:, k, t, u, v]
    Input:
      x: (B, C_in, T_s=16, V=14)
      e: (B, 4, T_s=16, V=14, V=14)
    """

    def __init__(self, in_ch: int, out_ch: int, A_init: torch.Tensor, num_dyn_edges: int = 4):
        super().__init__()
        self.num_static = A_init.size(0)
        self.num_dyn = num_dyn_edges

        self.register_buffer("A_phys", A_init.clone())
        self.A_learn = nn.Parameter(torch.zeros_like(A_init))

        self.static_convs = nn.ModuleList(
            [nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) for _ in range(self.num_static)]
        )
        self.dyn_convs = nn.ModuleList(
            [nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) for _ in range(self.num_dyn)]
        )
        self.dyn_gates = nn.Parameter(torch.full((self.num_dyn,), 0.5))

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
        out = None
        # Static + learnable role graph propagation
        for k in range(self.num_static):
            A_k = self.A_phys[k] + self.A_learn[k]  # (V, V)
            z = self.static_convs[k](x)
            z = torch.einsum("bctu,uv->bctv", z, A_k)
            out = z if out is None else out + z

        # Dynamic time-varying distance/closing-speed edge propagation
        for m in range(self.num_dyn):
            z = self.dyn_convs[m](x)
            E_m = e[:, m]  # (B, T_s, V, V)
            z = torch.einsum("bctu,btuv->bctv", z, E_m) * self.dyn_gates[m]
            out = out + z

        return self.act(self.bn(out) + self.down(x))


class DistanceEdgeGnet(nn.Module):
    """
    Input : x (B, C_in=8, T=64, V=14), e (B, 4, T_s=16, V=14, V=14)
    Output: (B, D_g=128, T_s=16, V=14)
    """

    def __init__(self, in_channels: int = 8, out_dim: int = 128, num_nodes: int = 14, dropout: float = 0.1):
        super().__init__()
        A_init = build_football_adjacency(num_nodes)
        c_mid = out_dim // 2  # 64

        # Temporal stem: T=64 -> T=32 -> T=16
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
        h = self.stem(x)  # (B, 64, 16, 14)
        for gcn, tdcn in zip(self.gcn_layers, self.tdcn_layers):
            h = tdcn(gcn(h, e))
        return h  # (B, 128, 16, 14)


class EdgeBiasedSpatialAttention(nn.Module):
    """Multi-head spatial self-attention with pairwise distance-edge bias."""

    def __init__(self, dim: int, num_heads: int = 4, num_edge_ch: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.edge_proj = nn.Linear(num_edge_ch, num_heads)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_btvv: torch.Tensor) -> torch.Tensor:
        # x: (B*T_s, V, D), edge_btvv: (B*T_s, V, V, C_e)
        N, V, D = x.shape
        qkv = self.qkv(x).reshape(N, V, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (N, H, V, head_dim)
        attn_bias = self.edge_proj(edge_btvv).permute(0, 3, 1, 2).contiguous()  # (N, H, V, V)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(N, V, D)
        return self.proj_drop(self.proj(out))


class EdgeBiasedSTBlock(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm_s1 = nn.LayerNorm(dim)
        self.attn_s = EdgeBiasedSpatialAttention(dim, num_heads=num_heads, dropout=dropout)
        self.norm_s2 = nn.LayerNorm(dim)
        self.ffn_s = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout)
        )

        self.norm_t1 = nn.LayerNorm(dim)
        self.qkv_t = nn.Linear(dim, dim * 3)
        self.proj_t = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.norm_t2 = nn.LayerNorm(dim)
        self.ffn_t = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, edge_btvv: torch.Tensor) -> torch.Tensor:
        # x: (B, T_s, V, D)
        B, T_s, V, D = x.shape
        xs = x.reshape(B * T_s, V, D)
        xs = xs + self.attn_s(self.norm_s1(xs), edge_btvv)
        xs = xs + self.ffn_s(self.norm_s2(xs))
        x = xs.reshape(B, T_s, V, D)

        # Temporal self-attention across T_s for each node V
        xt = x.permute(0, 2, 1, 3).contiguous().reshape(B * V, T_s, D)
        xt_norm = self.norm_t1(xt)
        qkv = self.qkv_t(xt_norm).reshape(B * V, T_s, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        at = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        at = self.proj_t(at.transpose(1, 2).reshape(B * V, T_s, D))
        xt = xt + at
        xt = xt + self.ffn_t(self.norm_t2(xt))
        return xt.reshape(B, V, T_s, D).permute(0, 2, 1, 3).contiguous()


class EdgeBiasedTnet(nn.Module):
    """
    Trajectory Transformer stream with distance-edge spatial bias.
    Input : x (B, C_in=8, T=64, V=14), e (B, 4, T_s=16, V=14, V=14)
    Output: (B, D_t=128, T_s=16, V=14)
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_dim: int = 128,
        num_nodes: int = 14,
        t_sem: int = 16,
        patch_t: int = 4,
        depth: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_dim, kernel_size=(patch_t, 1), stride=(patch_t, 1), bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.pos_v = nn.Parameter(torch.zeros(1, 1, num_nodes, out_dim))
        self.pos_t = nn.Parameter(torch.zeros(1, t_sem, 1, out_dim))
        nn.init.trunc_normal_(self.pos_v, std=0.02)
        nn.init.trunc_normal_(self.pos_t, std=0.02)

        self.blocks = nn.ModuleList(
            [EdgeBiasedSTBlock(dim=out_dim, num_heads=num_heads, dropout=dropout) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # x: (B, 8, 64, 14), e: (B, 4, 16, 14, 14)
        B, _, _, V = x.shape
        h = self.stem(x).permute(0, 2, 3, 1).contiguous()  # (B, 16, 14, D)
        T_s = h.size(1)
        h = h + self.pos_v + self.pos_t

        edge_btvv = e.permute(0, 2, 3, 4, 1).contiguous().reshape(B * T_s, V, V, e.size(1))
        for blk in self.blocks:
            h = blk(h, edge_btvv)
        h = self.norm_out(h)
        return h.permute(0, 3, 1, 2).contiguous()  # (B, D, 16, 14)


class SemanticSATDGFormerSSL(nn.Module):
    """
    Self-supervised dual-stream model producing per-(node, timestep) semantic vectors (D_emb=32).
    """

    def __init__(
        self,
        in_channels: int = 8,
        d_stream: int = 128,
        d_emb: int = 32,
        proj_dim: int = 128,
        t_sem: int = 16,
        tau: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_emb = d_emb
        self.t_sem = t_sem
        self.tau = tau

        self.gnet = DistanceEdgeGnet(in_channels=in_channels, out_dim=d_stream)
        self.tnet = EdgeBiasedTnet(in_channels=in_channels, out_dim=d_stream, t_sem=t_sem)

        self.gnet_ema = copy.deepcopy(self.gnet)
        for p in self.gnet_ema.parameters():
            p.requires_grad = False

        self.proj_g = MLPHead(d_stream, d_stream, proj_dim)
        self.proj_g_ema = copy.deepcopy(self.proj_g)
        for p in self.proj_g_ema.parameters():
            p.requires_grad = False

        self.proj_t = MLPHead(d_stream, d_stream, proj_dim)
        self.pred_t = MLPHead(proj_dim, proj_dim // 2, proj_dim)

        # Learnable mask tokens for node relational features & edges
        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)

        # Semantic Bottleneck Neck: fuses (feat_g, feat_t) -> D_emb=32 per (t, v)
        self.semantic_neck = nn.Sequential(
            nn.Conv2d(d_stream * 2, d_stream, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_stream),
            nn.GELU(),
            nn.Conv2d(d_stream, d_emb, kernel_size=1, bias=True),
        )
        self.semantic_norm = nn.LayerNorm(d_emb)

        # Lightweight predictive decoder from D_emb=32 -> current (8ch) + future delta (8ch) = 16ch
        self.tactical_decoder = nn.Sequential(
            nn.Conv2d(d_emb, d_emb * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(d_emb * 2, in_channels * 2, kernel_size=1),
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        for p_q, p_k in zip(self.gnet.parameters(), self.gnet_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)
        for p_q, p_k in zip(self.proj_g.parameters(), self.proj_g_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)

    def _compute_semantic_map(self, feat_g: torch.Tensor, feat_t: torch.Tensor) -> torch.Tensor:
        raw_sem = self.semantic_neck(torch.cat([feat_g, feat_t], dim=1))  # (B, D_emb, T_s, V)
        # Apply LayerNorm over D_emb at every (b, t, v) so embeddings are well-conditioned for TULCA
        sem_btvd = self.semantic_norm(raw_sem.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        return sem_btvd

    def forward(
        self,
        x_v1: torch.Tensor,      # (B, 8, 64, 14)
        e_v1: torch.Tensor,      # (B, 4, 16, 14, 14)
        x_v2: torch.Tensor,      # (B, 8, 64, 14)
        e_v2: torch.Tensor,      # (B, 4, 16, 14, 14)
        mask_t16: torch.Tensor,  # (B, 1, 16, 14) 1=masked, 0=visible
        lambdas=(1.0, 0.5, 1.5),
    ):
        lam_con, lam_distill, lam_tac = lambdas

        # 1. Gnet Online & EMA Teacher on View 1
        feat_g = self.gnet(x_v1, e_v1)              # (B, 128, 16, 14)
        h_g = feat_g.mean(dim=(2, 3))
        z_g = F.normalize(self.proj_g(h_g), dim=-1)

        with torch.no_grad():
            feat_g_ema = self.gnet_ema(x_v1, e_v1)
            h_g_ema = feat_g_ema.mean(dim=(2, 3))
            z_g_ema = F.normalize(self.proj_g_ema(h_g_ema), dim=-1)

        # 2. Masked Tnet on View 2
        mask_t64 = mask_t16.repeat_interleave(x_v2.size(2) // mask_t16.size(2), dim=2)
        x_masked = x_v2 * (1.0 - mask_t64) + self.mask_token * mask_t64
        # Partially attenuate edges incident to masked nodes so Tnet infers relational context
        node_vis = 1.0 - 0.7 * mask_t16.unsqueeze(-1)  # (B, 1, 16, 14, 1)
        e_masked = e_v2 * node_vis
        feat_t = self.tnet(x_masked, e_masked)      # (B, 128, 16, 14)
        h_t = feat_t.mean(dim=(2, 3))
        z_t = F.normalize(self.proj_t(h_t), dim=-1)
        p_t = F.normalize(self.pred_t(z_t), dim=-1)

        # 3. Losses 1 & 2: Contrastive + Asymmetric EMA Distillation
        loss_con = symmetric_info_nce(z_g, z_t, tau=self.tau)
        loss_distill = (1.0 - (p_t * z_g_ema).sum(dim=-1)).mean()

        # 4. Loss 3: Masked Current + Future Tactical State Prediction via D_emb=32 bottleneck
        # Note: detach feat_g_ema during masked reconstruction so Tnet + semantic_neck carry full predictive load,
        # while also passing a second pass with online feat_g_masked to train Gnet+semantic_neck jointly!
        feat_g_masked = self.gnet(x_masked, e_masked)
        sem_masked = self._compute_semantic_map(feat_g_masked, feat_t)  # (B, 32, 16, 14)
        pred_tac = self.tactical_decoder(sem_masked)                    # (B, 16, 16, 14)

        # Ground-truth pooled tactical state at T=16 and 2-step (0.8s) future tactical evolution
        B, C, T, V = x_v2.shape
        x_t16 = x_v2.view(B, C, self.t_sem, T // self.t_sem, V).mean(dim=3)  # (B, 8, 16, 14)
        delta_future = torch.zeros_like(x_t16)
        delta_future[:, :, :-2, :] = x_t16[:, :, 2:, :] - x_t16[:, :, :-2, :]
        delta_future[:, :, -2:, :] = x_t16[:, :, -1:, :] - x_t16[:, :, -2:, :]
        target_tac = torch.cat([x_t16, delta_future], dim=1)  # (B, 16, 16, 14)

        sq_err = (pred_tac - target_tac).pow(2).mean(dim=1, keepdim=True)  # (B, 1, 16, 14)
        # Reconstruct primarily on masked tokens (plus 0.15 weight on visible tokens so unmasked inference is exact!)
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
        """
        Extract clean, unmasked 4th-order semantic tensor for TULCA:
          Input : x (B, 8, 64, 14), e (B, 4, 16, 14, 14)
          Output: (B, V=14, T_sem=16, D_emb=32)  [Play x Position x Time x SemanticFeature]
        """
        feat_g = self.gnet_ema(x, e)
        feat_t = self.tnet(x, e)
        sem = self._compute_semantic_map(feat_g, feat_t)  # (B, D_emb=32, T=16, V=14)
        return sem.permute(0, 3, 2, 1).contiguous()       # (B, V=14, T=16, D_emb=32)


def sample_t16_mask(B: int, T_s: int, V: int, ratio: float, device: torch.device) -> torch.Tensor:
    """Vectorized mixture of temporal tube mask and 2D block mask on (B, 1, T_s=16, V=14)."""
    # Tube mask (4-phase chunks along T_s=16 -> 4 chunks)
    n_c = 4
    sc_t = torch.rand(B, n_c * V, device=device)
    k_t = max(1, int(round(ratio * n_c * V)))
    th_t = torch.kthvalue(sc_t, n_c * V - k_t + 1, dim=1, keepdim=True).values
    m_tube = (sc_t >= th_t).float().view(B, 1, n_c, V).repeat_interleave(T_s // n_c, dim=2)

    # Smooth 2D block mask
    noise = torch.rand(B, 1, T_s, V, device=device)
    smooth = F.avg_pool2d(noise, kernel_size=(5, 3), stride=1, padding=(2, 1))
    flat = smooth.view(B, T_s * V)
    k_b = max(1, int(round(ratio * T_s * V)))
    th_b = torch.kthvalue(flat, T_s * V - k_b + 1, dim=1, keepdim=True).values
    m_block = (flat >= th_b).float().view(B, 1, T_s, V)

    choose = (torch.rand(B, 1, 1, 1, device=device) < 0.5).float()
    return choose * m_tube + (1.0 - choose) * m_block


def augment_tactical(
    x: torch.Tensor,
    e: torch.Tensor,
    noise_std: float,
    edge_drop: float,
    scale_jitter: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tactical relational augmentation: multiplicative scale jitter, sensor noise, random edge dropout."""
    B = x.size(0)
    scale = 1.0 + (torch.rand(B, x.size(1), 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * scale_jitter
    x_aug = x * scale + torch.randn_like(x) * noise_std
    if edge_drop > 0.0:
        keep = (torch.rand_like(e) >= edge_drop).to(e.dtype)
        e_aug = e * keep
    else:
        e_aug = e
    return x_aug, e_aug


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Distance-Edge Semantic SA-TDGFormer and export 4th-order tensor.")
    _pkg_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--graph-npz", type=Path, default=_pkg_root / "data/trips3x1_tactical_graph.npz")
    parser.add_argument("--out-npz", type=Path, default=_pkg_root / "results/semantic_4d_tensor.npz")
    parser.add_argument("--ckpt-path", type=Path, default=_pkg_root / "checkpoints/semantic_satdgformer.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-emb", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    d = np.load(args.graph_npz)
    x_rel = torch.from_numpy(d["x_rel"].astype(np.float32))    # (N, 8, 64, 14)
    e_sem = torch.from_numpy(d["e_sem"].astype(np.float32))    # (N, 4, 16, 14, 14)
    game_ids = d["game_ids"]
    play_ids = d["play_ids"]
    N, C_in, T, V = x_rel.shape
    T_s = e_sem.size(2)
    print(f"[semantic_ssl] Loaded tactical graph: x_rel={tuple(x_rel.shape)}, e_sem={tuple(e_sem.shape)} on {device}")

    loader = DataLoader(
        TensorDataset(x_rel, e_sem),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = SemanticSATDGFormerSSL(
        in_channels=C_in,
        d_stream=128,
        d_emb=args.d_emb,
        proj_dim=128,
        t_sem=T_s,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[semantic_ssl] Trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    warmup = 4
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / warmup
        if ep < warmup
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, args.epochs - warmup))),
    )

    t0 = time.time()
    history: List[Dict] = []
    best_loss = float("inf")
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        ep_t0 = time.time()
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / 15.0)
        tot_s, con_s, dis_s, tac_s, steps = 0.0, 0.0, 0.0, 0.0, 0

        for xb, eb in loader:
            xb = xb.to(device, non_blocking=True)
            eb = eb.to(device, non_blocking=True)

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
            mask_t16 = sample_t16_mask(xb.size(0), T_s, V, ratio=args.mask_ratio, device=device)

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

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            print(
                f"  Epoch {epoch+1:2d}/{args.epochs} | total={row['loss_total']:.4f} "
                f"(con={row['loss_con']:.4f}, distill={row['loss_distill']:.4f}, tac={row['loss_tac']:.4f}) | {row['sec']:.2f}s"
            )

        if epoch >= 15 and avg_tot < best_loss:
            best_loss = avg_tot
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "metrics": row}, args.ckpt_path)

    if args.epochs > 0:
        print(f"[semantic_ssl] Training complete in {time.time() - t0:.1f}s! Best post-warmup loss={best_loss:.4f}")
    else:
        print(f"[semantic_ssl] Eval-only mode: loading checkpoint {args.ckpt_path}")

    if args.ckpt_path.exists():
        ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    # Export 4th-order semantic tensor: (N=9985, V=14, T=16, D_emb=32)
    model.eval()
    eval_loader = DataLoader(TensorDataset(x_rel, e_sem), batch_size=256, shuffle=False)
    chunks = []
    with torch.no_grad():
        for xb, eb in eval_loader:
            xb = xb.to(device)
            eb = eb.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                sem_4d = model.extract_4d_tensor(xb, eb)
            chunks.append(sem_4d.float().cpu().numpy())

    X_semantic = np.concatenate(chunks, axis=0)  # (9985, 14, 16, 32)
    np.savez_compressed(
        args.out_npz,
        X_semantic=X_semantic,
        game_ids=game_ids,
        play_ids=play_ids,
        node_names=d["node_names"],
        train_history_json=json.dumps(history),
    )
    print(f"[semantic_ssl] Exported 4th-order tensor {X_semantic.shape} to {args.out_npz} ({args.out_npz.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
