"""
SA-TDGFormer Dual-Stream Backbones (Gnet: AGCN + TDCN, Tnet: Spatio-Temporal Transformer)
and FootballSATDGFormerSSL extending `SATDGFormerSSL` from sample.py.

Reference architecture:
  "Two-stream spatio-temporal GCN-transformer networks for skeleton-based action recognition"
  (SA-TDGFormer, Scientific Reports 2025) adapted for 14-node NFL player/ball tracking graphs.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from sample import SATDGFormerSSL


def build_football_adjacency(num_nodes: int = 14) -> torch.Tensor:
    """
    Build a 3-partition physical adjacency matrix A of shape (3, V, V) for the canonical 14-node
    NFL graph:
      Node 0     : Football
      Nodes 1..6 : Offense (1=QB, 2..6=skill players sorted by y)
      Nodes 7..13: Defense (7 defenders sorted by y)

    Partitions:
      A[0]: Self-connections (Identity)
      A[1]: Intra-team + Ball<->Offense topology (row-normalized)
      A[2]: Cross-team (Offense<->Defense) + Ball<->Defense topology (row-normalized)
    """
    if num_nodes != 14:
        eye = torch.eye(num_nodes, dtype=torch.float32)
        dense = (torch.ones(num_nodes, num_nodes) - eye) / max(1, num_nodes - 1)
        return torch.stack([eye, dense, dense], dim=0)

    A = torch.zeros(3, num_nodes, num_nodes, dtype=torch.float32)
    off_idx = list(range(1, 7))
    def_idx = list(range(7, 14))

    # Partition 0: Identity
    A[0] = torch.eye(num_nodes, dtype=torch.float32)

    # Partition 1: Intra-team + Ball <-> Offense
    for i in off_idx:
        A[1, 0, i] = 1.0
        A[1, i, 0] = 1.0
        for j in off_idx:
            if i != j:
                A[1, i, j] = 1.0
    for i in def_idx:
        for j in def_idx:
            if i != j:
                A[1, i, j] = 1.0

    # Partition 2: Cross-team + Ball <-> Defense
    for i in def_idx:
        A[2, 0, i] = 1.0
        A[2, i, 0] = 1.0
    for i in off_idx:
        for j in def_idx:
            A[2, i, j] = 1.0
            A[2, j, i] = 1.0

    # Row-normalize partitions 1 and 2
    for k in (1, 2):
        row_sum = A[k].sum(dim=-1, keepdim=True).clamp(min=1.0)
        A[k] = A[k] / row_sum

    return A


class AGCNLayer(nn.Module):
    """
    Adaptive Graph Convolutional Layer (AGCN):
      A_k = A_phys[k] + B_k (learnable global) + alpha_k * C_k(x) (data-dependent attention)
    Input/Output: (B, C, T, V) -> (B, C_out, T, V)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A_init: torch.Tensor,
        inter_channels: int | None = None,
    ):
        super().__init__()
        self.num_subsets = A_init.size(0)
        self.num_nodes = A_init.size(1)
        if inter_channels is None:
            inter_channels = max(16, out_channels // 4)
        self.inter_channels = inter_channels

        self.register_buffer("A_phys", A_init.clone())  # (K, V, V)
        self.A_learn = nn.Parameter(torch.zeros_like(A_init))
        self.alpha = nn.Parameter(torch.full((self.num_subsets,), 0.1))

        self.convs = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channels, kernel_size=1) for _ in range(self.num_subsets)]
        )
        self.theta = nn.ModuleList(
            [nn.Conv2d(in_channels, inter_channels, kernel_size=1) for _ in range(self.num_subsets)]
        )
        self.phi = nn.ModuleList(
            [nn.Conv2d(in_channels, inter_channels, kernel_size=1) for _ in range(self.num_subsets)]
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V)
        B, _, T, V = x.shape
        out = None
        scale = 1.0 / math.sqrt(self.inter_channels)

        for k in range(self.num_subsets):
            # Data-dependent graph C_k: (B, V, V)
            q = self.theta[k](x).mean(dim=2)  # (B, C_inter, V)
            key = self.phi[k](x).mean(dim=2)  # (B, C_inter, V)
            attn_graph = torch.softmax(torch.bmm(q.transpose(1, 2), key) * scale, dim=-1)  # (B, V, V)

            A_k = self.A_phys[k].unsqueeze(0) + self.A_learn[k].unsqueeze(0) + self.alpha[k] * attn_graph
            # Graph propagation: (B, C_out, T, V) x (B, V, V) -> (B, C_out, T, V)
            z = self.convs[k](x)
            z = torch.einsum("bctu,buv->bctv", z, A_k)
            out = z if out is None else out + z

        out = self.bn(out) + self.down(x)
        return self.act(out)


class TDCNLayer(nn.Module):
    """
    Multi-Scale Temporal Dilated Convolutional Network Layer (TDCN):
    Parallel temporal dilated convolutions (d=1, 2, 3) + temporal max-pool branch.
    Input: (B, C, T, V) -> Output: (B, C, T // stride, V)
    """

    def __init__(self, channels: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        assert channels % 4 == 0, "channels must be divisible by 4 for 4-branch TDCN"
        branch_c = channels // 4

        self.branches = nn.ModuleList()
        # 3 dilated temporal conv branches with kernel_size=5 along T
        for dilation in (1, 2, 3):
            pad_t = 2 * dilation
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_c),
                    nn.GELU(),
                    nn.Conv2d(
                        branch_c,
                        branch_c,
                        kernel_size=(5, 1),
                        stride=(stride, 1),
                        padding=(pad_t, 0),
                        dilation=(dilation, 1),
                        bias=False,
                    ),
                    nn.BatchNorm2d(branch_c),
                )
            )

        # Branch 4: Temporal max-pool + 1x1 conv
        self.branches.append(
            nn.Sequential(
                nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_c),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
                nn.BatchNorm2d(branch_c),
            )
        )

        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(channels),
            )
            if stride != 1
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([b(x) for b in self.branches], dim=1)
        out = self.proj(out) + self.residual(x)
        return self.act(out)


class AGCNTDCNBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A_init: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.agcn = AGCNLayer(in_channels, out_channels, A_init)
        self.tdcn = TDCNLayer(out_channels, stride=stride, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tdcn(self.agcn(x))


class GnetBackbone(nn.Module):
    """
    SA-TDGFormer Gnet stream: stacked AGCN + TDCN blocks.
    Input : (B, C, T, V)   e.g. (B, 3, 64, 14)
    Output: (B, D_g, T', V) e.g. (B, 256, 16, 14)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_dim: int = 256,
        num_nodes: int = 14,
        dropout: float = 0.1,
    ):
        super().__init__()
        A_init = build_football_adjacency(num_nodes)
        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)

        c1 = out_dim // 4   # 64
        c2 = out_dim // 2   # 128
        c3 = out_dim        # 256

        self.blocks = nn.Sequential(
            AGCNTDCNBlock(in_channels, c1, A_init, stride=1, dropout=dropout),
            AGCNTDCNBlock(c1, c1, A_init, stride=1, dropout=dropout),
            AGCNTDCNBlock(c1, c2, A_init, stride=2, dropout=dropout),
            AGCNTDCNBlock(c2, c2, A_init, stride=1, dropout=dropout),
            AGCNTDCNBlock(c2, c3, A_init, stride=2, dropout=dropout),
            AGCNTDCNBlock(c3, c3, A_init, stride=1, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V)
        B, C, T, V = x.shape
        x_bn = x.permute(0, 3, 1, 2).contiguous().view(B, V * C, T)
        x_bn = self.data_bn(x_bn)
        x = x_bn.view(B, V, C, T).permute(0, 2, 3, 1).contiguous()  # (B, C, T, V)
        return self.blocks(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, L, D)
        N, L, D = x.shape
        qkv = self.qkv(x).reshape(N, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (N, H, L, head_dim)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(N, L, D)
        return self.proj_drop(self.proj(out))


class SpatioTemporalTransformerBlock(nn.Module):
    """
    Factorized Spatial + Temporal Transformer Block preserving (B, T, V, D):
      1. Spatial Self-Attention across V nodes at each timestep t
      2. Spatial FFN
      3. Temporal Self-Attention across T timesteps for each node v
      4. Temporal FFN
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(dim * mlp_ratio)

        # Spatial sub-block
        self.norm_s1 = nn.LayerNorm(dim)
        self.attn_s = MultiHeadSelfAttention(dim, num_heads=num_heads, dropout=dropout)
        self.norm_s2 = nn.LayerNorm(dim)
        self.ffn_s = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        # Temporal sub-block
        self.norm_t1 = nn.LayerNorm(dim)
        self.attn_t = MultiHeadSelfAttention(dim, num_heads=num_heads, dropout=dropout)
        self.norm_t2 = nn.LayerNorm(dim)
        self.ffn_t = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, D)
        B, T, V, D = x.shape

        # Spatial attention: (B*T, V, D)
        xs = x.reshape(B * T, V, D)
        xs = xs + self.attn_s(self.norm_s1(xs))
        xs = xs + self.ffn_s(self.norm_s2(xs))
        x = xs.reshape(B, T, V, D)

        # Temporal attention: (B*V, T, D)
        xt = x.permute(0, 2, 1, 3).contiguous().reshape(B * V, T, D)
        xt = xt + self.attn_t(self.norm_t1(xt))
        xt = xt + self.ffn_t(self.norm_t2(xt))
        x = xt.reshape(B, V, T, D).permute(0, 2, 1, 3).contiguous()
        return x


class TnetBackbone(nn.Module):
    """
    SA-TDGFormer Tnet stream: Factorized Spatio-Temporal Transformer with temporal tubelet
    patching (patch_t=4 -> T_p=16, matching Gnet's T'=16 and tube_chunk=4) and learned
    temporal upsampling back to full resolution (B, D_t, T, V) for Masked Motion Prediction.

    Input : (B, C, T, V)   e.g. (B, 3, 64, 14)
    Output: (B, D_t, T, V) e.g. (B, 256, 64, 14)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_dim: int = 256,
        num_nodes: int = 14,
        num_frames: int = 64,
        patch_t: int = 4,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert num_frames % patch_t == 0, "num_frames must be divisible by patch_t"
        self.num_frames = num_frames
        self.patch_t = patch_t
        self.num_t_tokens = num_frames // patch_t

        # Temporal patch embedding: (B, C, T, V) -> (B, D, T // patch_t, V)
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_dim,
                kernel_size=(patch_t, 1),
                stride=(patch_t, 1),
                bias=False,
            ),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.pos_v = nn.Parameter(torch.zeros(1, 1, num_nodes, out_dim))
        self.pos_t = nn.Parameter(torch.zeros(1, self.num_t_tokens, 1, out_dim))
        nn.init.trunc_normal_(self.pos_v, std=0.02)
        nn.init.trunc_normal_(self.pos_t, std=0.02)

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalTransformerBlock(
                    dim=out_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout
                )
                for _ in range(depth)
            ]
        )
        self.norm_out = nn.LayerNorm(out_dim)

        # Temporal upsampling back to (B, D, T, V) for per-frame motion decoding
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                out_dim,
                out_dim,
                kernel_size=(patch_t, 1),
                stride=(patch_t, 1),
                bias=False,
            ),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(
                out_dim,
                out_dim,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=out_dim,
                bias=False,
            ),
            nn.Conv2d(out_dim, out_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V)
        B, _, T, V = x.shape
        h = self.stem(x).permute(0, 2, 3, 1).contiguous()  # (B, T_p, V, D)
        T_p = h.size(1)

        if T_p == self.num_t_tokens:
            pos_t = self.pos_t
        else:
            pos_t = F.interpolate(
                self.pos_t.squeeze(2).permute(0, 2, 1), size=T_p, mode="linear", align_corners=True
            ).permute(0, 2, 1).unsqueeze(2)

        h = h + self.pos_v + pos_t
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        h = h.permute(0, 3, 1, 2).contiguous()  # (B, D, T_p, V)
        out = self.upsample(h)                  # (B, D, T, V)
        if out.size(2) != T:
            out = F.interpolate(out, size=(T, V), mode="bilinear", align_corners=False)
        return out


class FootballSATDGFormerSSL(SATDGFormerSSL):
    """
    Directly inherits `SATDGFormerSSL` from sample.py and adds clean inference-time
    play feature extraction (Gnet EMA 256-dim + Tnet 256-dim -> 512-dim fused vector).
    """

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract per-play embeddings for clean (unmasked) input x: (B, C, T, V).
        Returns dict with:
          - h_g     : (B, D_g)   Gnet EMA global-averaged backbone features
          - h_t     : (B, D_t)   Tnet global-averaged backbone features
          - h_fused : (B, D_g + D_t) concatenated 512-dim play representation
          - z_g     : (B, proj_dim) L2-normalized Gnet EMA projection
          - z_t     : (B, proj_dim) L2-normalized Tnet projection
        """
        feat_g = self.gnet_ema(x)                # (B, D_g, T', V)
        h_g = feat_g.mean(dim=(2, 3))            # (B, D_g)
        z_g = F.normalize(self.proj_g_ema(h_g), dim=-1)

        feat_t = self.tnet(x)                    # (B, D_t, T, V)
        h_t = feat_t.mean(dim=(2, 3))            # (B, D_t)
        z_t = F.normalize(self.proj_t(h_t), dim=-1)

        h_fused = torch.cat([h_g, h_t], dim=-1)  # (B, D_g + D_t)
        return {
            "h_g": h_g,
            "h_t": h_t,
            "h_fused": h_fused,
            "z_g": z_g,
            "z_t": z_t,
        }


def build_football_satdgformer(
    in_channels: int = 3,
    num_nodes: int = 14,
    num_frames: int = 64,
    d_g: int = 256,
    d_t: int = 256,
    proj_dim: int = 128,
    tau: float = 0.1,
    tnet_depth: int = 4,
    tnet_heads: int = 8,
    dropout: float = 0.1,
) -> FootballSATDGFormerSSL:
    gnet = GnetBackbone(
        in_channels=in_channels,
        out_dim=d_g,
        num_nodes=num_nodes,
        dropout=dropout,
    )
    tnet = TnetBackbone(
        in_channels=in_channels,
        out_dim=d_t,
        num_nodes=num_nodes,
        num_frames=num_frames,
        depth=tnet_depth,
        num_heads=tnet_heads,
        dropout=dropout,
    )
    return FootballSATDGFormerSSL(
        gnet_backbone=gnet,
        tnet_backbone=tnet,
        d_g=d_g,
        d_t=d_t,
        proj_dim=proj_dim,
        in_channels=in_channels,
        tau=tau,
    )
