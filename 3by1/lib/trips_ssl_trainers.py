"""
Self-contained SA-TDGFormer SSL trainers, extractors, and `full_14` tactical
graph builder for the standalone `3by1/` package.

Exact state_dict and hyperparameter compatibility with all checkpoints in
`3by1/checkpoints/`:
  - `sem_satdgformer_3x1_orig_orient.pt`
  - `sem_satdgformer_3x1_trips_left.pt`
  - `orig_satdgformer_3x1_orig_orient.pt`
  - `orig_satdgformer_3x1_trips_left.pt`
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from augmentations import (
    augment_skeleton_strong,
    augment_skeleton_weak,
    sample_tube_or_block_mask,
)
from models import (
    FootballSATDGFormerSSL,
    build_football_adjacency,
    build_football_satdgformer,
)
from sample import MLPHead, symmetric_info_nce
from semantic_satdgformer import (
    DynamicDistanceGCNLayer,
    EdgeBiasedTnet,
    augment_tactical,
    sample_t16_mask,
)
from tactical_graph import FEATURE_NAMES_REL, NODE_ROLE_NAMES, compute_tactical_batch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return dev


# =============================================================================
# 1. Semantic SA-TDGFormer (32d) Architecture & Trainer
# =============================================================================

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
    def __init__(self, in_channels: int, num_nodes: int, num_edge_ch: int = 4, out_dim: int = 128, t_sem: int = 16):
        super().__init__(in_channels=in_channels, out_dim=out_dim, num_nodes=num_nodes, t_sem=t_sem)
        if num_edge_ch != 4:
            for blk in self.blocks:
                blk.attn_s.edge_proj = nn.Linear(num_edge_ch, blk.attn_s.num_heads)


class ConfigurableSemanticSSL(nn.Module):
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
        self.tnet = FlexibleEdgeBiasedTnet(
            in_channels=in_channels, num_nodes=num_nodes, num_edge_ch=num_edge_ch, out_dim=d_stream, t_sem=t_sem
        )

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


def prepare_graph_tensors_full14(plays_npz_path: Path, t_sem: int = 16) -> Dict:
    """Build 8ch relational node features + 4ch dynamic distance edges for 14-node plays."""
    d = np.load(plays_npz_path)
    raw = d["data"].astype(np.float32)
    gids = d["game_ids"]
    pids = d["play_ids"]
    xy_rms = float(d["xy_rms"])
    s_mean = float(d["s_mean"])
    s_std = float(d["s_std"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    A_init = build_football_adjacency(14)
    N, _, T, V = raw.shape
    assert V == 14, f"Expected 14 nodes, got {V}"

    x_rel_all = np.empty((N, 8, T, V), dtype=np.float32)
    e_sem_all = np.empty((N, 4, t_sem, V, V), dtype=np.float16)

    for start in range(0, N, 512):
        end = min(N, start + 512)
        b = torch.from_numpy(raw[start:end]).to(device)
        pos_xy = b[:, 0:2] * xy_rms
        speed = b[:, 2] * s_std + s_mean
        xr, es = compute_tactical_batch(pos_xy, speed, t_sem=t_sem)
        x_rel_all[start:end] = xr.cpu().numpy()
        e_sem_all[start:end] = es.half().cpu().numpy()

    chunk = T // t_sem
    x_rel_phys_t16 = x_rel_all.reshape(N, 8, t_sem, chunk, V).mean(axis=3).astype(np.float32)
    x_geom_t16 = raw.reshape(N, 3, t_sem, chunk, V).mean(axis=3).astype(np.float32)

    rel_mean = x_rel_all.mean(axis=(0, 2, 3), keepdims=True)
    rel_std = x_rel_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_rel_norm = ((x_rel_all - rel_mean) / rel_std).astype(np.float32)

    return {
        "x_rel": x_rel_norm,
        "x_rel_phys_t16": x_rel_phys_t16,
        "x_geom_t16": x_geom_t16,
        "e_sem": e_sem_all,
        "A_init": A_init,
        "game_ids": gids,
        "play_ids": pids,
        "node_names": list(NODE_ROLE_NAMES),
        "feature_names": list(FEATURE_NAMES_REL),
        "has_ball_node0": True,
    }


def make_sem_model(bundle: Dict, device: torch.device) -> ConfigurableSemanticSSL:
    _, C_in, _, V = bundle["x_rel"].shape
    C_edge = bundle["e_sem"].shape[1]
    T_s = bundle["e_sem"].shape[2]
    return ConfigurableSemanticSSL(
        A_init=bundle["A_init"],
        num_nodes=V,
        in_channels=C_in,
        num_edge_ch=C_edge,
        d_stream=128,
        d_emb=32,
        proj_dim=128,
        t_sem=T_s,
        stream_mode="dual",
        predict_future=True,
    ).to(device)


@torch.no_grad()
def extract_sem_4d(
    model: ConfigurableSemanticSSL,
    x_rel_np: np.ndarray,
    e_sem_np: np.ndarray,
    device: torch.device,
    use_online_gnet: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    use_bf16 = device.type == "cuda"
    N = x_rel_np.shape[0]
    chunks = []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(x_rel_np[s:e]).to(device)
        eb = torch.from_numpy(e_sem_np[s:e].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if use_online_gnet:
                fg = model.gnet(xb, eb)
                ft = model.tnet(xb, eb)
                sem = model._neck(fg, ft).permute(0, 3, 2, 1).contiguous()
            else:
                sem = model.extract_4d_tensor(xb, eb)
        chunks.append(sem.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def train_sem_ssl(
    tag: str,
    bundle: Dict,
    idxs: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    ema_momentum: float = 0.995,
    min_best_epoch: int = 10,
    seed: int = 42,
    warmup_epochs: int = 4,
    weight_decay: float = 1e-4,
) -> Tuple[ConfigurableSemanticSSL, float, float]:
    t0 = time.time()
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    x_gpu = torch.from_numpy(bundle["x_rel"][idxs]).to(device)
    e_gpu = torch.from_numpy(bundle["e_sem"][idxs].astype(np.float32)).to(device)
    N, _, _, V = x_gpu.shape
    T_s = e_gpu.size(2)

    model = make_sem_model(bundle, device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / max(1, warmup_epochs)
        if ep < warmup_epochs
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup_epochs) / max(1, epochs - warmup_epochs))),
    )

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / max(1.0, 15.0 if init_state is None else 8.0))
        tot_gpu = torch.zeros((), device=device)
        steps = 0
        perm = torch.randperm(N, device=device)

        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            xb = x_gpu[idx]
            eb = e_gpu[idx]
            bs = idx.numel()

            x_v1, e_v1 = augment_tactical(xb, eb, noise_std=0.03, edge_drop=0.05, scale_jitter=0.04)
            x_v2, e_v2 = augment_tactical(xb, eb, noise_std=0.06, edge_drop=0.12, scale_jitter=0.08)
            mask_t16 = sample_t16_mask(bs, T_s, V, ratio=0.75, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _, _, _ = model(x_v1, e_v1, x_v2, e_v2, mask_t16, lambdas=(1.0, lam_distill, 1.5))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            model.update_ema(momentum=ema_momentum)

            tot_gpu += loss.detach()
            steps += 1

        scheduler.step()
        avg_loss = float((tot_gpu / max(1, steps)).item())
        if epoch >= min_best_epoch and avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) in (1, max(1, epochs // 2), epochs):
            print(f"    [{tag}] ep {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} | best={best_loss:.4f} | {time.time()-t0:.1f}s")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_loss, time.time() - t0


# =============================================================================
# 2. Original SA-TDGFormer (Direct D=512) Architecture & Trainer
# =============================================================================

def make_orig_model(device: torch.device, num_nodes: int = 14, num_frames: int = 64) -> FootballSATDGFormerSSL:
    return build_football_satdgformer(
        in_channels=3,
        num_nodes=num_nodes,
        num_frames=num_frames,
        d_g=256,
        d_t=256,
        proj_dim=128,
        tau=0.1,
        tnet_depth=4,
        tnet_heads=8,
        dropout=0.1,
    ).to(device)


@torch.no_grad()
def extract_orig_4d_and_flat(
    model: FootballSATDGFormerSSL,
    x_np: np.ndarray,
    device: torch.device,
    use_online_gnet: bool = False,
    batch_size: int = 256,
    as_fp16: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    use_bf16 = device.type == "cuda"
    N = x_np.shape[0]
    chunks_4d = []
    chunks_flat = []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(x_np[s:e].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feat_g = model.gnet(xb) if use_online_gnet else model.gnet_ema(xb)
            feat_t = model.tnet(xb)
            B, Dt, T, V = feat_t.shape
            feat_t_p = feat_t.view(B, Dt, 16, T // 16, V).mean(dim=3)
            f4d = torch.cat([feat_g, feat_t_p], dim=1).permute(0, 3, 2, 1).contiguous()
            h_fused = torch.cat([feat_g.mean(dim=(2, 3)), feat_t.mean(dim=(2, 3))], dim=-1)
        chunks_4d.append(f4d.to(torch.float16 if as_fp16 else torch.float32).cpu().numpy())
        chunks_flat.append(h_fused.float().cpu().numpy())
    return np.concatenate(chunks_4d, axis=0), np.concatenate(chunks_flat, axis=0).astype(np.float32)


def train_orig_ssl(
    tag: str,
    x_all: np.ndarray,
    idxs: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    mask_ratio: float = 0.80,
    ema_momentum: float = 0.996,
    warmup_epochs: int = 5,
    warmup_distill: float = 20.0,
    min_best_epoch: int = 15,
    seed: int = 42,
    weight_decay: float = 1e-4,
) -> Tuple[FootballSATDGFormerSSL, float, float]:
    t0 = time.time()
    set_seed(seed)
    device = get_device()
    use_bf16 = device.type == "cuda"

    x_gpu = torch.from_numpy(x_all[idxs].astype(np.float32)).to(device)
    N = x_gpu.size(0)

    model = make_orig_model(device)
    if init_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in init_state.items()})

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / max(1, warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        lam_distill = 0.5 * min(1.0, epoch / max(1.0, warmup_distill))
        tot_sum = 0.0
        con_sum = 0.0
        dis_sum = 0.0
        mmp_sum = 0.0
        steps = 0
        perm = torch.randperm(N, device=device)

        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            x = x_gpu[idx]
            x_v1 = augment_skeleton_weak(x)
            x_v2 = augment_skeleton_strong(x)
            mask = sample_tube_or_block_mask(x_v2.shape, ratio=mask_ratio, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = model(x_v1, x_v2, mask, lambdas=(1.0, lam_distill, 1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            model.update_ema(momentum=ema_momentum)

            tot_sum += float(loss.item())
            con_sum += float(logs["con"])
            dis_sum += float(logs["distill"])
            mmp_sum += float(logs["mmp"])
            steps += 1

        scheduler.step()
        avg_loss = tot_sum / max(1, steps)
        if epoch >= min_best_epoch and avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) in (1, max(1, epochs // 2), epochs):
            print(
                f"    [{tag}] ep {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} "
                f"(c={con_sum/max(1,steps):.3f}, d={dis_sum/max(1,steps):.3f}, m={mmp_sum/max(1,steps):.3f}) | "
                f"best={best_loss:.4f} | {time.time()-t0:.1f}s"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_loss, time.time() - t0
