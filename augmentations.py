"""
Vectorized GPU data augmentations and spatio-temporal masking for NFL tracking tensors (B, 3, T, V),
following loop.py (`augment_skeleton_weak`, `augment_skeleton_strong`, `sample_tube_or_block_mask`).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def _apply_2d_affine_xy(
    x: torch.Tensor,
    max_angle_deg: float,
    scale_range: Tuple[float, float],
    max_shear: float = 0.0,
    max_shift: float = 0.0,
) -> torch.Tensor:
    """
    Apply per-sample 2D rotation, isotropic scaling, optional shear, and optional shift
    to channels 0 (x) and 1 (y) of tensor (B, C, T, V). Channel 2 (speed s) receives mild
    consistent multiplicative jitter only if needed; here we keep speed consistent with scale
    via mild noise/jitter handled separately.
    """
    B, C, T, V = x.shape
    device = x.device
    dtype = x.dtype

    angles = (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * (max_angle_deg * math.pi / 180.0)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    s_min, s_max = scale_range
    scale = torch.empty(B, device=device, dtype=dtype).uniform_(s_min, s_max)

    # Rotation + isotropic scale matrix entries
    a11 = scale * cos_a
    a12 = -scale * sin_a
    a21 = scale * sin_a
    a22 = scale * cos_a

    if max_shear > 0.0:
        sh_x = torch.empty(B, device=device, dtype=dtype).uniform_(-max_shear, max_shear)
        sh_y = torch.empty(B, device=device, dtype=dtype).uniform_(-max_shear, max_shear)
        # Compose shear after rotation/scale: [[1, sh_x], [sh_y, 1]] @ A
        b11 = a11 + sh_x * a21
        b12 = a12 + sh_x * a22
        b21 = sh_y * a11 + a21
        b22 = sh_y * a12 + a22
        a11, a12, a21, a22 = b11, b12, b21, b22

    out = x.clone()
    px = x[:, 0]  # (B, T, V)
    py = x[:, 1]  # (B, T, V)

    new_x = a11.view(B, 1, 1) * px + a12.view(B, 1, 1) * py
    new_y = a21.view(B, 1, 1) * px + a22.view(B, 1, 1) * py

    if max_shift > 0.0:
        dx = torch.empty(B, 1, 1, device=device, dtype=dtype).uniform_(-max_shift, max_shift)
        dy = torch.empty(B, 1, 1, device=device, dtype=dtype).uniform_(-max_shift, max_shift)
        new_x = new_x + dx
        new_y = new_y + dy

    out[:, 0] = new_x
    out[:, 1] = new_y
    return out


def _temporal_crop_and_resample(
    x: torch.Tensor,
    min_crop_ratio: float = 0.80,
) -> torch.Tensor:
    """
    Per-sample random temporal crop (preserving temporal order) linearly resampled back to T
    using F.grid_sample (fully vectorized on GPU).
    x: (B, C, T, V)
    """
    B, C, T, V = x.shape
    device = x.device
    dtype = x.dtype

    crop_ratio = torch.empty(B, device=device, dtype=dtype).uniform_(min_crop_ratio, 1.0)
    max_start = 1.0 - crop_ratio
    start = torch.rand(B, device=device, dtype=dtype) * max_start  # in [0, 1 - crop_ratio]

    # Map normalized time u in [0, 1] -> t_norm in [-1, 1]
    u = torch.linspace(0.0, 1.0, T, device=device, dtype=dtype).view(1, T)  # (1, T)
    t_01 = start.view(B, 1) + u * crop_ratio.view(B, 1)                    # (B, T)
    t_grid = t_01 * 2.0 - 1.0                                              # (B, T) in [-1, 1]

    v_grid = torch.linspace(-1.0, 1.0, V, device=device, dtype=dtype).view(1, 1, V).expand(B, T, V)
    t_grid = t_grid.view(B, T, 1).expand(B, T, V)

    # grid_sample expects grid[..., 0] = W (V), grid[..., 1] = H (T)
    grid = torch.stack([v_grid, t_grid], dim=-1)  # (B, T, V, 2)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def augment_skeleton_weak(x: torch.Tensor) -> torch.Tensor:
    """
    Weak augmentation for Gnet view (loop.py):
    Small rotation (±5 deg), small isotropic scale (0.95-1.05), mild sensor noise.
    """
    out = _apply_2d_affine_xy(x, max_angle_deg=5.0, scale_range=(0.95, 1.05), max_shear=0.0, max_shift=0.02)
    out = out + torch.randn_like(out) * 0.015
    return out


def augment_skeleton_strong(x: torch.Tensor) -> torch.Tensor:
    """
    Strong augmentation for Tnet view (loop.py):
    Rotation (±10 deg), scale (0.90-1.10), shear (±0.08), temporal crop & resample (80%-100%), noise.
    """
    out = _temporal_crop_and_resample(x, min_crop_ratio=0.80)
    out = _apply_2d_affine_xy(out, max_angle_deg=10.0, scale_range=(0.90, 1.10), max_shear=0.08, max_shift=0.04)
    out = out + torch.randn_like(out) * 0.025
    return out


def sample_tube_or_block_mask(
    shape: Tuple[int, int, int, int],
    ratio: float = 0.80,
    device: torch.device | None = None,
    tube_chunk: int = 4,
) -> torch.Tensor:
    """
    Generate spatio-temporal mask (B, 1, T, V) with 1.0=masked, 0.0=visible.
    Vectorized mixture of:
      - Tube masking: masks contiguous temporal chunks per node (T // tube_chunk x V)
      - Block masking: smooth 2D spatio-temporal blocks via avg-pooled random fields thresholded
        to exact per-sample mask ratio.
    """
    B, _, T, V = shape
    if device is None:
        device = torch.device("cpu")

    # 1) Tubelet mask: chunk time into segments of `tube_chunk`
    n_chunks = max(1, T // tube_chunk)
    tube_scores = torch.rand(B, n_chunks * V, device=device)
    k_tube = max(1, min(n_chunks * V - 1, int(round(ratio * n_chunks * V))))
    tube_thresh = torch.kthvalue(tube_scores, n_chunks * V - k_tube + 1, dim=1, keepdim=True).values
    tube_mask = (tube_scores >= tube_thresh).float().view(B, 1, n_chunks, V)
    tube_mask = tube_mask.repeat_interleave(tube_chunk, dim=2)
    if tube_mask.size(2) < T:
        pad = T - tube_mask.size(2)
        tube_mask = F.pad(tube_mask, (0, 0, 0, pad), mode="replicate")
    else:
        tube_mask = tube_mask[:, :, :T, :]

    # 2) Contiguous spatio-temporal block mask: spatially & temporally smoothed noise field
    raw_noise = torch.rand(B, 1, T, V, device=device)
    # Apply 2D average pooling twice with padding to create smooth contiguous blocks
    smooth = F.avg_pool2d(raw_noise, kernel_size=(9, 3), stride=1, padding=(4, 1))
    smooth = F.avg_pool2d(smooth, kernel_size=(7, 3), stride=1, padding=(3, 1))
    flat_smooth = smooth.view(B, T * V)
    k_block = max(1, min(T * V - 1, int(round(ratio * T * V))))
    block_thresh = torch.kthvalue(flat_smooth, T * V - k_block + 1, dim=1, keepdim=True).values
    block_mask = (flat_smooth >= block_thresh).float().view(B, 1, T, V)

    # Mix 50/50 per sample in the batch
    use_tube = (torch.rand(B, 1, 1, 1, device=device) < 0.5).float()
    return use_tube * tube_mask + (1.0 - use_tube) * block_mask
