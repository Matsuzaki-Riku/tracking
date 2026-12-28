"""
Self-contained TULCA preprocessing, weighted fitting, and 2D orientation helpers
for the standalone `3by1/` package.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def standardize_mode0_stats(
    X_tr: np.ndarray, X_te: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_tr_s = (X_tr - mu) / sd
    X_te_s = None if X_te is None else (X_te - mu) / sd
    return X_tr_s, X_te_s, mu, sd


def fit_tulca_weighted(
    X_std: np.ndarray,
    y: np.ndarray,
    w_tg: Tuple[float, float],
    w_bg: Tuple[float, float],
    w_bw: Tuple[float, float] = (1.0, 1.0),
    core_max: int = 4,
):
    from tulca import TULCA

    X_use = np.asarray(X_std, dtype=np.float64)
    eff_cs = np.array([min(core_max, s) for s in X_use.shape[1:]], dtype=int)
    gb = 0.30 * (X_use.size / max(X_use.shape[1:]))
    ga = 1e-3 * gb
    tm = TULCA(
        n_components=eff_cs,
        w_tg=np.array(w_tg, dtype=np.float64),
        w_bg=np.array(w_bg, dtype=np.float64),
        w_bw=np.array(w_bw, dtype=np.float64),
        gamma_a=float(ga),
        gamma_b=float(gb),
    )
    try:
        tm.fit(X_use, y)
    except np.linalg.LinAlgError:
        rng = np.random.default_rng(0)
        tm.fit(X_use + rng.normal(0.0, 1e-5, size=X_use.shape), y)
    return tm


def orient_and_norm_2d(pts: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).copy()
    if p.shape[1] < 2:
        p = np.column_stack([p[:, 0], np.zeros(len(p))])
    p = (p - p.mean(axis=0)) / (p.std(axis=0) + 1e-8)
    if (y == 1).any() and (y == 0).any():
        if p[y == 1, 0].mean() < p[y == 0, 0].mean():
            p[:, 0] *= -1.0
        if p[y == 1, 1].mean() < p[y == 0, 1].mean():
            p[:, 1] *= -1.0
    return p.astype(np.float32)
