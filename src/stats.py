"""Inference helpers for origin-level metric series, which are serially dependent."""
from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(n, mean_block, rng, draws):
    """Politis-Romano stationary bootstrap: wrap-around blocks with geometric lengths."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    restart = rng.random((draws, n)) < p
    fresh = rng.integers(n, size=(draws, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def default_block_length(n):
    """Rule-of-thumb mean block length, n^(1/3); reported alongside shorter/longer values."""
    return max(2.0, round(n ** (1 / 3)))


def block_bootstrap_ci(values, stat=np.mean, mean_block=None, draws=2000, seed=0, level=0.95):
    """Percentile CI for `stat` of a time-ordered series, plus the point estimate."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return float(stat(x)) if len(x) else np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(x), mean_block or default_block_length(len(x)), rng, draws)
    stats = np.apply_along_axis(stat, 1, x[idx])
    lo, hi = np.percentile(stats, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(stat(x)), float(lo), float(hi)
