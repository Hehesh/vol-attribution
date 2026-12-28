"""Layer C: out-of-time attribution validity on SPY at one forecast origin.

Values are estimated on the value window (22 sessions after the origin) and judged
on the next, non-overlapping 22 sessions. Both windows use the same coalition fits.
Scoring code is shared with the simulation (src/sim_regime.py), so real-data and
simulated results are computed identically; the "oracle" here is the realized
evaluation window, which is noisy, hence many origins and a block bootstrap.

"Stress" blocks are the top decile of block mean log RV, with the threshold computed
from the blocks available at the origin (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.sim_regime import estimate_values, evaluate_values, group_analysis
from src.utility import BlockGame

STRESS_QUANTILE = 0.90


class EmpiricalGame:
    """Adapter exposing BlockGame through the interface the shared scorers expect."""

    def __init__(self, data, target_date, model, horizon=22, context_size=252, block_size=22, **model_kwargs):
        self.bg = BlockGame(data, target_date, model, horizon=horizon, context_size=context_size,
                            block_size=block_size, eval_offset=horizon, **model_kwargs)
        self.data, self.model = data, model
        self.n, self.full, self.blocks = self.bg.n_players, self.bg.full_mask, self.bg.blocks
        self.realized, self.oracle = self.bg, self.bg.evaluation
        log_rv = data["log_rv_1"].to_numpy()
        starts = self.blocks["block_start_position"].to_numpy().astype(int)
        ends = self.blocks["block_end_position"].to_numpy().astype(int)
        self.block_state = np.array([np.nanmean(log_rv[s:e + 1]) for s, e in zip(starts, ends)])
        p = self.bg.position
        self.context_state = float(np.nanmean(log_rv[p - 22:p]))
        ret = np.abs(data["daily_return"].to_numpy())
        self.block_features = np.array([[np.nanmean(log_rv[s:e + 1]), np.nanstd(log_rv[s:e + 1]), np.nanmean(ret[s:e + 1])]
                                        for s, e in zip(starts, ends)])
        self.is_stress = self.block_state >= np.quantile(self.block_state, STRESS_QUANTILE)

    def stress_mask(self):
        return int(sum(1 << int(j) for j in np.flatnonzero(self.is_stress)))


def cooks_distance_values(game):
    """Block Cook's distance for HAR: overlap-aware deletion, coefficient shift in the X'X metric.

    A magnitude-only influence measure from classical regression diagnostics.
    """
    beta_full, features = game.bg.har_coefficients(game.full)
    X = np.column_stack([np.ones(len(features)), features])
    # The full coalition keeps every training row, so X and y line up with the full fit.
    y = game.bg.training["next_day_log_realized_variance"].to_numpy()
    resid = y - X @ beta_full
    k = X.shape[1]
    s2 = float(resid @ resid / (len(X) - k))
    xtx = X.T @ X
    out = np.empty(game.n)
    for j in range(game.n):
        beta_j, _ = game.bg.har_coefficients(game.full & ~(1 << j))
        d = beta_full - beta_j
        out[j] = float(d @ xtx @ d / (k * s2))
    return out


def kmeans_groups(game, seed=0):
    """Three regime groups by k-means on the standardised block state vector (mean log RV, s.d. of log RV,
    mean absolute return), fitted on the blocks available at the origin; labelled low to high by mean log RV."""
    from sklearn.cluster import KMeans
    f = game.block_features
    z = (f - f.mean(axis=0)) / np.where(f.std(axis=0) == 0, 1.0, f.std(axis=0))
    km = KMeans(3, n_init=10, random_state=seed).fit(z)
    order = np.argsort(km.cluster_centers_[:, 0])
    rank = np.empty(3, dtype=int)
    rank[order] = np.arange(3)
    return rank[km.labels_]


def run_origin(data, target_date, model, permutations=100, banzhaf_draws=1000, n_subsets=100,
               seed=0, context_size=252, horizon=22, block_size=22, labels="tercile", **model_kwargs):
    game = EmpiricalGame(data, target_date, model, horizon=horizon, context_size=context_size,
                         block_size=block_size, **model_kwargs)
    rng = np.random.default_rng(seed)
    values, mean_se = estimate_values(game, rng, permutations, banzhaf_draws)
    if model == "HAR":
        values["CooksD"] = cooks_distance_values(game)
    rows = evaluate_values(game, values, rng, n_subsets, in_window=True)
    group = group_analysis(game, kmeans_groups(game) if labels == "kmeans" else None)
    meta = {"model": model, "origin_target_date": pd.Timestamp(target_date), "blocks": game.n,
            "stress_blocks": int(game.is_stress.sum()), "shapley_mean_mc_se": mean_se, **group,
            "value_window_utility_full": float(game.realized(game.full)),
            "value_window_utility_empty": float(game.realized(0)),
            "eval_window_utility_full": float(game.oracle(game.full)),
            "eval_window_utility_empty": float(game.oracle(0)), "coalition_fits": len(game.bg._cache)}
    block_rows = [{"model": model, "origin_target_date": pd.Timestamp(target_date), "method": method,
                   "block_id": int(b), "value": float(v)}
                  for method, vals in values.items() for b, v in zip(game.blocks["block_id"], vals)]
    return [{**meta, **row} for row in rows], block_rows
