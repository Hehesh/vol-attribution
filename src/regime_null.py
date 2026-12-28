"""Monte Carlo null calibration of the regime-importance label.

Null: the conditional mean of log variance is the same in every VIX band. The real design (features, VIX,
bands, train/test split) is held fixed, outcomes are simulated as `mean + residual`, with residuals resampled
uniformly within the row's VIX band (so regime-specific noise scales stay). The mean function is either the
linear HAR fit or an XGBoost fit on the training rows (nuisance-parameter sensitivity; thresholds use the
larger of the two per cell, in the spirit of maximised Monte Carlo tests, Dufour 2006).

Alternative: add `delta` to the log variance of every row (train and test) in one band, so the mean function
genuinely differs in that band.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.models import make_xgboost_regressor
from src.regime_game import RegimeGame


def null_mean(game: RegimeGame, kind: str):
    """Fitted mean of log variance for train and test rows under a regime-invariant mean function."""
    x_all = np.vstack([game._x_train, game._x_test])
    if kind == "har":
        design = np.column_stack([np.ones(len(game._x_train)), game._x_train])
        beta, *_ = np.linalg.lstsq(design, game._y_train, rcond=None)
        return np.column_stack([np.ones(len(x_all)), x_all]) @ beta
    if kind == "xgb":
        reg = make_xgboost_regressor(random_state=0, **game.model_kwargs)
        reg.fit(game._x_train, game._y_train)
        return reg.predict(x_all)
    raise ValueError(kind)


def simulate_outcomes(game: RegimeGame, mu, residual_pool_by_band, rng, delta=0.0, band=None):
    bands = np.concatenate([game.train_band, game.test_band])
    y = mu.copy()
    for b, pool in enumerate(residual_pool_by_band):
        idx = np.flatnonzero(bands == b)
        y[idx] += rng.choice(pool, size=len(idx), replace=True)
    if delta and band is not None:
        y[bands == band] += delta
    n = len(game.train)
    return y[:n], y[n:]


def _one(args):
    game, mu, pools, seed, delta, band, exclude_years, in_range = args
    rng = np.random.default_rng(seed)
    ytr, yte = simulate_outcomes(game, mu, pools, rng, delta, band)
    return game.with_outcome(ytr, yte).effect_vector(exclude_years, in_range)


def run_replicates(game: RegimeGame, mean_kind: str, reps: int, seed: int, delta=0.0, band=None,
                   exclude_years=(), in_range=False, workers=6):
    """Effect arrays (reps, n_arms, 5) from simulated datasets, one per seed."""
    mu = null_mean(game, mean_kind)
    resid = game._y_train - mu[: len(game.train)]
    pools = [resid[game.train_band == b] for b in range(game.n_players)]
    jobs = [(game, mu, pools, seed + i, delta, band, exclude_years, in_range) for i in range(reps)]
    if workers <= 1:
        return np.array([_one(j) for j in jobs])
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(_one, jobs, chunksize=max(1, reps // (workers * 4)))))


def thresholds(null_effects, q=0.95):
    """Per-cell upper quantile, and max-T quantile of studentised effects across cells (Westfall-Young style)."""
    mean, sd = np.nanmean(null_effects, axis=0), np.nanstd(null_effects, axis=0, ddof=1)
    cell_q = np.nanquantile(null_effects, q, axis=0)
    z = (null_effects - mean) / np.where(sd > 0, sd, np.nan)
    maxt_q = float(np.nanquantile(np.nanmax(z.reshape(len(z), -1), axis=1), q))
    return {"mean": mean, "sd": sd, "cell_q": cell_q, "maxt_q": maxt_q}


def decide(effects, thr_list):
    """Cell-wise and family-wise decisions.

    Cell-wise: the effect exceeds the largest per-cell 95th percentile across the null means considered.
    Family-wise: the studentised effect exceeds the max-T quantile under *every* null mean considered.
    """
    cell_q = np.nanmax(np.stack([t["cell_q"] for t in thr_list]), axis=0)
    cell = effects > cell_q
    fam = np.ones(effects.shape, dtype=bool)
    for t in thr_list:
        z = (effects - t["mean"]) / np.where(t["sd"] > 0, t["sd"], np.nan)
        fam &= z > t["maxt_q"]
    return cell, fam
