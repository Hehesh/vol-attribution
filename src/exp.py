"""Attribution-stability experiments (PREREG.md): raw coalition-utility collection for one origin.

One model fit per coalition is scored on W consecutive 22-session windows (window 0 = value window,
window 1 = prospective transfer). Everything the analysis needs is stored raw, so estimators, reliability,
semivalues and datamodels can be recomputed offline without refitting:

  loo        (K, W)         v(N) - v(N \\ i)
  perm_*     marginals (P, K, W) by player, and positions (P, K): the size of the coalition i joined
  bz_*       Bernoulli(1/2) coalitions (D, K) and utilities (D, W)
  dm_*       coalitions with inclusion probability q ~ U(0,1) for the fitted linear datamodel
  test_*     removal sets (random and contiguous) and the actual effect v(N) - v(N \\ G) on each window
  curve_*    marginal contributions m_i(k) of pre-chosen blocks at stratified coalition sizes
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting import losses
from src.utility import BlockGame, WeeklyBlockGame

WINDOW = 22
FRACTIONS = (0.10, 0.25, 0.50, 0.75)


class _VectorUtility:
    """Utility as a vector over `n_windows` consecutive forward windows of `window_len` forecasts (one fit)."""

    window_len = WINDOW

    def _utilities(self, mask):
        if mask not in self._cache:
            forecast = self.forecasts(mask)
            out = []
            for w in range(self.n_windows):
                part = slice(w * self.window_len, (w + 1) * self.window_len)
                keep = self.valid[part]
                qlike, _ = losses(self.actual[part][keep], forecast[part][keep])
                out.append(-float(np.mean(qlike)))
            self._cache[mask] = np.array(out)
        return self._cache[mask]

    def vec(self, mask):
        return self._utilities(mask)


class MultiWindowGame(_VectorUtility, BlockGame):
    """Daily BlockGame over consecutive 22-session windows."""

    def __init__(self, data, target_date, model, windows=4, **kw):
        super().__init__(data, target_date, model, horizon=WINDOW * windows, **kw)
        self.n_windows = windows

    def window_positions(self):
        """(first, last) session position covered by the targets of each window."""
        return np.array([[self.position + w * WINDOW, self.position + (w + 1) * WINDOW - 1] for w in range(self.n_windows)])


class WeeklyMultiWindowGame(_VectorUtility, WeeklyBlockGame):
    """Weekly BlockGame over consecutive windows of `window_len` weekly origins."""

    def __init__(self, data, rows, origin_date, model, windows=4, window_len=4, **kw):
        super().__init__(data, rows, origin_date, model, horizon=window_len * windows, **kw)
        self.n_windows, self.window_len = windows, int(window_len)

    def window_positions(self):
        first = self.window_rows["target_start_position"].to_numpy()
        last = self.window_rows["target_position"].to_numpy()
        n = self.window_len
        return np.array([[first[w * n], last[(w + 1) * n - 1]] for w in range(self.n_windows)])


def to_mask(row):
    """Boolean membership row -> Python int bitmask (bit j = block j present)."""
    return int.from_bytes(np.packbits(np.asarray(row, dtype=bool), bitorder="little").tobytes(), "little")


def origin_dates(data, start, step_blocks, windows, block=22):
    first = int(np.flatnonzero(data["date"] >= pd.Timestamp(start))[0])
    positions = range(first, len(data) - WINDOW * windows, block * step_blocks)
    return [data["date"].iloc[p] for p in positions]


def block_state_table(game):
    """Block mean log RV and its change from the previous block (observables, no attribution values)."""
    log_rv = game.data["log_rv_1"].to_numpy()
    s = game.blocks["block_start_position"].to_numpy().astype(int)
    e = game.blocks["block_end_position"].to_numpy().astype(int)
    mean = np.array([np.nanmean(log_rv[a:b + 1]) for a, b in zip(s, e)])
    change = np.abs(np.diff(mean, prepend=mean[0]))
    return mean, change


def choose_curve_blocks(mean, change, per_class=3):
    """Pre-registered rule: 3 highest, 3 lowest block mean log RV, and 3 largest |change| (transitions)."""
    order_hi, order_lo, order_tr = np.argsort(-mean), np.argsort(mean), np.argsort(-change)
    chosen, labels = [], []
    for name, order in (("high", order_hi), ("low", order_lo), ("transition", order_tr)):
        picked = [int(i) for i in order if int(i) not in chosen][:per_class]
        chosen += picked
        labels += [name] * len(picked)
    return np.array(chosen), np.array(labels)


def _perm_half(game, K, P, rng):
    """Permutation marginals for one independent half: (P, K, W) by player, (P, K) join sizes."""
    W = game.n_windows
    empty = game.vec(0)
    marg = np.zeros((P, K, W))
    pos = np.zeros((P, K), dtype=np.int16)
    for p in range(P):
        order = rng.permutation(K)
        mask, prev = 0, empty
        for j, i in enumerate(order):
            mask |= 1 << int(i)
            cur = game.vec(mask)
            marg[p, i], pos[p, i] = cur - prev, j
            prev = cur
    return marg, pos


def _bernoulli(game, K, D, rng, uniform_q):
    q = rng.random((D, 1)) if uniform_q else np.full((D, 1), 0.5)
    members = rng.random((D, K)) < q
    util = np.array([game.vec(to_mask(r)) for r in members])
    return members, util


def _removal_sets(K, fraction, n, rng, contiguous):
    m = max(1, int(round(fraction * K)))
    out = np.zeros((n, K), dtype=bool)
    for r in range(n):
        if contiguous:
            a = int(rng.integers(0, K - m + 1))
            out[r, a:a + m] = True
        else:
            out[r, rng.choice(K, size=m, replace=False)] = True
    return out


def _curves(game, K, blocks, sizes, R, rng):
    W = game.n_windows
    out = np.zeros((len(blocks), len(sizes), R, W))
    for bi, b in enumerate(blocks):
        others = np.delete(np.arange(K), b)
        for si, k in enumerate(sizes):
            for r in range(R):
                members = np.zeros(K, dtype=bool)
                members[rng.choice(others, size=int(k), replace=False)] = True
                m0 = to_mask(members)
                out[bi, si, r] = game.vec(m0 | (1 << int(b))) - game.vec(m0)
    return out


def collect_origin(data, date, model, seed, P=100, test_n=100, curve_R=30, curve_sizes=16, windows=4,
                   fit_noise=False, curves=True, factory=None, **model_kwargs):
    """Everything stored for one (model, origin). P = permutations per half = matched budget P*K fits.

    `factory(**model_kwargs)` builds the game; the default is the daily game at target date `date`.
    """
    if factory is None:
        def factory(**kw):
            return MultiWindowGame(data, date, model, windows=windows, **kw)
    game = factory(**model_kwargs)
    K, rng = game.n_players, np.random.default_rng(seed)
    full = game.vec(game.full_mask)
    out = {"K": K, "full": full, "empty": game.vec(0), "block_id": game.blocks["block_id"].to_numpy(),
           "block_mean_log_rv": block_state_table(game)[0],
           "age": game.blocks["age_trading_days"].to_numpy(),
           "context_state": float(np.nanmean(data["log_rv_1"].to_numpy()[game.position - 22:game.position])),
           "position": game.position,
           "block_start": game.blocks["block_start_position"].to_numpy(),
           "block_end": game.blocks["block_end_position"].to_numpy(),
           "window_pos": game.window_positions()}
    out["loo"] = np.array([full - game.vec(game.full_mask & ~(1 << i)) for i in range(K)])
    for h in ("A", "B"):
        out[f"perm_marg_{h}"], out[f"perm_pos_{h}"] = _perm_half(game, K, P, rng)
        out[f"bz_members_{h}"], out[f"bz_util_{h}"] = _bernoulli(game, K, P * K, rng, uniform_q=False)
    # Datamodel training set: 2PK coalitions (two halves of PK each), the same total budget as A + B.
    out["dm_members"], out["dm_util"] = _bernoulli(game, K, 2 * P * K, rng, uniform_q=True)
    for contiguous, tag in ((False, "rand"), (True, "contig")):
        for f in FRACTIONS:
            sets = _removal_sets(K, f, test_n, rng, contiguous)
            eff = np.array([full - game.vec(game.full_mask & ~to_mask(s)) for s in sets])
            out[f"test_{tag}_{int(f * 100)}_sets"], out[f"test_{tag}_{int(f * 100)}_effect"] = sets, eff
    if curves:
        mean, change = block_state_table(game)
        blocks, labels = choose_curve_blocks(mean, change)
        sizes = np.unique(np.round(np.linspace(0, K - 1, curve_sizes)).astype(int))
        out["curve_blocks"], out["curve_labels"], out["curve_sizes"] = blocks, labels, sizes
        out["curve_marg"] = _curves(game, K, blocks, sizes, curve_R, rng)
    if fit_noise and model == "XGBoost":
        for s in (1, 2):
            g = factory(**{**model_kwargs, "subsample": 0.8, "random_state": s})
            f_s = g.vec(g.full_mask)
            out[f"fn{s}_loo"] = np.array([f_s - g.vec(g.full_mask & ~(1 << i)) for i in range(K)])
            out[f"fn{s}_perm_marg"], out[f"fn{s}_perm_pos"] = _perm_half(g, K, P, np.random.default_rng(seed + 77 * s))
    out["fits"] = len(game._cache)
    return out


def save_origin(path, out, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **{k: np.asarray(v) for k, v in out.items()})
