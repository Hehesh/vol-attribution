"""Model-agnostic attribution solvers for a cooperative game.

A game is a value function v(mask) -> float, where `mask` is an int whose bit j
says player j is present. Players can be 22-session blocks or regime groups; the
solvers do not know. Every solver caches v, so repeated coalitions are fitted once.

Positive values mean a player raises utility. Shapley values sum to
v(full) - v(empty) (efficiency); LOO values do not.
"""
from __future__ import annotations

from math import factorial

import numpy as np


class CachedGame:
    """Wrap v with a coalition cache and expose the fit count."""

    def __init__(self, value_fn, n_players):
        self.value_fn, self.n = value_fn, int(n_players)
        self.cache = {}
        self.full_mask = (1 << self.n) - 1

    def __call__(self, mask):
        if mask not in self.cache:
            self.cache[mask] = float(self.value_fn(mask))
        return self.cache[mask]

    @property
    def evaluations(self):
        return len(self.cache)


def _as_game(value_fn, n_players):
    return value_fn if isinstance(value_fn, CachedGame) else CachedGame(value_fn, n_players)


def loo_values(value_fn, n_players):
    """v(N) - v(N \\ {i}): the full-history marginal contribution."""
    game = _as_game(value_fn, n_players)
    full = game(game.full_mask)
    return np.array([full - game(game.full_mask & ~(1 << i)) for i in range(game.n)])


def exact_shapley(value_fn, n_players):
    """Exact Shapley by enumerating all 2^n coalitions (use for n <= ~16)."""
    game = _as_game(value_fn, n_players)
    n = game.n
    if n > 20:
        raise ValueError("Exact enumeration is limited to 20 players; use permutation_shapley.")
    weight = [factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)]
    values = np.zeros(n)
    for mask in range(1 << n):
        v_without = game(mask)
        size = mask.bit_count()
        if size == n:
            continue
        for i in range(n):
            if not (mask >> i) & 1:
                values[i] += weight[size] * (game(mask | (1 << i)) - v_without)
    return values


def exact_banzhaf(value_fn, n_players):
    """Exact Banzhaf: equal weight on every coalition of the other players."""
    game = _as_game(value_fn, n_players)
    n = game.n
    if n > 20:
        raise ValueError("Exact enumeration is limited to 20 players; use sampled_banzhaf.")
    values = np.zeros(n)
    for mask in range(1 << n):
        v_without = game(mask)
        for i in range(n):
            if not (mask >> i) & 1:
                values[i] += game(mask | (1 << i)) - v_without
    return values / 2 ** (n - 1)


def orderings(n_players, permutations, seed):
    """Common random orderings; reuse across models for paired comparison."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n_players) for _ in range(permutations)]


def permutation_shapley(value_fn, n_players, permutations=100, seed=0, order_list=None,
                        progress=None):
    """Sampled-permutation Shapley.

    Returns (values, standard_errors, samples) where samples[p, i] is player i's
    marginal contribution in ordering p. Standard errors are Monte Carlo error only.
    """
    game = _as_game(value_fn, n_players)
    order_list = orderings(game.n, permutations, seed) if order_list is None else order_list
    if len(order_list) < 2:
        raise ValueError("At least two orderings are required for Monte Carlo uncertainty.")
    empty = game(0)
    samples = np.zeros((len(order_list), game.n))
    for p, order in enumerate(order_list):
        mask, previous = 0, empty
        for i in order:
            mask |= 1 << int(i)
            current = game(mask)
            samples[p, i] = current - previous
            previous = current
        if progress and (p + 1) % progress == 0:
            print(f"  {p + 1}/{len(order_list)} orderings, {game.evaluations} unique fits", flush=True)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(order_list)), samples


def sampled_banzhaf(value_fn, n_players, draws=2000, seed=0):
    """Maximum-sample-reuse Banzhaf: each draw includes every player w.p. 1/2.

    phi_i = mean v(S | i in S) - mean v(S | i not in S), using the same draws for
    all players. Draws are re-sampled until every player has both kinds.
    """
    game = _as_game(value_fn, n_players)
    rng = np.random.default_rng(seed)
    members = rng.random((draws, game.n)) < 0.5
    scores = np.array([game(int(sum(1 << j for j in np.flatnonzero(row)))) for row in members])
    inside = np.array([scores[members[:, i]].mean() for i in range(game.n)])
    outside = np.array([scores[~members[:, i]].mean() for i in range(game.n)])
    return inside - outside


def concentration(values):
    """Herfindahl index of absolute values; 1/n is spread evenly, 1 is one player."""
    weight = np.abs(np.asarray(values, dtype=float))
    total = weight.sum()
    return float(np.sum((weight / total) ** 2)) if total > 0 else float("nan")


def removal_curve(values, value_fn, n_players, descending=True, steps=None):
    """Utility after removing the top-k players by value, k = 0..steps.

    `descending=True` removes the most valuable first: a good attribution makes
    utility fall quickly. Returns an array of utilities.
    """
    game = _as_game(value_fn, n_players)
    order = np.argsort(-np.asarray(values) if descending else np.asarray(values), kind="stable")
    steps = game.n if steps is None else steps
    mask, curve = game.full_mask, [game(game.full_mask)]
    for i in order[:steps]:
        mask &= ~(1 << int(i))
        curve.append(game(mask))
    return np.array(curve)
