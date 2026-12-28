"""Layer A: exact properties of the attribution solvers on stylized games."""
from __future__ import annotations

import itertools
import sys
import unittest
from math import factorial
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.games import (CachedGame, concentration, exact_banzhaf, exact_shapley, loo_values,
                       permutation_shapley, removal_curve, sampled_banzhaf)


def has(mask, *players):
    return any((mask >> p) & 1 for p in players)


class StylizedGames(unittest.TestCase):
    def test_redundancy_loo_is_zero_and_shapley_splits_value(self):
        # Players 0 and 1 carry the same information (value a); player 2 is independent (value b).
        a, b = 3.0, 2.0
        v = lambda m: a * has(m, 0, 1) + b * has(m, 2)
        np.testing.assert_allclose(loo_values(v, 3), [0.0, 0.0, b])
        np.testing.assert_allclose(exact_shapley(v, 3), [a / 2, a / 2, b])

    def test_complementarity_loo_overcounts_and_shapley_is_efficient(self):
        v = lambda m: float(has(m, 0) and has(m, 1))
        loo, shapley = loo_values(v, 2), exact_shapley(v, 2)
        np.testing.assert_allclose(loo, [1.0, 1.0])  # sums to 2 > total gain of 1
        np.testing.assert_allclose(shapley, [0.5, 0.5])
        self.assertAlmostEqual(shapley.sum(), v(0b11) - v(0))

    def test_reliance_on_interchangeable_stress_episodes(self):
        # k stress episodes are interchangeable (any one delivers value c); m calm blocks add b each.
        c, b, m = 4.0, 1.0, 3
        for k in (2, 3, 5):
            stress = list(range(k))
            calm = list(range(k, k + m))
            v = lambda mask: c * has(mask, *stress) + b * sum(has(mask, j) for j in calm)
            loo, shap = loo_values(v, k + m), exact_shapley(v, k + m)
            self.assertAlmostEqual(loo[stress].sum(), 0.0)  # LOO: stress looks irrelevant
            # Shapley: stress share is constant in k and equals c / (c + m b)
            self.assertAlmostEqual(shap[stress].sum() / shap.sum(), c / (c + m * b))
            np.testing.assert_allclose(shap[stress], c / k)
        # Concentration: Shapley spreads stress value across k episodes; LOO hides it entirely.
        self.assertAlmostEqual(concentration([0, 0, 1, 1, 1]), 1 / 3)

    def test_additive_game_all_methods_agree(self):
        weights = np.array([1.0, -0.5, 2.0, 0.3])
        v = lambda m: sum(weights[j] for j in range(4) if (m >> j) & 1)
        np.testing.assert_allclose(loo_values(v, 4), weights)
        np.testing.assert_allclose(exact_shapley(v, 4), weights)
        np.testing.assert_allclose(exact_banzhaf(v, 4), weights)


class SolverCorrectness(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.table = rng.normal(size=1 << 5)
        self.v = lambda m: self.table[m]

    def test_exact_shapley_matches_permutation_average_and_is_efficient(self):
        n = 5
        brute = np.zeros(n)
        for order in itertools.permutations(range(n)):
            mask = 0
            for i in order:
                brute[i] += self.table[mask | (1 << i)] - self.table[mask]
                mask |= 1 << i
        brute /= factorial(n)
        shap = exact_shapley(self.v, n)
        np.testing.assert_allclose(shap, brute, atol=1e-12)
        self.assertAlmostEqual(shap.sum(), self.table[-1] - self.table[0])

    def test_sampled_permutation_shapley_converges_and_is_efficient(self):
        exact = exact_shapley(self.v, 5)
        values, se, samples = permutation_shapley(self.v, 5, permutations=4000, seed=1)
        self.assertLess(np.max(np.abs(values - exact) / (3 * se)), 1.5)
        self.assertAlmostEqual(values.sum(), self.table[-1] - self.table[0])  # each ordering telescopes

    def test_sampled_banzhaf_close_to_exact(self):
        exact = exact_banzhaf(self.v, 5)
        np.testing.assert_allclose(sampled_banzhaf(self.v, 5, draws=20000, seed=2), exact, atol=0.1)

    def test_cache_fits_each_coalition_once(self):
        calls = []
        game = CachedGame(lambda m: calls.append(m) or 0.0, 4)
        exact_shapley(game, 4)
        loo_values(game, 4)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(game.evaluations, 16)

    def test_removal_curve_falls_fastest_for_correct_ranking(self):
        weights = np.array([5.0, 1.0, 3.0])
        v = lambda m: sum(weights[j] for j in range(3) if (m >> j) & 1)
        good = removal_curve(weights, v, 3)
        bad = removal_curve(-weights, v, 3)
        self.assertLess(good.sum(), bad.sum())
        np.testing.assert_allclose(good, [9, 4, 1, 0])


if __name__ == "__main__":
    unittest.main()
