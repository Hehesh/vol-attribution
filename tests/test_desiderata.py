"""Numerical checks of the attributor desiderata predictions (D2, D3, D4) on toy games."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.games import exact_banzhaf, exact_shapley, loo_values


def redundancy_game(k, a=3.0, b=2.0):
    """k interchangeable stress episodes (value a if any is present) plus one independent block worth b."""
    def v(mask):
        return a * (mask & ((1 << k) - 1) != 0) + b * ((mask >> k) & 1)
    return v


class D2Redundancy(unittest.TestCase):
    def test_class_credit_by_method_as_k_grows(self):
        a = 3.0
        for k in range(1, 8):
            v = redundancy_game(k, a)
            n = k + 1
            loo, sh, bz = loo_values(v, n), exact_shapley(v, n), exact_banzhaf(v, n)
            if k >= 2:
                self.assertTrue(np.allclose(loo[:k], 0.0))                      # LOO fails
            else:
                self.assertAlmostEqual(loo[0], a)
            self.assertAlmostEqual(sh[:k].sum(), a)                              # Shapley credits the class a, shared a/k
            self.assertTrue(np.allclose(sh[:k], a / k))
            self.assertTrue(np.allclose(bz[:k], a / 2 ** (k - 1)))               # Banzhaf: a / 2^(k-1) each
            self.assertAlmostEqual(bz[:k].sum(), k * a / 2 ** (k - 1))           # class credit shrinks toward zero


class D3D4Efficiency(unittest.TestCase):
    def test_efficiency_only_for_shapley(self):
        rng = np.random.default_rng(0)
        table = rng.normal(size=16)
        v = lambda m: float(table[m])
        total = v(15) - v(0)
        self.assertAlmostEqual(exact_shapley(v, 4).sum(), total)
        self.assertFalse(np.isclose(loo_values(v, 4).sum(), total))
        self.assertFalse(np.isclose(exact_banzhaf(v, 4).sum(), total))

    def test_class_level_loo_misses_the_gain_by_exactly_the_interaction(self):
        # two classes; v(S) = x*[calm present] + y*[stress present] + g*[both present]
        x, y, g = 1.0, 2.0, 0.7
        v = lambda m: x * (m & 1) + y * ((m >> 1) & 1) + g * ((m & 3) == 3)
        interaction = v(3) - v(1) - v(2) + v(0)
        loo = loo_values(v, 2)
        self.assertAlmostEqual(loo.sum() - (v(3) - v(0)), interaction)
        self.assertAlmostEqual(exact_shapley(v, 2).sum(), v(3) - v(0))


if __name__ == "__main__":
    unittest.main()
