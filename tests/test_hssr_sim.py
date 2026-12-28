"""HSSR simulation: path/feature consistency and oracle properties."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hssr_sim import fit_rule, har_features, oracle_losses, qlike_log, run_replication, simulate_path, trailing_losses


class Paths(unittest.TestCase):
    def test_regime_b_has_higher_mean_after_the_break(self):
        y = simulate_path(6000, 1.0, 3000, np.random.default_rng(0))
        self.assertGreater(y[3500:].mean() - y[:3000].mean(), 0.4)

    def test_gap_zero_is_stationary(self):
        y = simulate_path(6000, 0.0, 3000, np.random.default_rng(1))
        self.assertAlmostEqual(y[3500:].mean(), y[:3000].mean(), delta=0.25)

    def test_features_match_definitions(self):
        y = simulate_path(200, 0.0, 100, np.random.default_rng(2))
        f = har_features(y)
        rv = np.exp(y)
        self.assertAlmostEqual(f[50, 1], np.log(rv[46:51].mean()))
        self.assertAlmostEqual(f[50, 2], np.log(rv[29:51].mean()))
        self.assertTrue(np.isnan(f[:21]).all())


class NoLookAhead(unittest.TestCase):
    def test_fit_uses_only_matured_rows(self):
        y = simulate_path(900, 0.0, 450, np.random.default_rng(3))
        f = har_features(y)
        t = 600
        b1 = fit_rule(f, y, t, None)
        y2 = y.copy(); y2[t + 1:] += 5.0
        f2 = har_features(y2)
        np.testing.assert_allclose(fit_rule(f2, y2, t, None), b1)       # rows with target <= t only; y[t+1:] never used

    def test_trailing_losses_shape_and_positive(self):
        y = simulate_path(900, 0.0, 450, np.random.default_rng(4))
        loss = trailing_losses(har_features(y), y, 700, 30)
        self.assertEqual(loss.shape, (30, 5))
        self.assertTrue((loss >= 0).all())


class Oracle(unittest.TestCase):
    def test_qlike_zero_at_truth(self):
        self.assertEqual(qlike_log(np.array([1.0]), np.array([1.0]))[0], 0.0)

    def test_oracle_losses_are_positive_and_shaped(self):
        y = simulate_path(900, 0.0, 450, np.random.default_rng(5))
        o = oracle_losses(har_features(y), y, 700, 0.0, 450, 0, np.random.default_rng(6), paths=60, horizon=60)
        self.assertEqual(o.shape, (5,))
        self.assertTrue((o > 0).all())

    def test_replication_runs_and_chooses_valid_rules(self):
        rows = run_replication(0, 1.0, break_day=500, n=1500, origins=[1300, 1400], validations=(50,), paths=40, horizon=40)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(0 <= r["chosen"] <= 3 and r["loss_adaptive"] >= r["oracle_best_loss"] - 1e-12 for r in rows))


if __name__ == "__main__":
    unittest.main()
