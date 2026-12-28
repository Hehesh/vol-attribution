"""Layer C components: bootstrap, evaluation window, and neural ensemble."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: F401  (must precede xgboost-importing modules; see scripts/run_layer_c.py)

from src.forecasting import load_forecasting_data, losses
from src.nn_model import fit_predict_nn
from src.stats import block_bootstrap_ci, stationary_bootstrap_indices
from src.utility import BlockGame

DATA = load_forecasting_data()
DATE = "2020-01-02"


class Bootstrap(unittest.TestCase):
    def test_indices_are_valid_and_blocks_wrap(self):
        idx = stationary_bootstrap_indices(50, 5, np.random.default_rng(0), 200)
        self.assertEqual(idx.shape, (200, 50))
        self.assertTrue(idx.min() >= 0 and idx.max() < 50)
        # consecutive picks are mostly adjacent (blocks), unlike an i.i.d. resample
        adjacent = np.mean((idx[:, 1:] - idx[:, :-1]) % 50 == 1)
        self.assertGreater(adjacent, 0.6)

    def test_ci_brackets_mean_for_noise(self):
        x = np.random.default_rng(1).normal(0.3, 1.0, size=200)
        point, lo, hi = block_bootstrap_ci(x, np.mean, seed=2)
        self.assertLess(lo, point)
        self.assertGreater(hi, point)
        self.assertLess(hi - lo, 0.8)


class EvaluationWindow(unittest.TestCase):
    def test_evaluation_utility_matches_manual_scoring_of_second_window(self):
        game = BlockGame(DATA, DATE, "HAR", horizon=22, eval_offset=22)
        mask = (1 << game.n_players) - 1 & ~0b101
        forecast = game.forecasts(mask)
        keep = game.valid[22:]
        qlike, _ = losses(game.actual[22:][keep], forecast[22:][keep])
        self.assertAlmostEqual(game.evaluation(mask), -float(qlike.mean()), places=12)
        self.assertAlmostEqual(game(mask), game._utilities(mask)[0], places=12)

    def test_value_window_is_unchanged_by_adding_an_evaluation_window(self):
        plain = BlockGame(DATA, DATE, "HAR", horizon=22)
        both = BlockGame(DATA, DATE, "HAR", horizon=22, eval_offset=22)
        self.assertAlmostEqual(plain(plain.full_mask), both(both.full_mask), places=12)

    def test_evaluation_window_must_follow_value_window(self):
        with self.assertRaises(ValueError):
            BlockGame(DATA, DATE, "HAR", horizon=22, eval_offset=10)


class NeuralEnsemble(unittest.TestCase):
    def test_deterministic_and_learns_a_linear_map(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 5))
        y = x @ np.array([1.0, -0.5, 0.0, 0.3, 0.2]) + 0.05 * rng.normal(size=400)
        a = fit_predict_nn(x, y, x[:50], epochs=300)
        b = fit_predict_nn(x, y, x[:50], epochs=300)
        np.testing.assert_allclose(a, b)
        self.assertGreater(np.corrcoef(a, y[:50])[0, 1], 0.95)


if __name__ == "__main__":
    unittest.main()
