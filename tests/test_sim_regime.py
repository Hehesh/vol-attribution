"""Layer B simulation: construction checks and one tiny end-to-end replication."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.games import exact_shapley, loo_values
from src.sim_regime import METHODS, SimGame, SimSpec, place_episodes, run_replication


SMALL = SimSpec(n_blocks=12, episodes=2, oracle_windows=40)


class SimulationConstruction(unittest.TestCase):
    def test_episodes_are_placed_without_adjacency(self):
        rng = np.random.default_rng(0)
        labels = place_episodes(60, 5, 2, rng)
        self.assertEqual(labels.sum(), 10)
        # episodes are separated by at least one calm block
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, labels, 0])))[::2]
        self.assertTrue((runs == 2).all())

    def test_first_forward_feature_row_equals_last_history_features(self):
        game = SimGame(SMALL, seed=1)
        last = game.data[["log_rv_1", "log_rv_5", "log_rv_22"]].iloc[-1].to_numpy()
        np.testing.assert_allclose(game.features[:, 0, :], np.tile(last, (len(game.features), 1)), rtol=1e-10)

    def test_full_beta_equals_ols_on_all_rows(self):
        game = SimGame(SMALL, seed=2)
        reference = np.linalg.lstsq(game.X, game.y, rcond=None)[0]
        np.testing.assert_allclose(game.beta(game.full), reference, rtol=1e-9)

    def test_seeded_games_are_reproducible(self):
        a, b = SimGame(SMALL, seed=5), SimGame(SMALL, seed=5)
        np.testing.assert_array_equal(a.actual, b.actual)

    def test_shapley_efficiency_on_realized_utility(self):
        game = SimGame(SMALL, seed=3)
        phi = exact_shapley(game.realized, game.n)
        self.assertAlmostEqual(phi.sum(), game.realized(game.full) - game.realized(0), places=8)
        self.assertEqual(len(loo_values(game.realized, game.n)), game.n)


class EndToEnd(unittest.TestCase):
    def test_tiny_replication_returns_every_method(self):
        rows = run_replication(SMALL, seed=4, permutations=10, banzhaf_draws=100, n_subsets=20)
        self.assertEqual({r["method"] for r in rows}, set(METHODS))
        for r in rows:
            self.assertTrue(np.isfinite(r["removal_auc"]))


if __name__ == "__main__":
    unittest.main()
