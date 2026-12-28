"""The forward-window utility must reduce to the existing one-day path when horizon=1."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import statsmodels.api as sm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecasting import load_forecasting_data, prepare_supervised_forecasting_data
from src.games import exact_shapley, loo_values
from src.shapley import _coalition_forecast
from src.utility import BlockGame, har_ols
from src.models import HAR_RV_COLUMNS

TARGET = "2020-01-02"
DATA = load_forecasting_data()


def old_utility(model, mask_blocks, **kwargs):
    game = BlockGame(DATA, TARGET, model, horizon=1, **kwargs)
    supervised = prepare_supervised_forecasting_data(DATA)
    included = np.array([(mask_blocks >> j) & 1 for j in range(game.n_players)], dtype=bool)
    old = _coalition_forecast(DATA, supervised, game.position, model, game.blocks, included, None, {})
    return game, old["utility"], old["variance"]


class ForwardWindowUtility(unittest.TestCase):
    def test_har_closed_form_matches_statsmodels(self):
        supervised = prepare_supervised_forecasting_data(DATA)
        rows = supervised.loc[supervised["target_position"] < 3000]
        beta = har_ols(rows[HAR_RV_COLUMNS], rows["next_day_log_realized_variance"])
        reference = sm.OLS(rows["next_day_log_realized_variance"].to_numpy(),
                           sm.add_constant(rows[HAR_RV_COLUMNS], has_constant="add")).fit().params.to_numpy()
        np.testing.assert_allclose(beta, reference, rtol=1e-9, atol=1e-10)

    def test_horizon_one_equals_existing_path_for_har_and_garch(self):
        rng = np.random.default_rng(3)
        for model in ("HAR", "GARCH"):
            n = BlockGame(DATA, TARGET, model, horizon=1).n_players
            masks = [0, (1 << n) - 1] + [int(sum(1 << j for j in np.flatnonzero(rng.random(n) < 0.5))) for _ in range(2)]
            for mask in masks:
                game, utility, _ = old_utility(model, mask)
                self.assertAlmostEqual(game(mask), utility, places=8, msg=f"{model} mask={mask}")

    def test_garch_forward_filter_first_step_is_next_day_variance(self):
        game = BlockGame(DATA, TARGET, "GARCH", horizon=5)
        forecast = game.forecasts(game.full_mask)
        _, _, variance = old_utility("GARCH", game.full_mask)
        self.assertAlmostEqual(forecast[0], variance, places=12)
        self.assertEqual(len(forecast), 5)

    def test_shapley_is_efficient_on_coarse_har_players_and_loo_is_not_required_to_be(self):
        # Merge consecutive blocks into 6 players so exact enumeration is cheap.
        base = BlockGame(DATA, TARGET, "HAR", horizon=22)
        groups = [list(map(int, g)) for g in np.array_split(np.arange(len(base.blocks)), 6)]
        game = BlockGame(DATA, TARGET, "HAR", players=groups, horizon=22)
        shap = exact_shapley(game, game.n_players)
        self.assertAlmostEqual(shap.sum(), game(game.full_mask) - game(0), places=10)
        self.assertEqual(len(loo_values(game, game.n_players)), 6)

    def test_xgboost_runs_forward_window(self):
        game = BlockGame(DATA, TARGET, "XGBoost", horizon=22, max_depth=2)
        value = game(game.full_mask)
        self.assertTrue(np.isfinite(value) and value < 0)

    def test_players_must_be_disjoint(self):
        with self.assertRaises(ValueError):
            BlockGame(DATA, TARGET, "HAR", players=[[0, 1], [1, 2]])


if __name__ == "__main__":
    unittest.main()
