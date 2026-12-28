"""The corrected (Duan smearing) conversion: positive, fit-specific, training-only; defaults unchanged."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.conversion import log_smearing
from src.forecasting import forecast_origin, load_forecasting_data, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, make_xgboost_regressor
from src.oracle_cal import OracleOrigin, OraclePath, OracleSpec
from src.regime_game import RegimeGame
from src.sample_rules import RULES, add_policies, rule_forecasts, use_corrected
from src.sim_regime import SimGame, SimSpec
from src.utility import BlockGame, har_ols
from tests.test_regime_game import synthetic_frame

DATA = load_forecasting_data()
TARGET = "2020-01-02"


def manual_factor(y, fitted):
    return float(np.mean(np.exp(np.asarray(y) - np.asarray(fitted))))


class Factor(unittest.TestCase):
    def test_matches_the_definition_and_exceeds_one_for_ols_residuals(self):
        rng = np.random.default_rng(0)
        e = rng.normal(0, 0.7, 500)
        e -= e.mean()
        self.assertAlmostEqual(np.exp(log_smearing(e, np.zeros(500))), np.mean(np.exp(e)), places=12)
        self.assertGreater(log_smearing(e, np.zeros(500)), 0)          # Jensen: mean-zero residuals give a factor > 1

    def test_rejects_empty_or_non_finite_residuals(self):
        for y in (np.array([]), np.array([np.nan, 1.0])):
            with self.assertRaises(ValueError):
                log_smearing(y, np.zeros_like(y))


class BlockGames(unittest.TestCase):
    def test_har_factor_is_computed_from_each_coalitions_own_rows(self):
        raw, corrected = BlockGame(DATA, TARGET, "HAR"), BlockGame(DATA, TARGET, "HAR", smear=True)
        for mask in (raw.full_mask, raw.full_mask & ~0b1111, 0):
            keep_blocks = raw.included_blocks(mask)
            rows = ~raw.overlap[:, ~keep_blocks].any(axis=1) if (~keep_blocks).any() else np.ones(len(raw.training), bool)
            t = raw.training.loc[rows]
            y = t["next_day_log_realized_variance"].to_numpy()
            beta = har_ols(t[HAR_RV_COLUMNS], y)
            factor = manual_factor(y, beta[0] + t[HAR_RV_COLUMNS].to_numpy() @ beta[1:])
            np.testing.assert_allclose(corrected.forecasts(mask), raw.forecasts(mask) * factor, rtol=1e-12)
            self.assertTrue((corrected.forecasts(mask) > 0).all())

    def test_xgboost_factor(self):
        raw = BlockGame(DATA, TARGET, "XGBoost", max_depth=2)
        corrected = BlockGame(DATA, TARGET, "XGBoost", max_depth=2, smear=True)
        t = raw.training
        reg = make_xgboost_regressor(max_depth=2)
        reg.fit(t[HAR_RV_COLUMNS], t["next_day_log_realized_variance"])
        factor = manual_factor(t["next_day_log_realized_variance"], reg.predict(t[HAR_RV_COLUMNS]))
        np.testing.assert_allclose(corrected.forecasts(raw.full_mask), raw.forecasts(raw.full_mask) * factor, rtol=1e-5)

    def test_forecast_uses_nothing_after_the_origin(self):
        game = BlockGame(DATA, TARGET, "HAR", smear=True)
        later = DATA.copy()
        later.loc[game.position:, "realized_variance"] *= 7          # targets after the origin
        other = BlockGame(later, TARGET, "HAR", smear=True)
        np.testing.assert_allclose(other.forecasts(game.full_mask), game.forecasts(game.full_mask), rtol=1e-12)

    def test_next_day_path_agrees_with_block_game(self):
        supervised = prepare_supervised_forecasting_data(DATA)
        game = BlockGame(DATA, TARGET, "HAR", horizon=1, smear=True)
        one = forecast_origin(DATA, supervised, game.position, "HAR", smear=True)
        self.assertAlmostEqual(one["predicted_variance"], float(game.forecasts(game.full_mask)[0]), places=12)


class Simulations(unittest.TestCase):
    def test_simulation_game(self):
        raw, corrected = SimGame(SimSpec(oracle_windows=5), 1), SimGame(SimSpec(oracle_windows=5, smear=True), 1)
        keep, _ = raw._keep_rows(raw.full)
        beta = raw.beta(raw.full)
        factor = manual_factor(raw.y[keep], raw.X[keep] @ beta)
        np.testing.assert_allclose(corrected.forecast_matrix(raw.full), raw.forecast_matrix(raw.full) * factor, rtol=1e-12)
        np.testing.assert_allclose(corrected.actual, raw.actual)       # same simulated world

    def test_oracle_game_changes_only_the_conversion(self):
        games = []
        for smear in (False, True):
            spec = OracleSpec(origins=(44,), continuations=4, smear=smear)
            path = OraclePath(spec, 7)
            games.append(OracleOrigin(path, 44))
        raw, corrected = games
        np.testing.assert_allclose(corrected.actual, raw.actual)
        self.assertFalse(np.allclose(corrected.util(raw.full), raw.util(raw.full)))


class RegimeGames(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()
        end = self.frame["target_date"].iloc[1000]
        self.raw = RegimeGame(self.frame, end, model="HAR")
        self.corrected = RegimeGame(self.frame, end, model="HAR", smear=True)

    def _forecast(self, game, mask):
        # invert QLIKE is unnecessary: rebuild the forecast from the same fitting helper
        from src.regime_game import _fit_predict
        keep = game.rows_for_mask(mask)
        return _fit_predict("HAR", game._x_train[keep], game._y_train[keep], game._x_test, smear=game.smear), keep

    def test_factor_is_specific_to_the_kept_bands(self):
        shifts = []
        for mask in (self.raw.full_mask, 0b0111):
            a, keep = self._forecast(self.raw, mask)
            b, _ = self._forecast(self.corrected, mask)
            x = np.column_stack([np.ones(keep.sum()), self.raw._x_train[keep]])
            y = self.raw._y_train[keep]
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            np.testing.assert_allclose(b - a, np.log(manual_factor(y, x @ beta)), rtol=1e-10)
            shifts.append((b - a)[0])
        self.assertNotAlmostEqual(shifts[0], shifts[1], places=6)

    def test_naive_fallback_is_not_corrected(self):
        np.testing.assert_allclose(self.corrected.daily_loss(0), self.raw.daily_loss(0))

    def test_test_outcomes_do_not_enter_the_forecast(self):
        altered = self.frame.copy()
        later = altered.target_date > self.raw.train["target_date"].max()
        altered.loc[later, "next_day_log_realized_variance"] += 1.0
        other = RegimeGame(altered, self.raw.train["target_date"].max(), model="HAR", smear=True)
        np.testing.assert_allclose(self._forecast(other, other.full_mask)[0],
                                   self._forecast(self.corrected, self.raw.full_mask)[0])

    def test_null_replicates_keep_the_conversion(self):
        clone = self.corrected.with_outcome(self.corrected._y_train, np.log(self.corrected._actual))
        self.assertTrue(clone.smear)
        np.testing.assert_allclose(clone.daily_loss(clone.full_mask), self.corrected.daily_loss(clone.full_mask))


class Selection(unittest.TestCase):
    def test_policies_are_built_and_scored_on_corrected_forecasts(self):
        fc = rule_forecasts(DATA.iloc[:1700], RULES, smearing=True)
        corrected = add_policies(use_corrected(fc), RULES, validation=100)
        for r in RULES:
            np.testing.assert_allclose(corrected[r], fc[f"{r}_smear"])
            np.testing.assert_allclose(corrected[f"{r}_raw"], fc[r])
        np.testing.assert_allclose(corrected["combination"], fc[[f"{r}_smear" for r in RULES]].mean(axis=1))
        t = 400
        names = list(RULES)
        trailing = corrected[[f"loss_{r}" for r in names]].to_numpy()[t - 100:t].mean(axis=0)
        self.assertEqual(corrected["selected"].iat[t], names[int(np.argmin(trailing))])

    def test_selection_simulation_shifts_only_the_intercept(self):
        from src.hssr_sim import fit_rule, har_features, simulate_path
        y = simulate_path(900, 0.0, 10_000, np.random.default_rng(0))
        feats = har_features(y)
        a, b = fit_rule(feats, y, 800, 250), fit_rule(feats, y, 800, 250, smear=True)
        np.testing.assert_allclose(a[1:], b[1:])
        rows = np.arange(21, 800)[-250:]
        x = np.column_stack([np.ones(len(rows)), feats[rows]])
        self.assertAlmostEqual(b[0] - a[0], np.log(manual_factor(y[rows + 1], x @ a)), places=12)


if __name__ == "__main__":
    unittest.main()
