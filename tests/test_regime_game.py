"""Regime-trimming game: leakage rules, row selection, size-matched controls, efficiency."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecasting import load_forecasting_data
from src.games import exact_banzhaf, exact_shapley, loo_values
from src.models import fit_har_rv
from src.regime_game import RegimeGame, build_regime_frame, load_vix

VIX_PATH = REPO_ROOT / "data/raw/VIX_History.csv"


def synthetic_frame(n=1600, seed=0, planted=True):
    """Rows whose intercept shifts in the top VIX band (planted regime effect)."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(-9.0, 1.0, n)
    vix = np.clip(15 + 6 * (x1 + 9) + rng.normal(0, 3, n), 9, None)
    x5, x22 = x1 + rng.normal(0, 0.3, n), x1 + rng.normal(0, 0.5, n)
    shift = np.where(vix > np.percentile(vix, 90), 1.5, 0.0) if planted else 0.0
    y = -1.0 + 0.8 * x1 + 0.1 * x5 + shift + rng.normal(0, 0.4, n)
    dates = pd.bdate_range("2005-01-03", periods=n + 1)
    return pd.DataFrame({"feature_date": dates[:-1], "target_date": dates[1:], "log_rv_1": x1, "log_rv_5": x5,
                         "log_rv_22": x22, "next_day_log_realized_variance": y,
                         "next_day_realized_variance": np.exp(y), "vix": vix})


class RowSelectionAndLeakage(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()
        self.game = RegimeGame(self.frame, self.frame["target_date"].iloc[1000], model="HAR")

    def test_cutpoints_use_training_rows_only(self):
        altered = self.frame.copy()
        altered.loc[altered.target_date > self.game.train["target_date"].max(), "vix"] *= 10
        other = RegimeGame(altered, self.game.train["target_date"].max(), model="HAR")
        np.testing.assert_allclose(other.cuts, self.game.cuts)

    def test_train_and_test_split_on_target_date(self):
        end = self.game.train["target_date"].max()
        self.assertTrue((self.game.train["target_date"] <= end).all())
        self.assertTrue((self.game.test["target_date"] > end).all())

    def test_rows_for_mask_selects_exactly_the_bands(self):
        self.assertEqual(self.game.rows_for_mask(self.game.full_mask).sum(), len(self.game.train))
        self.assertEqual(self.game.rows_for_mask(0).sum(), 0)
        top = self.game.rows_for_mask(1 << 3)
        self.assertTrue((self.game.train_band[top] == 3).all())
        self.assertEqual(top.sum(), (self.game.train_band == 3).sum())

    def test_bands_partition_training_rows(self):
        total = sum(self.game.rows_for_mask(1 << b).sum() for b in range(self.game.n_players))
        self.assertEqual(total, len(self.game.train))

    def test_vix_is_attached_by_feature_date_not_target_date(self):
        dates = pd.bdate_range("2010-01-04", periods=120)
        rng = np.random.default_rng(1)
        rv = np.exp(rng.normal(-9.5, 0.4, len(dates)))
        data = pd.DataFrame({"date": dates, "realized_variance": rv, "log_rv_1": np.log(rv)})
        data["log_rv_5"] = np.log(pd.Series(rv).rolling(5).mean())
        data["log_rv_22"] = np.log(pd.Series(rv).rolling(22).mean())
        vix = pd.Series(np.linspace(10, 30, len(dates)), index=dates)
        frame = build_regime_frame(data, vix)
        np.testing.assert_allclose(frame["vix"].to_numpy(), vix.loc[frame["feature_date"]].to_numpy())
        changed = vix.copy()
        changed.loc[frame["target_date"]] += 100.0       # perturb the target-date VIX only on target dates
        changed.loc[frame["feature_date"]] = vix.loc[frame["feature_date"]]
        np.testing.assert_allclose(build_regime_frame(data, changed)["vix"].to_numpy(), frame["vix"].to_numpy())


class ModelsAndGames(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()
        self.game = RegimeGame(self.frame, self.frame["target_date"].iloc[1000], model="HAR")

    def test_har_least_squares_matches_statsmodels(self):
        from src.regime_game import _fit_predict
        cols = ["log_rv_1", "log_rv_5", "log_rv_22"]
        train, test = self.frame.iloc[:900], self.frame.iloc[900:950]
        ours = _fit_predict("HAR", train[cols].to_numpy(), train["next_day_log_realized_variance"].to_numpy(), test[cols].to_numpy())
        ref = fit_har_rv(train[cols], train["next_day_log_realized_variance"].to_numpy(), test[cols])["model"]
        import statsmodels.api as sm
        np.testing.assert_allclose(ours, ref.predict(sm.add_constant(test[cols], has_constant="add")), atol=1e-8)

    def test_empty_coalition_uses_naive_forecast_and_is_flagged(self):
        v = self.game.value_fn()
        v(0)
        self.assertIn(0, self.game.fallbacks)
        naive = self.game._naive
        self.assertTrue(np.isfinite(naive).all())

    def test_shapley_is_efficient_and_loo_is_not_required_to_be(self):
        v = self.game.value_fn()
        shap = exact_shapley(v, self.game.n_players)
        self.assertAlmostEqual(shap.sum(), v(self.game.full_mask) - v(0), places=9)
        self.assertEqual(len(loo_values(v, self.game.n_players)), 4)
        self.assertEqual(len(exact_banzhaf(v, self.game.n_players)), 4)

    def test_value_is_cached_so_each_coalition_is_fitted_once(self):
        v = self.game.value_fn()
        exact_shapley(v, self.game.n_players)
        self.assertEqual(len(self.game._cache), 1 << self.game.n_players)

    def test_size_matched_draws_delete_exactly_n_rows(self):
        kept = []
        original = self.game.daily_loss_rows
        self.game.daily_loss_rows = lambda keep, key=None, seed=0: (kept.append(int(keep.sum())), original(keep, key, seed))[1]
        out = self.game.size_matched_losses(137, draws=5, seed=3)
        self.assertEqual(out.shape, (5, len(self.game.test)))
        self.assertEqual(set(kept), {len(self.game.train) - 137})


class PlantedRegime(unittest.TestCase):
    def test_removing_the_planted_band_hurts_that_band_and_is_labelled_important(self):
        frame = synthetic_frame(planted=True)
        game = RegimeGame(frame, frame["target_date"].iloc[1000], model="HAR")
        table = game.effect_table(draws=40, seed=0, boot_draws=300)
        row = table[(table.removed == "above p90") & (table.test_stratum == "above p90")].iloc[0]
        self.assertGreater(row.effect, 0)
        self.assertTrue(row.important)

    def test_null_false_positive_rate_is_bounded(self):
        """Under a null DGP the label is NOT calibrated to 5%: removing a VIX band also removes a range of the
        features, which a size-matched random deletion does not mimic (measured: about 7.5% overall, up to 20% in
        some cells over 30 seeds). This guards against gross breakage only; calibration is checked separately."""
        flagged = cells = 0
        for seed in range(12):
            frame = synthetic_frame(planted=False, seed=100 + seed)
            game = RegimeGame(frame, frame["target_date"].iloc[1000], model="HAR")
            table = game.effect_table(draws=40, seed=seed, boot_draws=300)
            flagged, cells = flagged + int(table.important.sum()), cells + len(table)
        self.assertLess(flagged / cells, 0.15)


@unittest.skipUnless(VIX_PATH.exists(), "VIX file not present")
class RealData(unittest.TestCase):
    def test_spy_split_and_cutpoints(self):
        data = load_forecasting_data()
        frame = build_regime_frame(data, load_vix(VIX_PATH))
        game = RegimeGame(frame, "2016-12-31", model="HAR")
        self.assertTrue((np.diff(game.cuts) > 0).all())
        self.assertTrue(1200 < len(game.test) < 1400)
        self.assertEqual(game.test["target_date"].min().year, 2017)
        self.assertTrue(game.train["target_date"].max() <= pd.Timestamp("2016-12-31"))


if __name__ == "__main__":
    unittest.main()
