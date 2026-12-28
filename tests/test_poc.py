"""Research correctness checks, using only unittest and small synthetic data."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.attribution import block_attribution, historical_blocks, summarize_attribution
from src.forecasting import (delete_overlapping_examples, expanding_forecasts, forecast_origin,
                             load_forecasting_data, losses, prepare_supervised_forecasting_data)
from src.models import fit_garch11, fit_har_rv, garch11_variance
from src.simulation import fixed_parameter_check, simulate_garch


class ProofOfConceptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = simulate_garch(n=300)
        cls.pairs = prepare_supervised_forecasting_data(cls.data)

    def test_next_day_alignment_and_lookback(self):
        row = self.pairs.loc[self.pairs.target_position == 100].iloc[0]
        self.assertEqual(row.feature_date, self.data.iloc[99].date)
        self.assertEqual(row.input_start_date, self.data.iloc[78].date)
        self.assertEqual(row.next_day_log_realized_variance, np.log(self.data.iloc[100].realized_variance))
        forecast = forecast_origin(self.data, self.pairs, 100, "HAR")
        self.assertEqual(forecast["training_rows"], int((self.pairs.target_position <= 99).sum()))

    def test_future_observations_do_not_change_forecasts(self):
        changed = self.data.copy()
        for column in ("realized_variance", "daily_return", "log_rv_1", "log_rv_5", "log_rv_22"):
            changed.loc[200:, column] *= 2
        changed_pairs = prepare_supervised_forecasting_data(changed)
        for model in ("HAR", "GARCH", "XGBoost"):
            before = forecast_origin(self.data, self.pairs, 200, model)
            after = forecast_origin(changed, changed_pairs, 200, model)
            self.assertEqual(before["predicted_variance"], after["predicted_variance"])

    def test_overlap_deletion_preserves_original_pairs(self):
        training = self.pairs.loc[self.pairs.target_position <= 199]
        kept = delete_overlapping_examples(training, 66, 87)
        expected = training.loc[(training.target_position < 66) | (training.input_start_position > 87)]
        pd.testing.assert_frame_equal(kept, expected)
        self.assertEqual(len(training) - len(kept), 44)
        self.assertTrue((kept.target_position - kept.feature_position == 1).all())
        self.assertTrue((kept.feature_position - kept.input_start_position == 21).all())
        self.assertFalse(kept.index.to_series().diff().dropna().eq(1).all())

    def test_har_fits_explicit_targets_after_deletion(self):
        training = delete_overlapping_examples(self.pairs.loc[self.pairs.target_position < 200], 66, 87)
        columns = ["log_rv_1", "log_rv_5", "log_rv_22"]
        prediction = self.data.iloc[[199]][columns]
        fitted = fit_har_rv(training[columns], training.next_day_log_realized_variance, prediction)
        X = np.column_stack([np.ones(len(training)), training[columns]])
        coefficients = np.linalg.lstsq(X, training.next_day_log_realized_variance, rcond=None)[0]
        expected = np.r_[1, prediction.iloc[0].to_numpy()] @ coefficients
        self.assertAlmostEqual(fitted["next_day_log_realized_variance"], expected, places=10)

    def test_garch_gap_recursion_and_deleted_return_independence(self):
        returns = np.array([0.01, -0.02, np.nan, np.nan, 0.03, 0.01])
        observed = np.isfinite(returns)
        omega, alpha, beta = 0.000002, 0.08, 0.90
        _, h = garch11_variance([omega, alpha, beta], returns, 0, observed)
        expected = [omega / (1 - alpha - beta)]
        for i in range(len(returns) - 1):
            expected.append(omega + (alpha + beta) * expected[-1] if not observed[i]
                            else omega + alpha * returns[i] ** 2 + beta * expected[-1])
        np.testing.assert_allclose(h, expected, rtol=0, atol=1e-18)
        training = self.data.daily_return.iloc[:200].to_numpy().copy()
        mask = np.ones(len(training), dtype=bool)
        mask[66:88] = False
        fit = fit_garch11(training, mask)
        training[66:88] = np.nan
        changed = fit_garch11(training, mask)
        self.assertEqual(fit["next_day_variance"], changed["next_day_variance"])
        self.assertAlmostEqual(fit["mu"], float(np.mean(training[mask])), places=15)

    def test_garch_percent_conversion_and_stationarity(self):
        fit = fit_garch11(self.data.daily_return)
        self.assertGreater(fit["omega"], 0)
        self.assertLess(fit["alpha"] + fit["beta"], 1)
        _, h = garch11_variance([fit[k] for k in ("omega", "alpha", "beta")], self.data.daily_return, fit["mu"])
        np.testing.assert_allclose(fit["conditional_variance"], h, rtol=1e-12)
        expected = fit["omega"] + fit["alpha"] * (self.data.daily_return.iloc[-1] - fit["mu"]) ** 2 + fit["beta"] * h[-1]
        self.assertAlmostEqual(fit["next_day_variance"], expected, places=15)

    def test_losses_and_zero_normalized_attribution(self):
        q, mse = losses(np.array([2., 1.]), np.array([1., 1.]))
        np.testing.assert_allclose(q, [1 - np.log(2), 0])
        np.testing.assert_allclose(mse, [np.log(2) ** 2, 0])
        with self.assertRaises(ValueError):
            losses(1, 0)
        zero = pd.DataFrame({"model": ["HAR"] * 3, "target_date": ["2020-01-03"] * 3,
                             "attribution_qlike": [0.] * 3, "age_trading_days": [10, 20, 30],
                             "state_distance": [1, 2, 3], "refit_seconds": [0.] * 3})
        summary, _ = summarize_attribution(zero)
        self.assertTrue(np.isnan(summary.iloc[0].weighted_age_trading_days))
        self.assertTrue(np.isnan(summary.iloc[0].concentration))

    def test_shared_block_grid_loss_sign_and_repeatability(self):
        date = self.data.iloc[200].date
        blocks = historical_blocks(self.data, 200)
        self.assertTrue((blocks.block_end_position < 178).all())
        self.assertTrue((blocks.block_end_position - blocks.block_start_position == 21).all())
        with contextlib.redirect_stdout(io.StringIO()):
            first, parameters = block_attribution(self.data, [date], max_blocks=3)
            repeated, repeated_parameters = block_attribution(self.data, [date], max_blocks=3)
        pd.testing.assert_frame_equal(first.drop(columns=["refit_seconds", "baseline_fit_seconds"]),
                                      repeated.drop(columns=["refit_seconds", "baseline_fit_seconds"]))
        pd.testing.assert_frame_equal(parameters, repeated_parameters)
        self.assertTrue((first.groupby("block_id").model.nunique() == 3).all())
        np.testing.assert_allclose(first.attribution_qlike, first.deleted_qlike - first.baseline_qlike)
        q_base, mse_base = losses(first.actual_variance, first.baseline_variance)
        q_deleted, mse_deleted = losses(first.actual_variance, first.deleted_variance)
        np.testing.assert_allclose(first.attribution_qlike, q_deleted - q_base)
        np.testing.assert_allclose(first.attribution_log_variance_mse, mse_deleted - mse_base)
        with contextlib.redirect_stdout(io.StringIO()):
            forecasts = expanding_forecasts(self.data, self.data.iloc[200].date, self.data.iloc[201].date)
        self.assertTrue((forecasts.groupby("target_date").model.nunique() == 3).all())
        self.assertTrue((first.retained_training_rows < first.baseline_training_rows).all())

    def test_calendar_gap_is_not_compressed_or_filled(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "daily.csv"
            pd.DataFrame({"date": ["2020-01-02", "2020-01-06"],
                          "realized_variance": [0.0001, 0.0002], "daily_return": [0.01, 0.02]}).to_csv(path, index=False)
            data = load_forecasting_data(path)
            self.assertEqual(list(data.date.dt.strftime("%Y-%m-%d")), ["2020-01-02", "2020-01-03", "2020-01-06"])
            self.assertTrue(np.isnan(data.iloc[1].realized_variance))
            self.assertTrue(np.isnan(data.iloc[1].daily_return))

    def test_known_process_analytic_state_response(self):
        check = fixed_parameter_check(self.data)
        np.testing.assert_allclose(check.measured_variance_change, check.analytic_variance_change, rtol=1e-6, atol=1e-16)
        self.assertTrue((check.analytic_variance_change.diff().dropna() < 0).all())
        pd.testing.assert_frame_equal(self.data, simulate_garch(n=300))


if __name__ == "__main__":
    unittest.main()
