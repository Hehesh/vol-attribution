"""Sample rules: no look-ahead, correct windows, past-only selection."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecasting import load_forecasting_data, prepare_supervised_forecasting_data
from src.models import fit_har_rv
from src.sample_rules import (FINAL_TEST_START, add_policies, eligible_slice, har_fit_predict, rule_forecasts,
                              sign_agreement, switching_rate)


def synthetic_data(n=700, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2004-01-05", periods=n)
    log_rv = np.empty(n)
    log_rv[0] = -9.5
    for t in range(1, n):
        log_rv[t] = -9.5 + 0.8 * (log_rv[t - 1] + 9.5) + rng.normal(0, 0.4)
    rv = np.exp(log_rv)
    s = pd.Series(rv)
    return pd.DataFrame({"date": dates, "realized_variance": rv, "log_rv_1": log_rv,
                         "log_rv_5": np.log(s.rolling(5).mean()), "log_rv_22": np.log(s.rolling(22).mean())})


SMALL = {"expanding": None, "roll50": 50, "roll100": 100}


class Windows(unittest.TestCase):
    def test_slices(self):
        self.assertEqual(eligible_slice(300, None), slice(0, 300))
        self.assertEqual(eligible_slice(300, 100), slice(200, 300))
        self.assertEqual(eligible_slice(80, 100), slice(0, 80))

    def test_har_matches_statsmodels(self):
        data = synthetic_data()
        rows = prepare_supervised_forecasting_data(data)
        cols = ["log_rv_1", "log_rv_5", "log_rv_22"]
        tr, new = rows.iloc[:300], rows.iloc[300:301]
        ours = har_fit_predict(tr[cols].to_numpy(), tr["next_day_log_realized_variance"].to_numpy(), new[cols].to_numpy())[0]
        ref = fit_har_rv(tr[cols], tr["next_day_log_realized_variance"].to_numpy(), new[cols])["next_day_log_realized_variance"]
        self.assertAlmostEqual(ours, ref, places=8)


class NoLookAhead(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_data()
        self.fc = rule_forecasts(self.data, SMALL)

    def test_forecasts_ignore_data_after_the_origin(self):
        cut = self.fc["origin_date"].iloc[40]
        changed = self.data.copy()
        later = changed["date"] > cut
        for col in ("realized_variance",):
            changed.loc[later, col] *= 25.0
        changed["log_rv_1"] = np.log(changed["realized_variance"])
        s = changed["realized_variance"]
        changed["log_rv_5"], changed["log_rv_22"] = np.log(s.rolling(5).mean()), np.log(s.rolling(22).mean())
        fc2 = rule_forecasts(changed, SMALL)
        a = self.fc[self.fc.origin_date <= cut].set_index("origin_date")
        b = fc2[fc2.origin_date <= cut].set_index("origin_date")
        # the origin day's own target (next day) may differ, but the forecast uses only data through the origin
        np.testing.assert_allclose(a[list(SMALL)].to_numpy(), b[list(SMALL)].to_numpy(), rtol=1e-9)

    def test_first_origin_has_enough_rows_for_every_rule(self):
        self.assertGreaterEqual(self.fc["n_eligible"].min(), 100)

    def test_end_date_keeps_the_final_period_out(self):
        fc = rule_forecasts(self.data, SMALL, end_date="2005-06-30")
        self.assertLessEqual(fc["target_date"].max(), pd.Timestamp("2005-06-30"))


class Policies(unittest.TestCase):
    def setUp(self):
        self.fc = add_policies(rule_forecasts(synthetic_data(), SMALL), SMALL, validation=60)

    def test_selector_uses_only_matured_losses(self):
        base = self.fc
        t = 100
        loss = base[[f"loss_{r}" for r in SMALL]].to_numpy()
        expected = list(SMALL)[int(np.argmin(loss[t - 60:t].mean(axis=0)))]
        self.assertEqual(base.at[t, "selected"], expected)
        # changing the loss at origin t (not yet matured at t) must not change the choice at t
        tampered = base.copy()
        tampered.loc[t, "actual"] *= 1000.0
        again = add_policies(tampered[["origin_date", "target_date", "actual", "n_eligible", *SMALL]], SMALL, validation=60)
        self.assertEqual(again.at[t, "selected"], expected)

    def test_no_selection_before_validation_history(self):
        self.assertTrue(self.fc["selected"].iloc[:60].isna().all())
        self.assertTrue(self.fc["adaptive"].iloc[:60].isna().all())
        self.assertTrue(self.fc["adaptive"].iloc[60:].notna().all())

    def test_combination_is_the_mean_of_rule_forecasts(self):
        np.testing.assert_allclose(self.fc["combination"], self.fc[list(SMALL)].mean(axis=1))

    def test_switching_rate_bounds(self):
        self.assertTrue(0.0 <= switching_rate(self.fc["selected"]) <= 1.0)
        self.assertEqual(switching_rate(pd.Series(["a"] * 10)), 0.0)


class SignAgreement(unittest.TestCase):
    def test_perfectly_persistent_differential_agrees(self):
        out = sign_agreement(np.concatenate([np.ones(300), -np.ones(300)]), 100, 100, 100)
        self.assertEqual(out["agreement"], 1.0 - 1 / out["blocks"])      # one sign flip across the boundary

    def test_iid_noise_is_near_chance(self):
        rng = np.random.default_rng(0)
        out = sign_agreement(rng.normal(size=60000), 50, 50, 100)
        self.assertAlmostEqual(out["agreement"], 0.5, delta=0.05)


@unittest.skipUnless((REPO_ROOT / "data/processed/daily_volatility_dataset.csv").exists(), "dataset not present")
class RealData(unittest.TestCase):
    def test_dev_run_never_touches_the_final_period(self):
        fc = rule_forecasts(load_forecasting_data(), end_date=FINAL_TEST_START - pd.Timedelta(days=1))
        self.assertLess(fc["target_date"].max(), FINAL_TEST_START)
        self.assertGreater(len(fc), 1500)


if __name__ == "__main__":
    unittest.main()


class ConservativeAndDM(unittest.TestCase):
    def setUp(self):
        from src.sample_rules import add_conservative, dm_test
        self.add_conservative, self.dm_test = add_conservative, dm_test
        self.fc = add_policies(rule_forecasts(synthetic_data(), SMALL), SMALL, validation=60)

    def test_tau_infinite_always_picks_the_default(self):
        out = self.add_conservative(self.fc, SMALL, 60, tau=1e9)
        self.assertTrue((out["selected_cons"].dropna() == "expanding").all())

    def test_tau_negative_infinite_matches_the_plain_selector(self):
        out = self.add_conservative(self.fc, SMALL, 60, tau=-1e9)
        both = out.dropna(subset=["selected_cons"])
        self.assertTrue((both["selected_cons"] == both["selected"]).all())

    def test_conservative_ignores_unmatured_losses(self):
        out = self.add_conservative(self.fc, SMALL, 60, tau=1.0)
        t = 100
        tampered = self.fc.copy(); tampered.loc[t, "loss_expanding"] = 1e6
        again = self.add_conservative(tampered, SMALL, 60, tau=1.0)
        self.assertEqual(again.at[t, "selected_cons"], out.at[t, "selected_cons"])

    def test_dm_rejects_for_a_clear_mean_and_not_for_noise(self):
        rng = np.random.default_rng(0)
        self.assertLess(self.dm_test(rng.normal(0.5, 1.0, 1000))[1], 1e-6)
        pvals = [self.dm_test(rng.normal(0, 1.0, 400))[1] for _ in range(400)]
        self.assertAlmostEqual(np.mean(np.array(pvals) < 0.05), 0.05, delta=0.04)
