"""Weekly rows, total variance, leakage rules and the weekly block game, on synthetic and built data."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.weekly import (daily_variance_components, exchange_sessions, har_dataset, sample_rows, week_end_sessions,
                             weekly_rows)
from src.exp import WeeklyMultiWindowGame, collect_origin
from src.sample_rules import rule_forecasts
from src.utility import WeeklyBlockGame, har_ols


def synthetic_daily(start="2011-01-03", end="2015-12-31", seed=0):
    sessions = exchange_sessions(start, end)
    sessions = sessions[sessions <= pd.Timestamp(end)]
    rng = np.random.default_rng(seed)
    log_v = np.empty(len(sessions))
    log_v[0] = -9.5
    for t in range(1, len(sessions)):
        log_v[t] = -9.5 * 0.1 + 0.9 * log_v[t - 1] + 0.4 * rng.standard_normal()
    components = pd.DataFrame({"date": sessions, "total_variance": np.exp(log_v), "daily_return": 0.0})
    return har_dataset(components, "total")


def synthetic_implied(daily, seed=1):
    rng = np.random.default_rng(seed)
    vol = np.sqrt(daily["realized_variance"].to_numpy() * 252) * np.exp(0.1 * rng.standard_normal(len(daily)))
    frame = pd.DataFrame({"vix9d": vol, "iv7": vol * 0.9, "iv14": vol * 0.92, "vix": 100 * vol}, index=pd.DatetimeIndex(daily["date"]))
    frame.iloc[::17, 1] = np.nan
    return frame


def built():
    daily = synthetic_daily()
    rows = weekly_rows(daily, synthetic_implied(daily), "2015-12-31")
    return daily, sample_rows(rows, "S7", "2011-01-04", "2011-01-01")


class Variance(unittest.TestCase):
    def test_overnight_identity_and_gap(self):
        sessions = exchange_sessions("2015-03-02", "2015-03-06")[:5]
        bars = []
        for i, day in enumerate(sessions):
            if i == 3:
                continue                                   # a missing session
            for k, (o, c) in enumerate(((100 + i, 101 + i), (101 + i, 100.5 + i))):
                bars.append({"datetime": day + pd.Timedelta(hours=9.5 + k / 12), "Open": o, "Close": c})
        out = daily_variance_components(pd.DataFrame(bars), sessions[0], sessions[-1]).set_index("date")
        self.assertAlmostEqual(out.overnight_return.iloc[1], np.log(101 / 100.5))
        self.assertAlmostEqual(out.total_variance.iloc[1], out.session_variance.iloc[1] + out.overnight_return.iloc[1] ** 2)
        self.assertTrue(np.isnan(out.total_variance.loc[sessions[4]]), "no overnight return across a missing session")

    def test_week_ends_follow_the_exchange_calendar(self):
        ends = week_end_sessions("2021-03-22", "2021-04-09")
        self.assertEqual(list(ends.strftime("%F")), ["2021-03-26", "2021-04-01", "2021-04-09"])   # Good Friday


class Rows(unittest.TestCase):
    def setUp(self):
        self.daily, self.rows = built()

    def test_target_is_the_next_calendar_week_mean(self):
        for _, row in self.rows.sample(25, random_state=0).iterrows():
            a, b = int(row.target_start_position), int(row.target_position)
            self.assertEqual(a, int(row.feature_position) + 1)
            self.assertEqual(self.daily.date[a].to_period("W-FRI"), self.daily.date[b].to_period("W-FRI"))
            self.assertNotEqual(self.daily.date[a - 1].to_period("W-FRI"), self.daily.date[a].to_period("W-FRI"))
            self.assertEqual(b - a + 1, row.n_target_sessions)
            self.assertAlmostEqual(row.next_day_realized_variance, self.daily.realized_variance[a:b + 1].mean())

    def test_holiday_week_has_four_target_sessions(self):
        row = self.rows[self.rows.feature_date == pd.Timestamp("2015-08-28")]
        self.assertEqual(int(row.n_target_sessions.iloc[0]), 5)
        row = self.rows[self.rows.feature_date == pd.Timestamp("2015-09-04")]         # Labor Day week follows
        self.assertEqual(int(row.n_target_sessions.iloc[0]), 4)

    def test_missing_signals_are_not_filled(self):
        self.assertFalse(self.rows[["log_vix9d", "log_iv7"]].isna().any().any())

    def test_training_never_uses_targets_after_the_origin(self):
        base = rule_forecasts(rows=self.rows, rules={"expanding": None, "roll52": 52})
        cut = base.origin_date.iloc[40]
        later = self.rows.copy()
        future = later.target_date > cut
        later.loc[future, "next_day_log_realized_variance"] += 5.0
        changed = rule_forecasts(rows=later, rules={"expanding": None, "roll52": 52})
        same = base.origin_date <= cut
        np.testing.assert_array_equal(base.loc[same, ["expanding", "roll52"]], changed.loc[same, ["expanding", "roll52"]])
        self.assertFalse(np.allclose(base.loc[~same, "expanding"], changed.loc[~same, "expanding"]))

    def test_expanding_only_menu_and_smearing(self):
        fc = rule_forecasts(rows=self.rows, rules={"expanding": None}, min_rows=30, smearing=True)
        self.assertEqual(fc.n_eligible.min(), 30)
        self.assertTrue((fc["expanding_smear"] > fc["expanding"]).all())   # mean exp(residual) exceeds one

    def test_samples_share_rows_after_the_start(self):
        rows = weekly_rows(self.daily, synthetic_implied(self.daily), "2015-12-31")
        long = sample_rows(rows, "L", "2013-01-01", "2011-01-01")
        short = sample_rows(rows, "S7", "2013-01-01", "2011-01-01")
        after = long[long.feature_date >= "2013-01-01"].reset_index(drop=True)
        pd.testing.assert_frame_equal(after, short)
        self.assertEqual(int((long.feature_date < "2013-01-01").sum()), int((rows.feature_date < "2013-01-01").sum()))


class BlockGameRules(unittest.TestCase):
    def setUp(self):
        self.daily, self.rows = built()
        self.origin = self.rows.feature_date.iloc[150]
        self.game = WeeklyBlockGame(self.daily, self.rows, self.origin, "HAR", horizon=4)

    def test_blocks_are_whole_weeks_outside_the_context(self):
        origin = int(self.rows.feature_position.iloc[150])
        for _, b in self.game.blocks.iterrows():
            span = self.daily.date[int(b.block_start_position):int(b.block_end_position) + 1]
            self.assertEqual(span.dt.to_period("W-FRI").nunique(), 4)
        weeks = (self.daily.date[origin].to_period("W-FRI") - self.daily.date[int(self.game.blocks.block_end_position.iloc[-1])].to_period("W-FRI")).n
        self.assertGreaterEqual(weeks, 52)
        self.assertLess(weeks, 56)

    def test_deletion_removes_exactly_the_overlapping_rows(self):
        j = 5
        b = self.game.blocks.iloc[j]
        train = self.rows[self.rows.target_position <= self.rows.feature_position.iloc[150]]
        keep = ~((train.input_start_position <= b.block_end_position) & (train.target_position >= b.block_start_position))
        beta = har_ols(train.loc[keep, ["log_rv_1", "log_rv_5", "log_rv_22"]], train.loc[keep, "next_day_log_realized_variance"])
        window = self.rows.iloc[150:154]
        expected = np.exp(beta[0] + window[["log_rv_1", "log_rv_5", "log_rv_22"]].to_numpy() @ beta[1:])
        np.testing.assert_allclose(self.game.forecasts(self.game.full_mask & ~(1 << j)), expected)
        self.assertIn(int((~keep).sum()), range(6, 11))

    def test_nothing_after_the_origin_is_used_in_training(self):
        self.assertLessEqual(self.game.training.target_position.max(), self.rows.feature_position.iloc[150])
        self.assertEqual(self.game.window_rows.feature_date.iloc[0], self.origin)

    def test_information_sets_share_blocks_and_origins(self):
        other = WeeklyBlockGame(self.daily, self.rows, self.origin, "HAR", columns=["log_rv_1", "log_rv_5", "log_rv_22", "log_iv7"])
        pd.testing.assert_frame_equal(other.blocks, self.game.blocks)
        self.assertFalse(np.allclose(other.forecasts(other.full_mask), self.game.forecasts(self.game.full_mask)))

    def test_collection_stores_positions(self):
        def factory(**kw):
            return WeeklyMultiWindowGame(self.daily, self.rows, self.origin, "HAR", windows=4, window_len=4, **kw)
        out = collect_origin(self.daily, self.origin, "HAR", seed=1, P=2, test_n=3, curve_R=2, curve_sizes=3, factory=factory)
        self.assertEqual(out["window_pos"].shape, (4, 2))
        self.assertEqual(out["window_pos"][0, 0], self.rows.target_start_position.iloc[150])
        self.assertEqual(out["window_pos"][3, 1], self.rows.target_position.iloc[165])
        self.assertEqual(len(out["block_start"]), out["K"])
        self.assertEqual(out["full"].shape, (4,))
        shapley = out["perm_marg_A"].mean(axis=0)
        np.testing.assert_allclose(shapley.sum(axis=0), out["full"] - out["empty"])


if __name__ == "__main__":
    unittest.main()
