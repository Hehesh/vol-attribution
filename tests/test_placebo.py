"""Placebo predictor: training-only, same rows and capacity, and the main run's permutations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_exp import weekly_origins
from scripts.run_placebo_blocks import placebo_rows, values
from src.arms import WEEKLY, columns_for, load_daily, load_weekly
from src.exp import WeeklyMultiWindowGame, collect_origin
from src.exp_analysis import shapley
from src.models import HAR_RV_COLUMNS
from src.placebo import Placebo

DATA, ROWS = load_daily("total"), load_weekly("S7", "total")
FIT = ROWS[ROWS["target_date"] <= pd.Timestamp(WEEKLY["train_end"])]


class Construction(unittest.TestCase):
    def test_projection_and_pool_ignore_rows_outside_the_fit(self):
        altered = ROWS.copy()
        altered.loc[altered.target_date > pd.Timestamp(WEEKLY["train_end"]), "log_iv7"] += 5.0
        a = Placebo(FIT, "log_iv7")
        b = Placebo(altered[altered.target_date <= pd.Timestamp(WEEKLY["train_end"])], "log_iv7")
        np.testing.assert_allclose(a.coef, b.coef)
        np.testing.assert_allclose(a.draw(ROWS, np.random.default_rng(1)), b.draw(altered, np.random.default_rng(1)))

    def test_future_signal_values_never_appear(self):
        placebo = Placebo(FIT, "log_iv7")
        drawn = placebo.draw(ROWS, np.random.default_rng(2))
        x = np.column_stack([np.ones(len(ROWS)), ROWS[HAR_RV_COLUMNS]])
        residual = drawn - x @ placebo.coef
        distance = np.abs(residual[:, None] - placebo.residual[None, :]).min(axis=1)
        self.assertLess(distance.max(), 1e-12)

    def test_residual_series_is_persistent_and_reproducible(self):
        placebo = Placebo(FIT, "log_iv7", block=20)
        a, b = (placebo.residual_series(4000, np.random.default_rng(3)) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        pairs = {(placebo.residual[i], placebo.residual[(i + 1) % len(placebo.residual)])
                 for i in range(len(placebo.residual))}
        share = np.mean([(a[t], a[t + 1]) in pairs for t in range(len(a) - 1)])
        self.assertGreater(share, 0.9)                     # consecutive values mostly stay consecutive


class BlockRun(unittest.TestCase):
    def setUp(self):
        self.dates = weekly_origins(ROWS, WEEKLY["attribution_start"], WEEKLY["block_weeks"], 4, 4)

    def test_same_rows_players_and_permutations_as_the_main_run(self):
        date, perms, seed = self.dates[0], 3, 5000
        def factory(**kw):
            return WeeklyMultiWindowGame(DATA, ROWS, date, "HAR", windows=4, window_len=4, columns=columns_for("iv7"),
                                         block_weeks=4, context_weeks=52, **kw)
        main = collect_origin(DATA, date, "HAR", seed=seed, P=perms, test_n=2, curve_R=2, curves=False,
                              factory=factory, smear=True)
        _, loo, a, b = values(DATA, ROWS, date, "iv7", perms, seed)          # the real signal through the placebo path
        np.testing.assert_allclose(loo, main["loo"][:, 0])
        np.testing.assert_allclose(a, shapley(main, 0, "A"))
        np.testing.assert_allclose(b, shapley(main, 0, "B"))

    def test_block_placebo_uses_only_rows_matured_by_the_origin(self):
        date = self.dates[10]
        position = int(ROWS.loc[ROWS.feature_date == date, "feature_position"].iat[0])
        altered = ROWS.copy()
        altered.loc[altered.target_position > position, "log_vix9d"] -= 3.0
        a = placebo_rows(ROWS, date, "vix9d", np.random.default_rng(4))
        b = placebo_rows(altered, date, "vix9d", np.random.default_rng(4))
        np.testing.assert_allclose(a["log_vix9d"], b["log_vix9d"])
        self.assertEqual(list(a.columns), list(ROWS.columns))
        self.assertEqual(len(a), len(ROWS))


if __name__ == "__main__":
    unittest.main()
