"""ATM implied volatility from synthetic chains: pricing identities, quote rules and bucket averaging."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.options import atm_iv_for_expiry, atm_iv_table, black76, bucket_iv, implied_vol


def chain(vol=0.2, forward=200.3, dte=7, half_spread=0.005, strikes=np.arange(190.0, 211.0)):
    years = dte / 365
    call, put = black76(forward, strikes, years, vol, True), black76(forward, strikes, years, vol, False)
    spread_c, spread_p = np.minimum(half_spread, 0.1 * call), np.minimum(half_spread, 0.1 * put)
    return pd.DataFrame({"strike": strikes, "c_bid": call - spread_c, "c_ask": call + spread_c,
                         "p_bid": put - spread_p, "p_ask": put + spread_p})


def solve(frame, dte=7, spot=200.0, **kw):
    return atm_iv_for_expiry(frame.strike, frame.c_bid, frame.c_ask, frame.p_bid, frame.p_ask, dte, spot, **kw)


class Pricing(unittest.TestCase):
    def test_put_call_parity(self):
        k = np.array([180.0, 200.0, 220.0])
        np.testing.assert_allclose(black76(201.0, k, 0.02, 0.3, True) - black76(201.0, k, 0.02, 0.3, False), 201.0 - k, atol=1e-10)

    def test_implied_vol_round_trip(self):
        for vol in (0.05, 0.2, 1.5):
            for is_call, strike in ((True, 101.0), (False, 99.0)):
                price = black76(100.0, strike, 9 / 365, vol, is_call)
                self.assertAlmostEqual(implied_vol(price, 100.0, strike, 9 / 365, is_call), vol, places=6)

    def test_price_outside_bounds_has_no_vol(self):
        self.assertTrue(np.isnan(implied_vol(0.0, 100.0, 101.0, 0.02, True)))
        self.assertTrue(np.isnan(implied_vol(150.0, 100.0, 101.0, 0.02, True)))


class Expiry(unittest.TestCase):
    def test_recovers_forward_and_vol(self):
        res = solve(chain())
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["forward"], 200.3, places=6)
        self.assertAlmostEqual(res["iv"], 0.2, places=5)

    def test_one_very_wide_quote_is_ignored(self):
        frame = chain()
        i = int(np.flatnonzero(frame.strike == 200.0)[0])
        frame.loc[i, ["p_bid", "p_ask"]] = [0.05, 8.0]
        res = solve(frame)
        self.assertAlmostEqual(res["forward"], 200.3, places=6)
        self.assertAlmostEqual(res["iv"], 0.2, places=4)

    def test_one_biased_parity_pair_cannot_move_the_forward(self):
        frame = chain()
        i = int(np.flatnonzero(frame.strike == 200.0)[0])
        frame.loc[i, ["c_bid", "c_ask"]] += 0.4
        self.assertAlmostEqual(solve(frame)["forward"], 200.3, places=6)

    def test_locked_and_zero_bid_quotes_are_unusable(self):
        frame = chain()
        frame["c_ask"] = frame["c_bid"]
        self.assertEqual(solve(frame)["status"], "no_parity_pair")
        frame = chain()
        frame.loc[frame.strike > 200.3, "c_bid"] = 0.0
        self.assertEqual(solve(frame)["status"], "one_sided")

    def test_far_strikes_are_not_used(self):
        frame = chain(strikes=np.array([150.0, 160.0, 240.0]))
        self.assertTrue(np.isnan(solve(frame)["iv"]))


class Buckets(unittest.TestCase):
    def test_bucket_is_mean_variance_of_its_expiries(self):
        table = pd.DataFrame({"date": pd.Timestamp("2015-06-05"), "dte": [5, 7, 9, 14, 7],
                              "iv": [0.1, 0.2, 0.3, 0.4, np.nan], "status": ["ok"] * 4 + ["one_sided"]})
        out = bucket_iv(table, {"iv7": (5, 9), "iv14": (12, 16)}).iloc[0]
        self.assertAlmostEqual(out["iv7"], np.sqrt((0.01 + 0.04 + 0.09) / 3))
        self.assertEqual(out["iv7_expiries"], 3)
        self.assertAlmostEqual(out["iv14"], 0.4)

    def test_table_keeps_only_bucket_expiries(self):
        frames = []
        for dte in (3, 7, 11, 14):
            frames.append(chain(dte=dte).assign(date=pd.Timestamp("2015-06-05"), expiry=pd.Timestamp("2015-06-05") + pd.Timedelta(days=dte),
                                                dte=dte, spot=200.0, c_iv_vendor=0.2, p_iv_vendor=0.2))
        table = atm_iv_table(pd.concat(frames), {"iv7": (5, 9), "iv14": (12, 16)})
        self.assertEqual(sorted(table.dte), [7, 14])
        np.testing.assert_allclose(table.iv, 0.2, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
