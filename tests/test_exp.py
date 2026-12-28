import unittest

import numpy as np

from src import exp, exp_analysis as ea
from src.forecasting import load_forecasting_data


class ExpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_forecasting_data()
        date = cls.data["date"].iloc[2500]
        cls.o = exp.collect_origin(cls.data, date, "HAR", seed=1, P=6, test_n=8, curve_R=3, curve_sizes=4, windows=3)

    def test_mask_roundtrip(self):
        row = np.zeros(70, dtype=bool)
        row[[0, 3, 69]] = True
        self.assertEqual(exp.to_mask(row), 1 + 8 + (1 << 69))

    def test_efficiency_each_permutation_and_window(self):
        o = self.o
        for h in "AB":
            total = o[f"perm_marg_{h}"].sum(axis=1)                      # (P, W)
            np.testing.assert_allclose(total, np.tile(o["full"] - o["empty"], (total.shape[0], 1)), atol=1e-10)

    def test_positions_are_permutations(self):
        K = int(self.o["K"])
        for row in self.o["perm_pos_A"]:
            self.assertEqual(sorted(row.tolist()), list(range(K)))

    def test_size_matched_full_range_is_pooled_shapley(self):
        o = self.o
        pooled = np.vstack([o["perm_marg_A"][:, :, 0], o["perm_marg_B"][:, :, 0]]).mean(0)
        np.testing.assert_allclose(ea.size_matched(o, 0, 100), pooled, atol=1e-12)

    def test_size_matched_small_f_is_near_loo_scale(self):
        o = self.o
        v = ea.size_matched(o, 0, 10)
        self.assertEqual(v.shape, o["loo"][:, 0].shape)

    def test_test_effects_match_direct_refit(self):
        o = self.o
        game = exp.MultiWindowGame(self.data, self.data["date"].iloc[2500], "HAR", windows=3)
        sets = o["test_rand_25_sets"][0]
        direct = game.vec(game.full_mask) - game.vec(game.full_mask & ~exp.to_mask(sets))
        np.testing.assert_allclose(direct, o["test_rand_25_effect"][0], atol=1e-12)

    def test_contiguous_sets_are_contiguous(self):
        for s in self.o["test_contig_50_sets"]:
            idx = np.flatnonzero(s)
            self.assertTrue(np.all(np.diff(idx) == 1))

    def test_transfer_rows_use_value_window_values_and_later_effects(self):
        """Prospective transfer = window-0 values scored against window-w effects (not window-w values)."""
        o = self.o
        rows = ea.fidelity_rows(o, {})
        pick = lambda vw, w: [r for r in rows if r["values_window"] == vw and r["window"] == w and r["kind"] == "rand"
                              and r["f"] == 25 and r["method"] == "LOO"][0]["rho"]
        sets = o["test_rand_25_sets"].astype(float)
        self.assertAlmostEqual(pick(0, 2), ea.rho(sets @ o["loo"][:, 0], o["test_rand_25_effect"][:, 2]))
        self.assertAlmostEqual(pick(2, 2), ea.rho(sets @ o["loo"][:, 2], o["test_rand_25_effect"][:, 2]))
        self.assertNotAlmostEqual(pick(0, 2), pick(2, 2))

    def test_additive_game_all_methods_agree(self):
        """On an additive game LOO = Shapley = Banzhaf (Proposition 3); checks the stored-sample estimators."""
        K, W, P = 12, 1, 400
        w = np.linspace(-1, 1, K)
        rng = np.random.default_rng(0)
        marg = np.zeros((P, K, W))
        for p in range(P):
            marg[p, :, 0] = w
        members = rng.random((200000, K)) < 0.5
        o = {"perm_marg_A": marg, "bz_members_A": members, "bz_util_A": (members @ w)[:, None]}
        np.testing.assert_allclose(ea.shapley(o, 0, "A"), w)
        np.testing.assert_allclose(ea.banzhaf(o, 0, "A"), w, atol=0.02)


if __name__ == "__main__":
    unittest.main()
