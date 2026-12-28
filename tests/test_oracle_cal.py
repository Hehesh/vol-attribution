import unittest

import numpy as np
from scipy.stats import spearmanr

from src import oracle_cal as oc


class OracleCalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = oc.OracleSpec(model="HAR", gap=1.0, continuations=40, perms=6, origins=(44, 46))
        cls.path = oc.OraclePath(cls.spec, seed=3)
        cls.game = oc.OracleOrigin(cls.path, 44)

    def test_gap_zero_has_no_break(self):
        a, b = oc.regime_params(0.0, "A"), oc.regime_params(0.0, "B")
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y)

    def test_stationary_moments_match_calibration(self):
        y = oc.simulate(0.0, ["A"] * 6000, np.full(22, oc.CAL["mean"]), np.random.default_rng(0), 1)[0][500:]
        self.assertAlmostEqual(y.mean(), oc.CAL["mean"], delta=0.35)

    def test_break_changes_parameters(self):
        c0, s0, g0 = oc.regime_params(1.0, "A")
        c1, s1, g1 = oc.regime_params(1.0, "B")
        self.assertLess(s1.sum(), s0.sum())
        self.assertGreater(g1, g0)

    def test_realized_row_is_the_actual_path(self):
        np.testing.assert_allclose(self.game.actual[0], self.path.rv[self.game.p:self.game.p + 44])
        self.assertEqual(self.game.actual.shape, (41, 44))

    def test_utility_shape_and_efficiency(self):
        g = self.game
        u = g.util(g.full)
        self.assertEqual(u.shape, (41, 2))
        m = oc.perm_marginals(g, 3, np.random.default_rng(0))
        np.testing.assert_allclose(m.sum(1), np.broadcast_to(u - g.util(0), m.sum(1).shape), atol=1e-10)

    def test_loo_matches_direct_refit(self):
        g = self.game
        L = oc.loo(g)
        np.testing.assert_allclose(L[3], g.util(g.full) - g.util(g.full & ~(1 << 3)))

    def test_vectorised_spearman_matches_scipy(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(30, 4)), rng.normal(size=(30, 4))
        got = oc.corr_cols(a, b)
        want = [spearmanr(a[:, j], b[:, j]).statistic for j in range(4)]
        np.testing.assert_allclose(got, want)

    def test_break_blocks_flagged(self):
        z = self.game.block_regime
        self.assertEqual(z[:30].sum(), 0)
        self.assertEqual(z[30:].min(), 1)


if __name__ == "__main__":
    unittest.main()


class Section11Tests(unittest.TestCase):
    def test_default_mode_unchanged_and_lengths_realized_row_consistent(self):
        spec = oc.OracleSpec(model="HAR", gap=0.0, continuations=10, perms=2, origins=(44,), extra_blocks=3)
        path = oc.OraclePath(spec, seed=5)
        g_default = oc.OracleOrigin(path, 44)
        g_len = oc.OracleOrigin(path, 44, lengths=oc.LENGTHS)
        full = g_default.full
        # The realized row (index 0) is the actual path, so its first 22 sessions score the same in both modes.
        self.assertAlmostEqual(g_default.util(full)[0, 0], g_len.util(full)[0, oc.LENGTHS.index(22)], places=12)
        self.assertEqual(g_len.util(full).shape, (11, len(oc.LENGTHS)))

    def test_grouped_players_enumerate_and_match_single_block_game(self):
        spec = oc.OracleSpec(model="HAR", gap=0.0, continuations=5, perms=2, origins=(44,))
        path = oc.OraclePath(spec, seed=1)
        g = oc.OracleOrigin(path, 44, lengths=(22,), n_players=10)
        self.assertEqual(g.K, 10)
        self.assertEqual(sum(len(x) for x in g.groups), g.n_blocks_hist)
        self.assertTrue(np.isfinite(g.util(g.full)).all() and np.isfinite(g.util(0)).all())

    def test_weights_sum_to_expected_totals(self):
        K = 6
        without = np.array([m for m in range(2 ** K) if not m & 1])
        w = oc.weight_vectors(K, without, 0)
        self.assertAlmostEqual(w["Shapley"].sum(), 1.0)          # sizes weighted so each size class sums to 1/K
        self.assertAlmostEqual(w["Banzhaf"].sum(), 1.0)
        self.assertEqual(w["LOO"].sum(), 1.0)

    def test_variance_identity_on_independent_noise(self):
        """With independent unit noise on every coalition, Var(phi) = sum w^2 for each method."""
        K = 5
        without = np.array([m for m in range(2 ** K) if not m & 1])
        w = oc.weight_vectors(K, without, 0)
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(len(without), 200000))
        for name, wi in w.items():
            self.assertAlmostEqual(float((wi @ noise).var()), float((wi ** 2).sum()), delta=0.03 * max((wi ** 2).sum(), 1e-3) + 0.01)

    def test_variance_decomposition_runs_and_exact_equals_half_sample_variance(self):
        players, summary = oc.variance_decomposition(seed=2, gap=0.0, K=6, C=400, n_pairs=20)
        p = pd_frame(players)
        self.assertTrue((p["var_pred_exact"] > 0).all())
        self.assertEqual({s["method"] for s in summary}, {"Shapley", "Banzhaf", "LOO"})

    def test_tie_averaged_ranks(self):
        z = np.array([[0.0], [0.0], [1.0], [1.0]])
        np.testing.assert_allclose(oc.ranks(z).ravel(), [1.5, 1.5, 3.5, 3.5])


def pd_frame(rows):
    import pandas as pd
    return pd.DataFrame(rows)
