"""Oracle calibration (PREREG.md, oracle calibration).

A stationary HAR-type log-variance process calibrated to SPY, with an optional controlled break
(regime A -> B at an absolute block, scaled by `gap`). For each forecast origin every coalition is fit
ONCE and scored on
  * the actual next 44 sessions of the simulated path (the single realized window design), and
  * 300 fresh continuations simulated from the origin state (the oracle = their mean utility).
All estimators share the same permutations, so differences isolate the utility that is used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.attribution import historical_blocks
from src.conversion import log_smearing
from src.forecasting import losses, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, make_xgboost_regressor
from src.sim_regime import forward_features

BLOCK, H = 22, 22
CAL = json.loads((Path(__file__).resolve().parents[1] / "config/oracle_dgp.json").read_text())


@dataclass(frozen=True)
class OracleSpec:
    model: str = "HAR"               # HAR | XGBoost
    gap: float = 0.0                 # 0 = stationary control, 1 = full break
    break_block: int = 30
    context_blocks: int = 12
    origins: tuple = (44, 46, 48, 50, 52, 54, 56, 58, 60)   # total blocks of history at each origin
    continuations: int = 300
    perms: int = 40                  # permutations per half
    n_eval_c: int = 20               # individual continuations scored separately
    extra_blocks: int = 2            # blocks simulated after the last origin (3 for 66-session windows)
    smear: bool = False              # Duan-corrected forecasts


def regime_params(gap, regime):
    """(c, b1, b5, b22, sigma) of regime A (calibration) or B (slopes halved, mean +0.8, sigma x1.25)."""
    slopes = np.array([CAL["b1"], CAL["b5"], CAL["b22"]])
    mean_a, sigma_a = CAL["mean"], CAL["sigma"]
    mean_b, slopes_b, sigma_b = mean_a + 0.8, slopes * 0.5, sigma_a * 1.25
    w = gap if regime == "B" else 0.0
    sl, mean, sig = slopes + w * (slopes_b - slopes), mean_a + w * (mean_b - mean_a), sigma_a + w * (sigma_b - sigma_a)
    return mean * (1 - sl.sum()), sl, sig


def simulate(spec_gap, regimes, y_hist, rng, paths):
    """Paths (paths, len(regimes)) continuing from the last 22 values y_hist (length >= 22)."""
    out = np.empty((paths, len(regimes)))
    buf = np.tile(np.asarray(y_hist[-22:], float), (paths, 1))
    for t, reg in enumerate(regimes):
        c, sl, sig = regime_params(spec_gap, reg)
        mean_pred = c + sl[0] * buf[:, -1] + sl[1] * buf[:, -5:].mean(1) + sl[2] * buf.mean(1)
        y = mean_pred + sig * rng.normal(size=paths)
        out[:, t] = y
        buf = np.concatenate([buf[:, 1:], y[:, None]], axis=1)
    return out


class OraclePath:
    """One simulated history long enough for every origin plus two forward windows."""

    def __init__(self, spec, seed):
        self.spec, self.rng = spec, np.random.default_rng(seed)
        self.n_blocks = max(spec.origins) + spec.extra_blocks
        regimes = ["A" if b < spec.break_block else "B" for b in range(self.n_blocks) for _ in range(BLOCK)]
        # burn-in drawn from regime A's stationary distribution
        y0 = CAL["mean"] + CAL["sigma"] * self.rng.normal(size=22)
        self.y = simulate(spec.gap, regimes, y0, self.rng, 1)[0]
        self.regimes = regimes
        self.rv = np.exp(self.y)
        self.data = pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=len(self.rv)),
                                  "realized_variance": self.rv, "daily_return": self.rng.normal(size=len(self.rv)) * np.sqrt(self.rv)})
        self.data["log_rv_1"] = self.y
        for w in (5, 22):
            self.data[f"log_rv_{w}"] = np.log(self.data["realized_variance"].rolling(w).mean())


class OracleOrigin:
    """Coalition utilities at one origin: array (1 + continuations, 2) per coalition (row 0 = realized)."""

    def __init__(self, path, total_blocks, lengths=None, n_players=None, continuations=None):
        """lengths: evaluation-window lengths (sessions) scored from one fit; default is two consecutive 22-session
        windows. n_players: merge the blocks into that many contiguous groups (small games, exact enumeration)."""
        spec = path.spec
        self.spec, self.p, self.lengths = spec, total_blocks * BLOCK, lengths
        self.n_forward = 2 * H if lengths is None else max(lengths)
        n_cont = spec.continuations if continuations is None else continuations
        hist = path.data.iloc[: self.p].reset_index(drop=True)
        rng = np.random.default_rng(path.rng.integers(1 << 31))
        forward_regimes = path.regimes[self.p:self.p + self.n_forward]
        cont = np.exp(simulate(spec.gap, forward_regimes, path.y[: self.p], rng, n_cont))
        window = np.vstack([path.rv[self.p:self.p + self.n_forward][None, :], cont])
        self.actual = window
        self.features = forward_features(hist["realized_variance"].to_numpy(), window)
        self.blocks = historical_blocks(hist, self.p, BLOCK, context_size=spec.context_blocks * BLOCK)
        self.n_blocks_hist = len(self.blocks)
        self.groups = ([[i] for i in range(self.n_blocks_hist)] if n_players is None
                       else [list(g) for g in np.array_split(np.arange(self.n_blocks_hist), n_players)])
        self.K = len(self.groups)
        sup = prepare_supervised_forecasting_data(hist)
        sup = sup.loc[sup["target_position"] <= self.p - 1]
        self.X = sup[HAR_RV_COLUMNS].to_numpy()
        self.y = sup["next_day_log_realized_variance"].to_numpy()
        start, end = self.blocks["block_start_position"].to_numpy(), self.blocks["block_end_position"].to_numpy()
        self.overlap = ((sup["input_start_position"].to_numpy()[:, None] <= end[None, :])
                        & (sup["target_position"].to_numpy()[:, None] >= start[None, :]))
        self.full = (1 << self.K) - 1
        self.block_regime = np.array([int(self.blocks["block_id"].to_numpy()[g].mean() >= spec.break_block) for g in self.groups])
        self.forward_regime_is_b = int(forward_regimes[0] == "B")
        self._cache = {}

    def util(self, mask):
        if mask not in self._cache:
            excl = np.zeros(self.n_blocks_hist, dtype=bool)
            for j, g in enumerate(self.groups):
                if not (mask >> j) & 1:
                    excl[g] = True
            keep = ~self.overlap[:, excl].any(axis=1) if excl.any() else np.ones(len(self.y), bool)
            Xk, yk = self.X[keep], self.y[keep]
            if self.spec.model == "HAR":
                b = np.linalg.lstsq(np.column_stack([np.ones(len(Xk)), Xk]), yk, rcond=None)[0]
                log_pred = b[0] + self.features @ b[1:]
                if self.spec.smear:
                    log_pred = log_pred + log_smearing(yk, b[0] + Xk @ b[1:])
            else:
                reg = make_xgboost_regressor(max_depth=2)
                reg.fit(Xk, yk)
                log_pred = reg.predict(self.features.reshape(-1, 3)).reshape(self.features.shape[:2])
                if self.spec.smear:
                    log_pred = log_pred.astype(float) + log_smearing(yk, reg.predict(Xk))
            qlike, _ = losses(self.actual.ravel(), np.exp(np.clip(log_pred, -40, 20)).ravel())
            if self.lengths is None:
                q = qlike.reshape(self.actual.shape[0], 2, H).mean(axis=2)
            else:
                q = qlike.reshape(self.actual.shape[0], -1).cumsum(axis=1)[:, np.array(self.lengths) - 1] / np.array(self.lengths)
            self._cache[mask] = -q
        return self._cache[mask]


def to_mask(row):
    return int.from_bytes(np.packbits(np.asarray(row, dtype=bool), bitorder="little").tobytes(), "little")


def perm_marginals(game, P, rng):
    """(P, K, 1+C, 2) marginal contributions of each player in P random orderings."""
    K = game.K
    empty = game.util(0)
    marg = np.zeros((P, K) + empty.shape)
    for p in range(P):
        mask, prev = 0, empty
        for i in rng.permutation(K):
            mask |= 1 << int(i)
            cur = game.util(mask)
            marg[p, i] = cur - prev
            prev = cur
    return marg


def loo(game):
    full = game.util(game.full)
    return np.array([full - game.util(game.full & ~(1 << i)) for i in range(game.K)])      # (K, 1+C, 2)


def ranks_ordinal(a):
    """Column-wise ordinal ranks: ties broken arbitrarily. Kept ONLY to reproduce the first oracle run."""
    return np.argsort(np.argsort(a, axis=0), axis=0).astype(float)


def ranks(a):
    """Column-wise ranks with tied values given their average rank (needed for binary indicators)."""
    from scipy.stats import rankdata
    return rankdata(a, axis=0)


def corr_cols(a, b, rank_fn=None):
    """Spearman correlation between matching columns of a and b."""
    rank_fn = rank_fn or ranks
    ra, rb = rank_fn(a), rank_fn(b)
    ra, rb = ra - ra.mean(0), rb - rb.mean(0)
    return (ra * rb).sum(0) / np.sqrt((ra ** 2).sum(0) * (rb ** 2).sum(0))


def rho(a, b, rank_fn=None):
    return float(corr_cols(np.asarray(a, float)[:, None], np.asarray(b, float)[:, None], rank_fn)[0])


def origin_metrics(game, rng, spec):
    """Everything computed at one origin; also returns the per-half value vectors for cross-origin use."""
    P, K = spec.perms, game.K
    mA, mB = perm_marginals(game, P, rng), perm_marginals(game, P, rng)
    L = loo(game)
    C = spec.continuations
    cont = slice(1, 1 + C)

    def sh(m, c=None, w=0):                         # Shapley from perm marginals; c=None -> oracle (mean over continuations)
        x = m[:, :, 0, w] if c == "real" else (m[:, :, cont, w].mean(2) if c is None else m[:, :, c, w])
        return x.mean(0)

    out = {}
    halves = {}
    for method in ("Shapley", "LOO"):
        if method == "Shapley":
            val = lambda c, w, h=None: sh(mA if h == "A" else mB if h == "B" else None, c, w) if h else (sh(mA, c, w) + sh(mB, c, w)) / 2
        else:
            val = lambda c, w, h=None: (L[:, 0, w] if c == "real" else L[:, cont, w].mean(1) if c is None else L[:, c, w])
        R1, R2 = val("real", 0), val("real", 1)
        O1, O2 = val(None, 0), val(None, 1)
        row = {"method": method, "K": K}
        # (1) single realized window
        row["acc_real_vs_oracle"] = rho(R1, O1)
        if method == "Shapley":
            r0r, r1r = rho(val("real", 0, "A"), val("real", 0, "B")), rho(val("real", 1, "A"), val("real", 1, "B"))
            xr = np.mean([rho(val("real", 0, "A"), val("real", 1, "B")), rho(val("real", 0, "B"), val("real", 1, "A"))])
            r0o, r1o = rho(val(None, 0, "A"), val(None, 0, "B")), rho(val(None, 1, "A"), val(None, 1, "B"))
            xo = np.mean([rho(val(None, 0, "A"), val(None, 1, "B")), rho(val(None, 0, "B"), val(None, 1, "A"))])
            row.update(r0_real=r0r, r1_real=r1r, x12_real=xr, r0_orc=r0o, r1_orc=r1o, x12_orc=xo,
                       mc_rel_real=r0r, mc_rel_orc=r0o)
            ev = np.column_stack([val(c, 0) for c in range(1, 1 + spec.n_eval_c)])
        else:
            row.update(r0_real=1.0, r1_real=1.0, x12_real=rho(R1, R2), r0_orc=1.0, r1_orc=1.0, x12_orc=rho(O1, O2),
                       mc_rel_real=1.0, mc_rel_orc=1.0)
            ev = np.column_stack([val(c, 0) for c in range(1, 1 + spec.n_eval_c)])
        # (2) many continuations: pairwise evaluation reliability and accuracy vs the oracle
        cm = np.corrcoef(ranks(ev).T)
        row["eval_rel"] = float((cm.sum() - spec.n_eval_c) / (spec.n_eval_c * (spec.n_eval_c - 1)))
        row["eval_acc"] = float(corr_cols(ev, np.tile(O1[:, None], (1, ev.shape[1]))).mean())
        # realised-like 1->2 correlation across individual continuations (same recipe as the empirical H3 input)
        xc = []
        for c in range(1, 1 + spec.n_eval_c):
            if method == "Shapley":
                xc.append(np.mean([rho(val(c, 0, "A"), val(c, 1, "B")), rho(val(c, 0, "B"), val(c, 1, "A"))]))
            else:
                xc.append(rho(val(c, 0), val(c, 1)))
        row["x12_cont_mean"], row["x12_cont_sd"] = float(np.mean(xc)), float(np.std(xc, ddof=1))
        # (4) regime match: rank correlation of values with a post-break indicator
        z = game.block_regime.astype(float)
        if 0 < z.sum() < K:
            row["match_real"], row["match_orc"] = rho(R1, z), rho(O1, z)
            row["match_cont"] = float(corr_cols(ev, np.tile(z[:, None], (1, ev.shape[1]))).mean())
        else:
            row["match_real"] = row["match_orc"] = row["match_cont"] = np.nan
        out[method] = row
        halves[method] = {"realA": val("real", 0, "A") if method == "Shapley" else R1,
                          "realB": val("real", 0, "B") if method == "Shapley" else R1,
                          "orcA": val(None, 0, "A") if method == "Shapley" else O1,
                          "orcB": val(None, 0, "B") if method == "Shapley" else O1}
    return out, halves, game.blocks["block_id"].to_numpy()


def run_replication(spec, seed):
    """All origins of one simulated path; returns long rows including consecutive-origin stability."""
    path = OraclePath(spec, seed)
    rows, store = [], []
    for j, total in enumerate(spec.origins):
        game = OracleOrigin(path, total)
        res, halves, ids = origin_metrics(game, np.random.default_rng(seed * 1000 + j), spec)
        for method, r in res.items():
            rows.append({"seed": seed, "origin": total, "model": spec.model, "gap": spec.gap, **r})
        store.append((total, halves, ids))
    # (4) consecutive origins on common blocks, disattenuated with each origin's own split-half reliability
    for (t0, h0, i0), (t1, h1, i1) in zip(store[:-1], store[1:]):
        common = np.intersect1d(i0, i1)
        a, b = np.isin(i0, common), np.isin(i1, common)
        for method in ("Shapley", "LOO"):
            for kind, tag in (("real", "real"), ("orc", "orc")):
                x0A, x0B, x1A, x1B = (h0[method][kind + "A"][a], h0[method][kind + "B"][a],
                                     h1[method][kind + "A"][b], h1[method][kind + "B"][b])
                obs = np.mean([rho(x0A, x1B), rho(x0B, x1A)]) if method == "Shapley" else rho(x0A, x1A)
                rel0, rel1 = (rho(x0A, x0B), rho(x1A, x1B)) if method == "Shapley" else (1.0, 1.0)
                rows.append({"seed": seed, "origin": t1, "model": spec.model, "gap": spec.gap, "method": method,
                             f"xo_{tag}": obs, f"xo_{tag}_rel0": rel0, f"xo_{tag}_rel1": rel1, "xo_row": True})
    return rows


# ----------------------------------------------------------------------------------------------------
# Audit of the break-detection statistic (PREREG.md, audit and final tests)
# ----------------------------------------------------------------------------------------------------
def audit_origin(game, rng, spec):
    """Regime-match statistic under several definitions, from the SAME fits and permutations as the first run."""
    P, K, C = spec.perms, game.K, spec.continuations
    mA, mB = perm_marginals(game, P, rng), perm_marginals(game, P, rng)
    L = loo(game)
    z = game.block_regime.astype(float)
    if not 0 < z.sum() < K:
        return []
    n20 = spec.n_eval_c
    out = []
    for method in ("Shapley", "LOO"):
        if method == "Shapley":
            def vals(sel, w=0):        # values from the utility averaged over the continuation index set `sel`
                m = (lambda x: x[:, :, sel, w].mean(2) if isinstance(sel, slice) else x[:, :, sel, w])
                return (m(mA).mean(0) + m(mB).mean(0)) / 2
            per = lambda c: (mA[:, :, c, 0].mean(0) + mB[:, :, c, 0].mean(0)) / 2
            real = (mA[:, :, 0, 0].mean(0) + mB[:, :, 0, 0].mean(0)) / 2
        else:
            vals = lambda sel, w=0: L[:, sel, w].mean(1)
            per = lambda c: L[:, c, 0]
            real = L[:, 0, 0]
        orc300 = vals(slice(1, 1 + C))
        avg20 = vals(slice(1, 1 + n20))
        cont = [per(c) for c in range(1, 1 + n20)]
        stats = {
            "real_ordinal": rho(real, z, ranks_ordinal), "real_avgties": rho(real, z),
            "orc300_ordinal": rho(orc300, z, ranks_ordinal), "orc300_avgties": rho(orc300, z),
            "orc300_pearson": float(np.corrcoef(orc300, z)[0, 1]),
            "avg20_avgties": rho(avg20, z),
            "cont20_mean_corr_ordinal": float(np.mean([rho(v, z, ranks_ordinal) for v in cont])),
            "cont20_mean_corr_avgties": float(np.mean([rho(v, z) for v in cont])),
        }
        out.append({"method": method, "K": K, **stats})
    return out


def audit_replication(spec, seed):
    path = OraclePath(spec, seed)
    rows = []
    for j, total in enumerate(spec.origins):
        game = OracleOrigin(path, total)
        for r in audit_origin(game, np.random.default_rng(seed * 1000 + j), spec):
            rows.append({"seed": seed, "origin": total, "model": spec.model, "gap": spec.gap, **r})
    return rows


# ----------------------------------------------------------------------------------------------------
# Test 1: evaluation-window length versus attribution reliability (PREREG.md, audit and final tests)
# ----------------------------------------------------------------------------------------------------
LENGTHS = (5, 10, 22, 44, 66)


def lengths_origin(game, rng, spec):
    """Realized-utility values versus oracle values for each evaluation-window length, same fits and permutations."""
    P, K, C = spec.perms, game.K, spec.continuations
    mA, mB = perm_marginals(game, P, rng), perm_marginals(game, P, rng)            # (P, K, 1+C, len(LENGTHS))
    L = loo(game)
    cont = slice(1, 1 + C)
    i22 = LENGTHS.index(22)
    rows = []
    for method in ("Shapley", "LOO"):
        for li, length in enumerate(LENGTHS):
            if method == "Shapley":
                half = lambda m, c: m[:, :, c, li].mean(0)
                real = (half(mA, 0) + half(mB, 0)) / 2
                orc = (mA[:, :, cont, li].mean((0, 2)) + mB[:, :, cont, li].mean((0, 2))) / 2
                orc22 = (mA[:, :, cont, i22].mean((0, 2)) + mB[:, :, cont, i22].mean((0, 2))) / 2
                rel_real = rho(half(mA, 0), half(mB, 0))
                rel_orc = rho(mA[:, :, cont, li].mean((0, 2)), mB[:, :, cont, li].mean((0, 2)))
                per = np.column_stack([(mA[:, :, c, li].mean(0) + mB[:, :, c, li].mean(0)) / 2 for c in range(1, 1 + spec.n_eval_c)])
            else:
                real, orc, orc22 = L[:, 0, li], L[:, cont, li].mean(1), L[:, cont, i22].mean(1)
                rel_real = rel_orc = 1.0
                per = L[:, 1:1 + spec.n_eval_c, li]
            cm = np.corrcoef(ranks(per).T)
            rows.append({"method": method, "length": length, "K": K,
                         "spearman_real_vs_orc": rho(real, orc), "pearson_real_vs_orc": float(np.corrcoef(real, orc)[0, 1]),
                         "spearman_orc_vs_orc22": rho(orc, orc22),
                         "spearman_cont_vs_orc": float(corr_cols(per, np.tile(orc[:, None], (1, per.shape[1]))).mean()),
                         "eval_rel": float((cm.sum() - per.shape[1]) / (per.shape[1] * (per.shape[1] - 1))),
                         "rel_real": rel_real, "rel_orc": rel_orc})
    return rows


def lengths_replication(spec, seed):
    path = OraclePath(spec, seed)
    rows = []
    for j, total in enumerate(spec.origins):
        game = OracleOrigin(path, total, lengths=LENGTHS)
        for r in lengths_origin(game, np.random.default_rng(seed * 1000 + j), spec):
            rows.append({"seed": seed, "origin": total, "gap": spec.gap, **r})
    return rows


# ----------------------------------------------------------------------------------------------------
# Test 2: variance of attribution values under evaluation noise (audit and final tests)
# ----------------------------------------------------------------------------------------------------
def weight_vectors(K, idx_without, i):
    """Weights over the 2^(K-1) coalitions S not containing player i, for the three methods."""
    from math import factorial
    size = np.array([bin(int(m)).count("1") for m in idx_without])
    shap = np.array([factorial(s) * factorial(K - s - 1) / factorial(K) for s in size])
    banz = np.full(len(idx_without), 1.0 / 2 ** (K - 1))
    loo_w = (idx_without == ((1 << K) - 1) ^ (1 << i)).astype(float)
    return {"Shapley": shap, "Banzhaf": banz, "LOO": loo_w}


def variance_decomposition(seed, gap, K=10, C=4000, total=44, n_pairs=300, smear=False):
    """Exact enumeration of a K-group game on one history; evaluation noise from C independent continuations."""
    spec = OracleSpec(model="HAR", gap=gap, origins=(total,), continuations=C, smear=smear)
    path = OraclePath(spec, seed)
    game = OracleOrigin(path, total, lengths=(22,), n_players=K)
    U = np.empty((2 ** K, C))
    for m in range(2 ** K):
        U[m] = game.util(m)[1:, 0]
    A, B = slice(0, C // 2), slice(C // 2, C)
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, C // 2, size=(n_pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]] + C // 2
    all_masks = np.arange(2 ** K)
    player_rows, phi = [], {m: np.empty((K, C)) for m in ("Shapley", "Banzhaf", "LOO")}
    detail = {m: [] for m in phi}
    for i in range(K):
        without = all_masks[(all_masks >> i) & 1 == 0]
        D = U[without | (1 << i)] - U[without]                           # (2^(K-1), C)
        covA, varS = np.cov(D[:, A]), D[:, A].var(axis=1, ddof=1)
        corr = np.corrcoef(D[:, A])
        rho_bar = float((corr.sum() - len(corr)) / (len(corr) * (len(corr) - 1)))
        for method, w in weight_vectors(K, without, i).items():
            phi[method][i] = w @ D
            exact = float(w @ covA @ w)
            diag = float((w ** 2 * varS).sum())
            sig = np.sqrt(varS)
            onefac = float(rho_bar * (w @ sig) ** 2 + (1 - rho_bar) * (w ** 2 * varS).sum())
            player_rows.append({"seed": seed, "gap": gap, "method": method, "player": i,
                                "var_emp": float(phi[method][i, B].var(ddof=1)), "var_pred_exact": exact,
                                "var_pred_diag": diag, "var_pred_onefactor": onefac, "rho_bar": rho_bar,
                                "n_eff": float(1.0 / (w ** 2).sum())})
    summary = []
    for method, ph in phi.items():
        noise = float(ph[:, B].var(axis=1, ddof=1).mean())
        signal = float(ph.mean(axis=1).var(ddof=1))
        snr = signal / noise
        pear = [np.corrcoef(ph[:, a], ph[:, b])[0, 1] for a, b in pairs]
        spear = [rho(ph[:, a], ph[:, b]) for a, b in pairs]
        summary.append({"seed": seed, "gap": gap, "method": method, "signal_var": signal, "noise_var": noise,
                        "snr": snr, "pred_reliability": snr / (1 + snr), "emp_pearson": float(np.mean(pear)),
                        "emp_spearman": float(np.mean(spear))})
    return player_rows, summary
