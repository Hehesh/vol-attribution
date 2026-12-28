"""Layer B: regime-switching log-variance DGP with planted structure, scored by an oracle.

History is N blocks of 22 sessions. Each block is calm or stress; stress blocks come
in `episodes` episodes of `episode_blocks` consecutive blocks. Log realized variance
follows an AR(1) whose level, persistence and noise depend on the regime:

    y_t = mu_s + phi_s (y_{t-1} - mu_s) + sigma_s e_t,   s = regime of day t.

`gap` scales the stress-vs-calm differences; gap = 0 makes every block exchangeable (null).
The forecaster is the ordinary pooled HAR-RV regression (same model as the empirical work).

Two utilities share one fitted coalition:
  * realized: -mean QLIKE on ONE simulated forward window (what a practitioner observes);
  * oracle:   -mean QLIKE over many fresh forward windows from the same DGP and origin state
              (the expected out-of-sample utility, free of outcome noise). Truth lives here.
Values are estimated from the realized utility and judged against the oracle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.attribution import historical_blocks
from src.conversion import log_smearing
from src.forecasting import losses, prepare_supervised_forecasting_data
from src.games import CachedGame, concentration, exact_shapley, loo_values, permutation_shapley, sampled_banzhaf
from src.models import HAR_RV_COLUMNS, fit_garch11, garch11_variance, make_xgboost_regressor

BLOCK = 22


@dataclass(frozen=True)
class SimSpec:
    gap: float = 1.0
    episodes: int = 4
    episode_blocks: int = 2
    forward: str = "stress"          # "stress": whole window in stress; "mixed": calm then stress
    n_blocks: int = 60
    context_blocks: int = 12         # fixed calm context (264 sessions, ~ the real 252-session design)
    horizon: int = 22
    model: str = "HAR"               # HAR | XGBoost | GARCH
    xgboost_depth: int = 2           # the depth selected on the 2018-19 validation period
    oracle_windows: int = 300
    mu_calm: float = -10.2
    phi_calm: float = 0.55
    sigma_calm: float = 0.40
    mu_gap: float = 1.6
    phi_gap: float = 0.40
    sigma_gap: float = 0.10
    smear: bool = False              # Duan-corrected forecasts (HAR and XGBoost; GARCH forecasts variance directly)

    def params(self, stress):
        s = self.gap * float(stress)
        return (self.mu_calm + self.mu_gap * s, self.phi_calm + self.phi_gap * s,
                self.sigma_calm + self.sigma_gap * s)


def place_episodes(n_blocks, episodes, length, rng):
    """Random non-adjacent episodes of consecutive stress blocks."""
    for _ in range(10000):
        starts = np.sort(rng.choice(n_blocks - length + 1, size=episodes, replace=False)) if episodes else []
        if all(b - a >= length + 1 for a, b in zip(starts[:-1], starts[1:])):
            labels = np.zeros(n_blocks, dtype=int)
            for s in starts:
                labels[s:s + length] = 1
            return labels
    raise ValueError("Cannot place the requested episodes without adjacency.")


def simulate_log_variance(spec, regimes, y_start, rng, paths=1):
    """AR(1) log-variance paths for a per-day regime sequence; returns (paths, days)."""
    y = np.empty((paths, len(regimes)))
    previous = np.full(paths, y_start)
    for t, stress in enumerate(regimes):
        mu, phi, sigma = spec.params(stress)
        previous = mu + phi * (previous - mu) + sigma * rng.normal(size=paths)
        y[:, t] = previous
    return y


def forward_features(rv_history, rv_window):
    """HAR trio at origins p-1 .. p+H-2 for each window (rows = windows)."""
    full = np.concatenate([np.tile(rv_history[-22:], (len(rv_window), 1)), rv_window], axis=1)
    csum = np.concatenate([np.zeros((len(full), 1)), np.cumsum(full, axis=1)], axis=1)
    horizon = rv_window.shape[1]
    out = np.empty((len(full), horizon, 3))
    for j in range(horizon):
        idx = 21 + j
        out[:, j, 0] = np.log(full[:, idx])
        out[:, j, 1] = np.log((csum[:, idx + 1] - csum[:, idx - 4]) / 5)
        out[:, j, 2] = np.log((csum[:, idx + 1] - csum[:, idx - 21]) / 22)
    return out


class SimGame:
    """One simulated history/origin with realized and oracle utilities for pooled HAR."""

    def __init__(self, spec, seed):
        self.spec, rng = spec, np.random.default_rng(seed)
        n_total = spec.n_blocks + spec.context_blocks
        self.labels = np.concatenate([place_episodes(spec.n_blocks, spec.episodes, spec.episode_blocks, rng),
                                      np.zeros(spec.context_blocks, dtype=int)])
        daily = np.repeat(self.labels, BLOCK)
        y = simulate_log_variance(spec, daily, spec.params(0)[0], rng)[0]
        rv = np.exp(y)
        data = pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=len(rv)),
                             "realized_variance": rv, "daily_return": rng.normal(size=len(rv)) * np.sqrt(rv)})
        data["log_rv_1"] = np.log(rv)
        for w in (5, 22):
            data[f"log_rv_{w}"] = np.log(data["realized_variance"].rolling(w).mean())
        self.data, self.p = data, len(data)
        forward = np.zeros(spec.horizon, dtype=int) if spec.forward == "calm" else (
            np.ones(spec.horizon, dtype=int) if spec.forward == "stress" else
            np.r_[np.zeros(spec.horizon // 2, dtype=int), np.ones(spec.horizon - spec.horizon // 2, dtype=int)])
        windows = 1 + spec.oracle_windows          # window 0 is the single realized one
        y_fwd = simulate_log_variance(spec, forward, y[-1], rng, paths=windows)
        self.actual = np.exp(y_fwd)
        self.features = forward_features(rv, self.actual)
        self.window_returns = rng.normal(size=self.actual.shape) * np.sqrt(self.actual)
        self.history_returns = data["daily_return"].to_numpy()

        self.blocks = historical_blocks(data, self.p, BLOCK, context_size=spec.context_blocks * BLOCK)
        assert len(self.blocks) == spec.n_blocks
        self.n = spec.n_blocks
        self.is_stress = self.labels[: self.n].astype(bool)
        supervised = prepare_supervised_forecasting_data(data)
        supervised = supervised.loc[supervised["target_position"] <= self.p - 1]
        self.X = np.column_stack([np.ones(len(supervised)), supervised[HAR_RV_COLUMNS].to_numpy()])
        self.y = supervised["next_day_log_realized_variance"].to_numpy()
        start, end = self.blocks["block_start_position"].to_numpy(), self.blocks["block_end_position"].to_numpy()
        self.overlap = ((supervised["input_start_position"].to_numpy()[:, None] <= end[None, :])
                        & (supervised["target_position"].to_numpy()[:, None] >= start[None, :]))
        self.full = (1 << self.n) - 1
        self._cache = {}
        # Context state used by the state-similarity heuristic.
        self.context_state = float(data["log_rv_1"].iloc[-22:].mean())
        self.block_state = np.array([data["log_rv_1"].iloc[int(s):int(e) + 1].mean() for s, e in zip(start, end)])

    # -- fitting -------------------------------------------------------------
    def _keep_rows(self, mask):
        excluded = np.array([not (mask >> j) & 1 for j in range(self.n)])
        keep = ~self.overlap[:, excluded].any(axis=1) if excluded.any() else np.ones(len(self.y), bool)
        if keep.sum() < 10:
            raise ValueError("Too few training rows in this coalition.")
        return keep, excluded

    def beta(self, mask):
        """Pooled HAR coefficients (kept for the HAR-specific tests)."""
        keep, _ = self._keep_rows(mask)
        return np.linalg.lstsq(self.X[keep], self.y[keep], rcond=None)[0]

    def forecast_matrix(self, mask):
        """Frozen-parameter variance forecasts, shape (windows, horizon)."""
        keep, excluded = self._keep_rows(mask)
        model = self.spec.model
        if model == "HAR":
            b = np.linalg.lstsq(self.X[keep], self.y[keep], rcond=None)[0]
            log_pred = b[0] + self.features @ b[1:]
            if self.spec.smear:
                log_pred = log_pred + log_smearing(self.y[keep], self.X[keep] @ b)
        elif model == "XGBoost":
            reg = make_xgboost_regressor(max_depth=self.spec.xgboost_depth)
            reg.fit(self.X[keep][:, 1:], self.y[keep])
            log_pred = reg.predict(self.features.reshape(-1, 3)).reshape(self.features.shape[:2])
            if self.spec.smear:
                log_pred = log_pred.astype(float) + log_smearing(self.y[keep], reg.predict(self.X[keep][:, 1:]))
        elif model == "GARCH":
            observed = np.isfinite(self.history_returns).copy()
            for b in np.flatnonzero(excluded):
                row = self.blocks.iloc[b]
                observed[int(row.block_start_position):int(row.block_end_position) + 1] = False
            fit = fit_garch11(self.history_returns, observed)
            omega, alpha, beta_, mu = fit["omega"], fit["alpha"], fit["beta"], fit["mu"]
            resid, h = garch11_variance([omega, alpha, beta_], self.history_returns, mu, observed)
            state = omega + alpha * resid[-1] ** 2 + beta_ * h[-1]          # forecast for the first window day
            horizon = self.actual.shape[1]
            out = np.empty(self.actual.shape)
            h_now = np.full(self.actual.shape[0], state)
            for j in range(horizon):
                out[:, j] = h_now
                h_now = omega + alpha * (self.window_returns[:, j] - mu) ** 2 + beta_ * h_now
            return out
        else:
            raise ValueError(f"Unknown model: {model}")
        return np.exp(np.clip(log_pred, -40, 20))

    def _both(self, mask):
        if mask not in self._cache:
            pred = self.forecast_matrix(mask)
            qlike, _ = losses(self.actual.ravel(), pred.ravel())
            qlike = qlike.reshape(self.actual.shape)
            self._cache[mask] = (-float(qlike[0].mean()), -float(qlike[1:].mean()))
        return self._cache[mask]

    def realized(self, mask):
        return self._both(mask)[0]

    def oracle(self, mask):
        return self._both(mask)[1]

    def stress_mask(self):
        return int(sum(1 << j for j in np.flatnonzero(self.is_stress)))

    def class_interaction(self):
        """Oracle 2x2 interaction between calm and stress blocks, normalised by total gain."""
        stress, calm = self.stress_mask(), self.full & ~self.stress_mask()
        v = self.oracle
        interaction = v(self.full) - v(calm) - v(stress) + v(0)
        gain = v(self.full) - v(0)
        return float(interaction), float(gain)


METHODS = ("LOO", "Shapley", "Banzhaf", "Recency", "StateSimilarity", "Random")


def estimate_values(game, rng, permutations=100, banzhaf_draws=2000):
    """Every method scored on the SAME realized-window utility; fits are cached and shared."""
    value = CachedGame(game.realized, game.n)
    shap, se, _ = permutation_shapley(value, game.n, permutations=permutations, seed=int(rng.integers(1 << 31)))
    values = {
        "LOO": loo_values(value, game.n),
        "Shapley": shap,
        "Banzhaf": sampled_banzhaf(value, game.n, draws=banzhaf_draws, seed=int(rng.integers(1 << 31))),
        "Recency": -game.blocks["age_trading_days"].to_numpy(),
        "StateSimilarity": -np.abs(game.block_state - game.context_state),
        "Random": rng.normal(size=game.n),
    }
    return values, float(se.mean())


FRACTIONS = (0.10, 0.25, 0.50, 0.75)


def evaluate_values(game, values, rng, n_subsets=100, fractions=FRACTIONS, in_window=False):
    """Judge each method against the oracle, out of sample for the realized window.

    Group-removal prediction is scored at several removal fractions: LOO is a
    first-order (local) effect at the full dataset, so a single small fraction
    flatters it; Shapley is a global average.
    """
    oracle = CachedGame(game.oracle, game.n)
    full = oracle(game.full)
    subsets = {}
    for f in fractions:
        m = max(1, int(round(f * game.n)))
        subsets[f] = [rng.choice(game.n, size=m, replace=False) for _ in range(n_subsets)]
    effects = {f: np.array([full - oracle(game.full & ~int(sum(1 << int(j) for j in g))) for g in groups])
               for f, groups in subsets.items()}
    stress_effect = full - oracle(game.full & ~game.stress_mask())
    if in_window:
        # Same-window fidelity: do values predict removal effects on the window they were estimated on?
        realized = CachedGame(game.realized, game.n)
        full_in = realized(game.full)
        effects_in = {f: np.array([full_in - realized(game.full & ~int(sum(1 << int(j) for j in g))) for g in groups])
                      for f, groups in subsets.items()}
    k_remove = max(1, game.n // 4)
    rows = []
    for method, v in values.items():
        lds = {}
        for f, groups in subsets.items():
            predicted = np.array([v[g].sum() for g in groups])
            lds[f"lds_{int(f * 100)}"] = spearmanr(predicted, effects[f]).statistic if np.ptp(predicted) > 0 else np.nan
        if in_window:
            for f, groups in subsets.items():
                predicted = np.array([v[g].sum() for g in groups])
                lds[f"lds_in_{int(f * 100)}"] = spearmanr(predicted, effects_in[f]).statistic if np.ptp(predicted) > 0 else np.nan
        order = np.argsort(-v, kind="stable")
        mask, curve = game.full, []
        for j in order[:k_remove]:
            mask &= ~(1 << int(j))
            curve.append(oracle(mask))
        stress_sum = float(v[game.is_stress].sum()) if game.is_stress.any() else np.nan
        rows.append({"method": method, **lds, "removal_auc": float(np.mean(curve) - full),
                     "stress_value_sum": stress_sum, "stress_true_effect": float(stress_effect),
                     "top_k_stress_share": float(game.is_stress[order[:k_remove]].mean()),
                     "concentration": concentration(v)})
    return rows


def group_analysis(game, groups=None):
    """Exact 3-group game (terciles of block mean log RV; thresholds use only data at the origin).

    Eight coalitions, so Shapley and LOO are exact. Truth: the oracle effect of removing
    every nonempty subset of groups. Also reports label recall against the true stress blocks
    and how far LOO's values are from summing to the total gain (positive = complements).
    """
    if groups is None:
        cuts = np.quantile(game.block_state, [1 / 3, 2 / 3])
        groups = np.digitize(game.block_state, cuts)
    members = [int(sum(1 << j for j in np.flatnonzero(groups == g))) for g in range(3)]

    def to_blocks(gmask):
        out = 0
        for g in range(3):
            if (gmask >> g) & 1:
                out |= members[g]
        return out

    realized = CachedGame(lambda m: game.realized(to_blocks(m)), 3)
    oracle = CachedGame(lambda m: game.oracle(to_blocks(m)), 3)
    loo, shap = loo_values(realized, 3), exact_shapley(realized, 3)
    errors = {"LOO": [], "Shapley": []}
    for removed in range(1, 8):
        effect = oracle(7) - oracle(7 & ~removed)
        for name, v in (("LOO", loo), ("Shapley", shap)):
            errors[name].append(abs(sum(v[g] for g in range(3) if (removed >> g) & 1) - effect))
    gain = oracle(7) - oracle(0)
    oracle_loo_sum = sum(oracle(7) - oracle(7 & ~(1 << g)) for g in range(3))
    return {"group_mae_loo": float(np.mean(errors["LOO"])), "group_mae_shapley": float(np.mean(errors["Shapley"])),
            "group_total_gain": float(gain),
            "group_loo_gap_share": float((oracle_loo_sum - gain) / abs(gain)) if abs(gain) > 1e-9 else np.nan,
            "label_recall": float((groups[game.is_stress] == 2).mean()) if game.is_stress.any() else np.nan}


def run_replication(spec, seed, permutations=100, banzhaf_draws=2000, n_subsets=100):
    game = SimGame(spec, seed)
    rng = np.random.default_rng(seed + 10_000)
    values, mean_se = estimate_values(game, rng, permutations, banzhaf_draws)
    rows = evaluate_values(game, values, rng, n_subsets)
    group = group_analysis(game)
    interaction, gain = game.class_interaction()
    meta = {"seed": seed, "gap": spec.gap, "episodes": spec.episodes, "forward": spec.forward,
            "stress_blocks": int(game.is_stress.sum()), "interaction": interaction, "total_gain": gain,
            "interaction_share": abs(interaction) / abs(gain) if gain else np.nan,
            "shapley_mean_mc_se": mean_se, "model": spec.model, **group}
    return [{**meta, **row} for row in rows]
