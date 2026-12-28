"""Coalition utility for the block game: forward-window QLIKE at one origin.

A coalition is a set of players; each player is one or more historical blocks.
The model is fit ONCE on the data the coalition leaves available (plus the fixed
recent context), then rolled forward `horizon` sessions with frozen parameters on
realized inputs. Utility is minus mean QLIKE over that window.

Everything in the training sample that does not touch an excluded block stays
fixed. A supervised example is available only if every block it touches is
present (overlap-aware deletion), identical to src/shapley.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.attribution import historical_blocks
from src.conversion import log_smearing
from src.forecasting import losses, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, fit_garch11, fit_xgboost, garch11_variance

MIN_TRAINING_ROWS = 10


def har_ols(features, target):
    """Plain OLS with an intercept; numerically the same fit as statsmodels' OLS."""
    X = np.column_stack([np.ones(len(features)), np.asarray(features, dtype=float)])
    beta, *_ = np.linalg.lstsq(X, np.asarray(target, dtype=float), rcond=None)
    return beta


class BlockGame:
    """Value function v(mask) for one model at one forecast origin."""

    def __init__(self, data, target_date, model, players=None, block_size=22, context_size=252,
                 horizon=22, feature_columns=None, eval_offset=None, smear=False, **model_kwargs):
        positions = np.flatnonzero(data["date"] == pd.Timestamp(target_date))
        if len(positions) != 1:
            raise ValueError(f"Target date {target_date} must occur exactly once in data.")
        self.position = int(positions[0])
        extra = 0 if eval_offset is None else int(eval_offset)
        if eval_offset is not None and extra < horizon:
            raise ValueError("The evaluation window must start after the value window ends.")
        if self.position + extra + horizon > len(data):
            raise ValueError("The forward window runs past the end of the data.")
        self._cache = {}
        self.data, self.model, self.horizon = data, model, int(horizon)
        self.model_kwargs, self.smear = model_kwargs, bool(smear)
        # HAR is defined on the HAR trio regardless of the feature set given to flexible models.
        self.columns = HAR_RV_COLUMNS if (feature_columns is None or model == "HAR") else list(feature_columns)
        self.blocks = historical_blocks(data, self.position, block_size=block_size, context_size=context_size)
        if self.blocks.empty:
            raise ValueError("No complete historical blocks at this target date.")
        n_blocks = len(self.blocks)
        # players[j] = list of block indices belonging to player j (default: one block each)
        self.players = [[i] for i in range(n_blocks)] if players is None else [list(p) for p in players]
        used = sorted(b for p in self.players for b in p)
        if len(used) != len(set(used)) or (used and (used[0] < 0 or used[-1] >= n_blocks)):
            raise ValueError("Players must be disjoint sets of valid block indices.")
        self.n_players = len(self.players)
        start, end = self.blocks["block_start_position"].to_numpy(), self.blocks["block_end_position"].to_numpy()

        # Forward window: targets q = p .. p+H-1, forecast at origin q-1 with frozen parameters.
        window = np.arange(self.position, self.position + self.horizon)
        if eval_offset is not None:
            # Second window, used only to JUDGE values; the model is still fit once at the origin.
            window = np.concatenate([window, np.arange(self.position + extra, self.position + extra + self.horizon)])
        self.has_eval = eval_offset is not None
        self.actual = data["realized_variance"].to_numpy()[window]
        if model == "GARCH":
            self.returns = data["daily_return"].to_numpy()[: int(window.max()) + 1]
            self.base_observed = np.isfinite(self.returns)
            self.window = window
            self.valid = np.isfinite(self.actual)
        else:
            supervised = prepare_supervised_forecasting_data(data, self.columns)
            self.training = supervised.loc[supervised["target_position"] <= self.position - 1].reset_index(drop=True)
            self.overlap = ((self.training["input_start_position"].to_numpy()[:, None] <= end[None, :])
                            & (self.training["target_position"].to_numpy()[:, None] >= start[None, :]))
            self.forward = data[self.columns].iloc[window - 1].to_numpy(dtype=float)
            self.valid = np.isfinite(self.actual) & np.isfinite(self.forward).all(axis=1)
        if not self.valid.any():
            raise ValueError("No valid forward-window forecasts.")
        self.full_mask = (1 << self.n_players) - 1

    # -- helpers -------------------------------------------------------------
    def included_blocks(self, mask):
        keep = np.ones(len(self.blocks), dtype=bool)
        for j, blocks in enumerate(self.players):
            if not (mask >> j) & 1:
                keep[blocks] = False
        return keep

    def forecasts(self, mask):
        """Frozen-parameter variance forecasts for every day of the window (NaN where invalid)."""
        keep_blocks = self.included_blocks(mask)
        if self.model == "GARCH":
            observed = self.base_observed.copy()
            for b in np.flatnonzero(~keep_blocks):
                row = self.blocks.iloc[b]
                observed[int(row.block_start_position):int(row.block_end_position) + 1] = False
            fit = fit_garch11(self.returns[: self.position], observed[: self.position])
            # Filter forward in decimal units; window returns are realized, so they are observed.
            _, h = garch11_variance([fit["omega"], fit["alpha"], fit["beta"]], self.returns, fit["mu"], observed)
            return h[self.window]
        rows = ~self.overlap[:, ~keep_blocks].any(axis=1) if (~keep_blocks).any() else np.ones(len(self.training), bool)
        training = self.training.loc[rows]
        if len(training) < MIN_TRAINING_ROWS:
            raise ValueError(f"Only {len(training)} training rows left in this coalition.")
        if self.model == "HAR":
            y = training["next_day_log_realized_variance"]
            beta = har_ols(training[self.columns], y)
            log_pred = beta[0] + self.forward @ beta[1:]
            if self.smear:
                log_pred = log_pred + log_smearing(y, beta[0] + training[self.columns].to_numpy(float) @ beta[1:])
            return np.exp(log_pred)
        if self.model == "XGBoost":
            fit = fit_xgboost(training, self.columns, **self.model_kwargs)
            log_pred = fit["model"].predict(pd.DataFrame(self.forward, columns=self.columns))
            if self.smear:
                shift = log_smearing(training["next_day_log_realized_variance"], fit["model"].predict(training[self.columns]))
                return np.exp(log_pred.astype(float) + shift)
            return np.exp(log_pred)
        if self.model == "NN":
            from src.nn_model import fit_predict_nn
            x, y = training[self.columns].to_numpy(), training["next_day_log_realized_variance"].to_numpy()
            if not self.smear:
                return np.exp(np.clip(fit_predict_nn(x, y, self.forward, **self.model_kwargs), -40, 20))
            # One training run, predicting the forward rows and the training rows together.
            both = fit_predict_nn(x, y, np.vstack([self.forward, x]), **self.model_kwargs)
            n = len(self.forward)
            return np.exp(np.clip(both[:n] + log_smearing(y, both[n:]), -40, 20))
        raise ValueError(f"Unknown model: {self.model}")

    def _utilities(self, mask):
        if mask not in self._cache:
            forecast = self.forecasts(mask)
            out = []
            for part in ((slice(0, self.horizon), slice(self.horizon, None)) if self.has_eval else (slice(None),)):
                keep = self.valid[part]
                qlike, _ = losses(self.actual[part][keep], forecast[part][keep])
                out.append(-float(np.mean(qlike)))
            self._cache[mask] = tuple(out)
        return self._cache[mask]

    def __call__(self, mask):
        """Utility on the value window (the 22 sessions after the origin)."""
        return self._utilities(mask)[0]

    def evaluation(self, mask):
        """Utility on the later, non-overlapping evaluation window (needs eval_offset)."""
        if not self.has_eval:
            raise ValueError("Construct the game with eval_offset to use an evaluation window.")
        return self._utilities(mask)[1]

    def har_coefficients(self, mask):
        """Pooled HAR coefficients (const, 1, 5, 22) for a coalition; used by the Cook's-D baseline."""
        if self.model != "HAR":
            raise ValueError("Coefficients are defined for HAR only.")
        keep_blocks = self.included_blocks(mask)
        rows = ~self.overlap[:, ~keep_blocks].any(axis=1) if (~keep_blocks).any() else np.ones(len(self.training), bool)
        training = self.training.loc[rows]
        return har_ols(training[self.columns], training["next_day_log_realized_variance"]), training[self.columns].to_numpy()


class WeeklyBlockGame(BlockGame):
    """The block game on weekly rows (one row per origin; the next week's mean daily variance is the target).

    Weekly counterparts of the daily conventions:
    - a block is `block_weeks` consecutive calendar weeks of the daily history, on a grid anchored at the first
      sample row's week (so gaps in the sample never move block boundaries);
    - the most recent `context_weeks` calendar weeks before the origin are never players;
    - a row is available to a coalition only if no excluded block touches its inputs or its target week;
    - the model is fitted once and frozen, and forecasts the `horizon` sample rows starting at the origin.

    `data` is the calendar-reindexed daily frame (for positions and state diagnostics), `rows` the weekly sample.
    """

    def __init__(self, data, rows, origin_date, model, columns=None, players=None, block_weeks=4, context_weeks=52,
                 horizon=4, smear=False, **model_kwargs):
        rows = rows.reset_index(drop=True)
        index = np.flatnonzero(rows["feature_date"] == pd.Timestamp(origin_date))
        if len(index) != 1:
            raise ValueError(f"Origin {origin_date} must be exactly one sample row.")
        i = int(index[0])
        if i + horizon > len(rows):
            raise ValueError("The forward window runs past the end of the sample.")
        origin = int(rows["feature_position"].iat[i])
        self._cache = {}
        self.data, self.rows, self.model, self.horizon = data, rows, model, int(horizon)
        self.model_kwargs, self.has_eval, self.smear = model_kwargs, False, bool(smear)
        self.columns = list(HAR_RV_COLUMNS if columns is None else columns)
        self.position = origin + 1                      # first session after the origin, as in the daily game
        self.blocks = weekly_blocks(data["date"], rows["feature_position"].iat[0], origin, block_weeks, context_weeks)
        if self.blocks.empty:
            raise ValueError("No complete historical blocks at this origin.")
        n_blocks = len(self.blocks)
        self.players = [[b] for b in range(n_blocks)] if players is None else [list(p) for p in players]
        self.n_players = len(self.players)
        start, end = self.blocks["block_start_position"].to_numpy(), self.blocks["block_end_position"].to_numpy()
        self.training = rows.loc[rows["target_position"] <= origin].reset_index(drop=True)
        self.overlap = ((self.training["input_start_position"].to_numpy()[:, None] <= end[None, :])
                        & (self.training["target_position"].to_numpy()[:, None] >= start[None, :]))
        window = rows.iloc[i:i + self.horizon]
        self.window_rows = window
        self.forward = window[self.columns].to_numpy(float)
        self.actual = window["next_day_realized_variance"].to_numpy(float)
        self.valid = np.isfinite(self.actual) & np.isfinite(self.forward).all(axis=1)
        if model not in ("HAR", "XGBoost"):
            raise ValueError("The weekly game supports HAR and XGBoost.")
        if not self.valid.all():
            raise ValueError("Weekly sample rows must have complete predictors and targets.")
        self.full_mask = (1 << self.n_players) - 1


def weekly_blocks(dates, first_position, origin_position, block_weeks, context_weeks):
    """Blocks of whole calendar weeks that end at least `context_weeks` weeks before the origin's week."""
    dates = pd.DatetimeIndex(dates)
    codes = pd.factorize(dates.to_period("W-FRI"))[0]          # consecutive integers, one per calendar week
    first_week, origin_week = codes[int(first_position)], codes[int(origin_position)]
    n_blocks = max(0, (origin_week - context_weeks - first_week + 1) // block_weeks)
    out = []
    for b in range(n_blocks):
        a = first_week + b * block_weeks
        positions = np.flatnonzero((codes >= a) & (codes < a + block_weeks))
        start, end = int(positions[0]), int(positions[-1])
        out.append({"block_id": b, "block_start_position": start, "block_end_position": end,
                    "block_start_date": dates[start], "block_end_date": dates[end],
                    "age_trading_days": int(origin_position) - (start + end) / 2})
    return pd.DataFrame(out)
