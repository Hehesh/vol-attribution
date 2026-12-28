"""Regime-trimming game.

Players are VIX bands. A coalition keeps the *training rows* whose feature-date VIX falls in its
bands; features and targets are built on the full series first, so lag windows stay intact. Models
are fitted once on the kept rows, frozen, and scored on a fixed test span with QLIKE.

Conventions
- Rows are supervised pairs (feature date t -> target date t+1). A row is a training row if its target
  date is on or before `train_end`; every other row is a test row.
- The VIX used for a row is the close on the *feature* date. The target date's VIX is never used.
- Band cutpoints are percentiles of the VIX over training rows only.
- Utility is minus mean QLIKE. The empty coalition has no data, so its forecast is the naive
  random walk in log variance (prediction = log_rv_1). Coalitions with fewer than `min_rows` rows
  fall back to the same naive forecast (flagged in `fallbacks`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.conversion import log_smearing
from src.forecasting import losses, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, make_xgboost_regressor
from src.stats import block_bootstrap_ci

DEFAULT_CUTS = (10, 50, 90)
BAND_NAMES = ("below p10", "p10-p50", "p50-p90", "above p90")
STRATA = (None, 0, 1, 2, 3)            # None = all test days


def load_vix(path) -> pd.Series:
    """Cboe history (DATE mm/dd/yyyy, CLOSE) as a date-indexed close series."""
    raw = pd.read_csv(path)
    out = pd.Series(raw["CLOSE"].to_numpy(float), index=pd.to_datetime(raw["DATE"], format="%m/%d/%Y"), name="vix")
    if out.index.duplicated().any() or not out.index.is_monotonic_increasing:
        raise ValueError("VIX dates must be unique and ordered.")
    return out


def build_regime_frame(data: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Supervised rows with the feature-date VIX attached. Rows without a VIX value are dropped, not filled."""
    rows = prepare_supervised_forecasting_data(data)
    rows = rows.assign(vix=rows["feature_date"].map(vix))
    return rows.dropna(subset=["vix"]).reset_index(drop=True)


def _fit_predict(model: str, x_train, y_train, x_test, seed=0, smear=False, **model_kwargs):
    """Log forecasts for x_test; with `smear`, shifted by the log of this fit's Duan factor."""
    if model == "HAR":
        design = np.column_stack([np.ones(len(x_train)), x_train])
        beta, *_ = np.linalg.lstsq(design, y_train, rcond=None)
        pred = np.column_stack([np.ones(len(x_test)), x_test]) @ beta
        return pred + log_smearing(y_train, design @ beta) if smear else pred
    if model == "XGBoost":
        reg = make_xgboost_regressor(random_state=seed, **model_kwargs)
        reg.fit(x_train, y_train)
        pred = reg.predict(x_test)
        return pred.astype(float) + log_smearing(y_train, reg.predict(x_train)) if smear else pred
    raise ValueError(f"Unknown model {model!r}")


class RegimeGame:
    def __init__(self, frame: pd.DataFrame, train_end, model="XGBoost", cuts=DEFAULT_CUTS, min_rows=30,
                 columns=HAR_RV_COLUMNS, naive_column="log_rv_1", model_kwargs=None, smear=False):
        """`columns` are the predictors; `naive_column` is the log forecast used when a coalition has too few rows.

        With `smear`, every fitted forecast carries that fit's Duan factor; the naive forecast is never corrected.
        """
        self.model, self.min_rows, self.cuts_pct, self.smear = model, int(min_rows), tuple(cuts), bool(smear)
        self.columns, self.model_kwargs = list(columns), dict(model_kwargs or {})
        train_end = pd.Timestamp(train_end)
        is_train = (frame["target_date"] <= train_end).to_numpy()
        if is_train.sum() == 0 or (~is_train).sum() == 0:
            raise ValueError("train_end leaves an empty training or test set.")
        self.train, self.test = frame[is_train].reset_index(drop=True), frame[~is_train].reset_index(drop=True)
        self.cuts = np.percentile(self.train["vix"], self.cuts_pct)            # training sample only
        self.train_band = self.band_of(self.train["vix"].to_numpy())
        self.test_band = self.band_of(self.test["vix"].to_numpy())
        self.n_players = len(self.cuts) + 1
        pct = [f"p{c:g}" for c in self.cuts_pct]
        self.band_names = tuple([f"below {pct[0]}"] + [f"{a}-{b}" for a, b in zip(pct[:-1], pct[1:])] + [f"above {pct[-1]}"])
        self.strata = (None, *range(self.n_players))
        self.full_mask = (1 << self.n_players) - 1
        self._x_train = self.train[self.columns].to_numpy(float)
        self._y_train = self.train["next_day_log_realized_variance"].to_numpy(float)
        self._x_test = self.test[self.columns].to_numpy(float)
        self._actual = self.test["next_day_realized_variance"].to_numpy(float)
        self._naive = self.test[naive_column].to_numpy(float)
        self._cache, self.fallbacks = {}, set()

    def with_outcome(self, y_train, y_test):
        """Copy with replaced outcomes (log variance) and a fresh cache; the design stays fixed."""
        new = object.__new__(RegimeGame)
        new.__dict__.update(self.__dict__)
        new._y_train, new._cache, new.fallbacks = np.asarray(y_train, float), {}, set()
        new._actual = np.exp(np.asarray(y_test, float))
        new.test = self.test.copy()
        return new

    def arm_names(self):
        return [f"remove {self.band_names[r]}" for r in range(self.n_players)] + ["centre 90% (p5-p95)", "tails only (drop p45-p55)", "remove both tails (<p10 and >p90)"]

    def arm_keep_rows(self):
        """Training-row masks for the named arms (single-band removals, centre 90%, tails only)."""
        v = self.train["vix"].to_numpy()
        keep = {f"remove {self.band_names[r]}": self.train_band != r for r in range(self.n_players)}
        lo, hi = np.percentile(v, [5, 95])
        keep["centre 90% (p5-p95)"] = (v >= lo) & (v <= hi)
        lo, hi = np.percentile(v, [45, 55])
        keep["tails only (drop p45-p55)"] = (v < lo) | (v > hi)
        keep["remove both tails (<p10 and >p90)"] = (self.train_band != 0) & (self.train_band != self.n_players - 1)
        return keep

    def in_range_selector(self, keep_rows):
        """Test rows whose features all lie inside the box spanned by the kept training rows."""
        x = self._x_train[keep_rows]
        return ((self._x_test >= x.min(axis=0)) & (self._x_test <= x.max(axis=0))).all(axis=1)

    def effect_vector(self, exclude_years=(), in_range=False):
        """Mean-loss increase from each arm versus all data, by test stratum: array (n_arms, 5)."""
        full = self.daily_loss(self.full_mask)
        out = np.full((len(self.arm_names()), len(self.strata)), np.nan)
        for i, (name, keep) in enumerate(self.arm_keep_rows().items()):
            loss = self.daily_loss_rows(keep, key=("arm", name))
            base = self.in_range_selector(keep) if in_range else np.ones(len(self.test), bool)
            for j, st in enumerate(self.strata):
                sel = self.test_selector(st, exclude_years) & base
                if sel.sum() >= 5:
                    out[i, j] = float((loss - full)[sel].mean())
        return out

    def band_of(self, vix):
        return np.searchsorted(self.cuts, np.asarray(vix, float), side="right")

    def rows_for_mask(self, mask: int) -> np.ndarray:
        keep = np.array([(mask >> b) & 1 for b in range(self.n_players)], dtype=bool)
        return keep[self.train_band]

    def daily_loss_rows(self, keep_rows: np.ndarray, key=None, seed=0) -> np.ndarray:
        """Per-test-day QLIKE of a model fitted on the kept training rows."""
        if key is not None and key in self._cache:
            return self._cache[key]
        if keep_rows.sum() < self.min_rows:
            pred = self._naive
            if key is not None:
                self.fallbacks.add(key)
        else:
            pred = _fit_predict(self.model, self._x_train[keep_rows], self._y_train[keep_rows], self._x_test, seed,
                                smear=self.smear, **self.model_kwargs)
        loss = losses(self._actual, np.exp(pred))[0]
        if key is not None:
            self._cache[key] = loss
        return loss

    def daily_loss(self, mask: int) -> np.ndarray:
        return self.daily_loss_rows(self.rows_for_mask(mask), key=mask)

    def test_selector(self, stratum=None, exclude_years=()):
        """Boolean selector over test days: a test VIX band (or all) minus excluded calendar years."""
        sel = np.ones(len(self.test), bool) if stratum is None else self.test_band == stratum
        for year in exclude_years:
            sel &= (self.test["target_date"].dt.year != year).to_numpy()
        return sel

    def value_fn(self, stratum=None, exclude_years=()):
        """Utility v(mask) = minus mean QLIKE on the selected test days, for the solvers in src.games."""
        sel = self.test_selector(stratum, exclude_years)
        return lambda mask: -float(self.daily_loss(mask)[sel].mean())

    def size_matched_losses(self, n_remove: int, draws=200, seed=0):
        """Per-test-day losses (draws x days) when `n_remove` training rows are deleted uniformly at random."""
        rng, n = np.random.default_rng(seed), len(self.train)
        out = np.empty((draws, len(self.test)))
        for d in range(draws):
            keep = np.ones(n, bool)
            keep[rng.choice(n, size=n_remove, replace=False)] = False
            out[d] = self.daily_loss_rows(keep, seed=seed + d)
        return out

    def effect_table(self, draws=200, seed=0, exclude_years=(), boot_draws=1000):
        """E(r, s): mean loss without regime r minus mean loss with all data, on test stratum s.

        Regime r is `important` for s if E exceeds the 95th percentile of the size-matched random-deletion
        effects and the stationary-bootstrap interval over test days excludes zero.
        """
        full = self.daily_loss(self.full_mask)
        rows = []
        for r in range(self.n_players):
            without = self.daily_loss(self.full_mask & ~(1 << r))
            n_remove = int((self.train_band == r).sum())
            rand = self.size_matched_losses(n_remove, draws, seed + 1000 * r) if n_remove else None
            for s in [None, *range(self.n_players)]:
                sel = self.test_selector(s, exclude_years)
                if sel.sum() < 5:
                    continue
                diff = (without - full)[sel]
                effect, lo, hi = block_bootstrap_ci(diff, draws=boot_draws, seed=seed)
                p95 = np.nan if rand is None else float(np.percentile(rand[:, sel].mean(axis=1) - full[sel].mean(), 95))
                rows.append({"removed": self.band_names[r],
                             "test_stratum": "all" if s is None else self.band_names[s],
                             "n_removed_rows": n_remove, "n_test_days": int(sel.sum()),
                             "effect": effect, "ci_lo": lo, "ci_hi": hi, "random_p95": p95,
                             "important": bool(effect > p95 and lo > 0) if np.isfinite(p95) else False})
        return pd.DataFrame(rows)
