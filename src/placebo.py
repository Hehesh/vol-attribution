"""Placebo predictors for the options results (docs/AMENDMENT_2026-11-29.md, section 4).

A signal (log implied variance) is split on the fitting rows into the part explained by the three HAR inputs and a
residual. The placebo keeps the explained part and replaces the residual with a stationary-bootstrap resample of the
fitting-row residuals. It keeps the signal's relation to past variance and, approximately, its residual distribution
and persistence, and carries none of the information specific to the date. Only the fitting rows are used to estimate
the projection and the residual pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import optimal_block_length

from src.models import HAR_RV_COLUMNS


class Placebo:
    def __init__(self, fit_rows: pd.DataFrame, signal: str, columns=HAR_RV_COLUMNS, block=None):
        """`fit_rows` must hold only rows available when the forecaster is fitted."""
        x = np.column_stack([np.ones(len(fit_rows)), fit_rows[list(columns)].to_numpy(float)])
        s = fit_rows[signal].to_numpy(float)
        if not (np.isfinite(x).all() and np.isfinite(s).all()):
            raise ValueError("Placebo fitting rows must be complete.")
        self.columns, self.signal = list(columns), signal
        self.coef, *_ = np.linalg.lstsq(x, s, rcond=None)
        self.residual = s - x @ self.coef
        if block is None:
            block = float(optimal_block_length(pd.Series(self.residual))["stationary"].iloc[0])
        self.block = float(max(2.0, block))

    def residual_series(self, length: int, rng) -> np.ndarray:
        """Stationary-bootstrap series of any length drawn from the fitting-row residuals (wrap-around blocks)."""
        m = len(self.residual)
        restart = rng.random(length) < 1.0 / self.block
        fresh = rng.integers(m, size=length)
        index = np.empty(length, dtype=int)
        index[0] = fresh[0]
        for t in range(1, length):
            index[t] = fresh[t] if restart[t] else (index[t - 1] + 1) % m
        return self.residual[index]

    def draw(self, rows: pd.DataFrame, rng) -> np.ndarray:
        """Placebo values for `rows` (in time order): each row's own HAR inputs plus a resampled residual."""
        x = np.column_stack([np.ones(len(rows)), rows[self.columns].to_numpy(float)])
        return x @ self.coef + self.residual_series(len(rows), rng)
