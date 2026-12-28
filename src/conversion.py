"""Conversion of log-variance forecasts to variance forecasts (docs/AMENDMENT_2026-11-29.md, section 1).

A model fitted to log variance y gives the log forecast p. The uncorrected forecast is exp(p). Duan's smearing
forecast multiplies it by mean(exp(y_i - fitted_i)) over the rows the same fit was trained on. Working with the
logarithm of that factor, the corrected log forecast is p + log_smearing(y, fitted).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_smearing(y_train, fitted_train) -> float:
    """log of Duan's factor, from one fit's own training targets and fitted values (both in logs)."""
    residual = np.asarray(y_train, dtype=float) - np.asarray(fitted_train, dtype=float)
    if residual.ndim != 1 or residual.size == 0:
        raise ValueError("The smearing factor needs a non-empty one-dimensional set of training residuals.")
    if not np.isfinite(residual).all():
        raise ValueError("Training residuals must be finite.")
    return float(logsumexp(residual) - np.log(residual.size))
