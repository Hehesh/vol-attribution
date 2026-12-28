"""The three small forecasting models used by the proof of concept."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from xgboost import XGBRegressor

HAR_RV_COLUMNS = ["log_rv_1", "log_rv_5", "log_rv_22"]
DEFAULT_XGBOOST_REGRESSOR_KWARGS = {
    "objective": "reg:squarederror", "n_estimators": 80,
    "learning_rate": 0.05, "max_depth": 4,
    "subsample": 1.0, "colsample_bytree": 1.0,
    "reg_lambda": 1.0, "reg_alpha": 0.0, "random_state": 42, "n_jobs": 1,
}


def garch11_variance(params, returns, mu, observed=None):
    """Filter the original timeline; missing shocks use their expected square.

    h[t] is variance BEFORE observing return[t]. A deleted day's return is
    never used, but its place in time remains in the recursion.
    """
    returns = np.asarray(returns, dtype=float)
    observed = np.ones(len(returns), dtype=bool) if observed is None else np.asarray(observed)
    omega, alpha, beta = params
    residuals = returns - mu
    h = np.empty(len(returns))
    h[0] = omega / (1 - alpha - beta)
    for t in range(1, len(returns)):
        shock = residuals[t - 1] ** 2 if observed[t - 1] else h[t - 1]
        h[t] = omega + alpha * shock + beta * h[t - 1]
    return residuals, h


def garch11_nll(params, returns, mu, observed=None):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        return 1e10
    residuals, h = garch11_variance(params, returns, mu, observed)
    observed = np.ones(len(h), dtype=bool) if observed is None else observed
    # The average keeps the optimization's scale consistent across samples.
    return float(0.5 * np.mean(np.log(2 * np.pi * h[observed]) + residuals[observed] ** 2 / h[observed]))


def fit_garch11(returns, observed=None):
    """Estimate in percent units; return parameters/variances in decimal units."""
    returns = np.asarray(returns, dtype=float)
    observed = np.ones(len(returns), dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    if observed.sum() < 2 or not np.isfinite(returns[observed]).all():
        raise ValueError("GARCH needs at least two finite observed returns.")
    scaled = returns * 100
    mu = scaled[observed].mean()
    initial = [scaled[observed].var() * 0.05, 0.05, 0.90]
    result = minimize(
        garch11_nll, initial, args=(scaled, mu, observed), method="SLSQP",
        bounds=[(1e-10, None), (0, 0.999), (0, 0.999)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"GARCH optimization failed: {result.message}")
    omega, alpha, beta = result.x
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise ValueError("GARCH optimizer returned invalid parameters.")
    residuals, h = garch11_variance(result.x, scaled, mu, observed)
    last_shock = residuals[-1] ** 2 if observed[-1] else h[-1]
    next_variance = (omega + alpha * last_shock + beta * h[-1]) / 10000
    if not np.isfinite(next_variance) or next_variance <= 0:
        raise ValueError("GARCH returned an invalid forecast.")
    return {
        "mu": mu / 100, "omega": omega / 10000, "alpha": alpha, "beta": beta,
        "result": result, "residuals": residuals / 100,
        "conditional_variance": h / 10000, "next_day_variance": next_variance,
    }


def fit_har_rv(har_rv_features, target_log_variance=None, prediction_features=None):
    """OLS on explicit pairs; the one-argument form supports existing notebooks."""
    features = pd.DataFrame(har_rv_features, columns=HAR_RV_COLUMNS)
    if target_log_variance is None:
        features = features.dropna()
        target_log_variance = features["log_rv_1"].iloc[1:].to_numpy()
        prediction_features = features.iloc[[-1]]
        features = features.iloc[:-1]
    X = sm.add_constant(features, has_constant="add")
    model = sm.OLS(np.asarray(target_log_variance), X).fit()
    prediction = sm.add_constant(prediction_features, has_constant="add")
    return {
        "model": model, "params": model.params, "training_data": features,
        "next_day_log_realized_variance": float(model.predict(prediction).iloc[0]),
    }


def make_xgboost_regressor(**model_kwargs):
    return XGBRegressor(**(DEFAULT_XGBOOST_REGRESSOR_KWARGS | model_kwargs))


def fit_xgboost(supervised_data, feature_columns=HAR_RV_COLUMNS, **model_kwargs):
    """Both notebook and experiment callers train on log variance."""
    training = supervised_data.copy()
    target = "next_day_log_realized_variance"
    if target not in training:
        training[target] = np.log(training["next_day_realized_variance"])
    model = make_xgboost_regressor(**model_kwargs)
    model.fit(training[list(feature_columns)], training[target])
    return {"model": model, "feature_columns": list(feature_columns),
            "target_column": target, "training_data": training}
