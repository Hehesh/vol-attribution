"""Chronological next-day forecasts and notebook-compatible entrypoints."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import exchange_calendars as xcals

from src.conversion import log_smearing
from src.models import HAR_RV_COLUMNS, fit_garch11, fit_har_rv, fit_xgboost

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = REPO_ROOT / "data/processed/daily_volatility_dataset.csv"
MODELS = ("HAR", "GARCH", "XGBoost")


def load_forecasting_data(dataset_path=DEFAULT_DATASET_PATH):
    data = pd.read_csv(dataset_path, parse_dates=["date"])
    if data["date"].duplicated().any() or not data["date"].is_monotonic_increasing:
        raise ValueError("Forecasting dates must be unique and ordered.")
    calendar = xcals.get_calendar("XNYS", start=data.date.min(), end=data.date.max())
    sessions = calendar.sessions_in_range(data.date.min(), data.date.max()).tz_localize(None)
    # Empty sessions are retained as slots, so neither model class compresses time.
    return data.set_index("date").reindex(sessions).rename_axis("date").reset_index()


def losses(actual, predicted):
    """QLIKE on variance, squared error on log variance; no clipping."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()) or (actual <= 0).any() or (predicted <= 0).any():
        raise ValueError("Losses require finite positive variances.")
    log_ratio = np.log(actual) - np.log(predicted)
    return np.expm1(log_ratio) - log_ratio, log_ratio ** 2


def prepare_supervised_forecasting_data(data, feature_columns=None):
    columns = HAR_RV_COLUMNS if feature_columns is None else list(feature_columns)
    pairs = data[["date", *columns]].rename(columns={"date": "feature_date"}).copy()
    pairs["feature_position"] = np.arange(len(data))
    pairs["input_start_position"] = pairs["feature_position"] - 21
    pairs["input_start_date"] = data["date"].shift(21)
    pairs["target_position"] = pairs["feature_position"] + 1
    pairs["target_date"] = data["date"].shift(-1)
    pairs["next_day_realized_variance"] = data["realized_variance"].shift(-1)
    pairs["next_day_log_realized_variance"] = np.log(pairs["next_day_realized_variance"])
    return pairs.dropna(subset=[*columns, "input_start_date", "target_date", "next_day_log_realized_variance"])


def delete_overlapping_examples(training, block_start, block_end):
    """Keep only pairs whose entire original input/target interval misses B."""
    overlaps = (training["input_start_position"] <= block_end) & (training["target_position"] >= block_start)
    return training.loc[~overlaps]


def forecast_origin(data, supervised, target_position, model, deleted_block=None,
                    feature_columns=None, smear=False, **model_kwargs):
    """Fit through origin t and forecast t+1. Positions never change on deletion."""
    columns = HAR_RV_COLUMNS if feature_columns is None else list(feature_columns)
    origin = target_position - 1
    start = perf_counter()
    params = {}
    if model == "GARCH":
        returns = data["daily_return"].iloc[:target_position].to_numpy()
        observed = np.isfinite(returns)
        if deleted_block is not None:
            a, b = deleted_block
            observed[a:b + 1] = False
        fit = fit_garch11(returns, observed)
        predicted = fit["next_day_variance"]
        count = int(observed.sum())
        params = {k: float(fit[k]) for k in ("mu", "omega", "alpha", "beta")}
    else:
        training = supervised.loc[supervised["target_position"] <= origin]
        if deleted_block is not None:
            training = delete_overlapping_examples(training, *deleted_block)
        prediction = data.iloc[[origin]][columns]
        count = len(training)
        if model == "HAR":
            fit = fit_har_rv(training[HAR_RV_COLUMNS], training["next_day_log_realized_variance"], prediction)
            log_prediction = fit["next_day_log_realized_variance"]
            params = {"const": float(fit["params"]["const"])}
            params.update({f"beta_{k}": float(fit["params"][k]) for k in HAR_RV_COLUMNS})
            if smear:
                fitted = (params["const"] + training[HAR_RV_COLUMNS].to_numpy(float)
                          @ np.array([params[f"beta_{k}"] for k in HAR_RV_COLUMNS]))
                log_prediction += log_smearing(training["next_day_log_realized_variance"], fitted)
        elif model == "XGBoost":
            fit = fit_xgboost(training, columns, **model_kwargs)
            log_prediction = float(fit["model"].predict(prediction)[0])
            if smear:
                log_prediction += log_smearing(training["next_day_log_realized_variance"],
                                               fit["model"].predict(training[columns]))
        else:
            raise ValueError(f"Unknown model: {model}")
        predicted = float(np.exp(log_prediction))
    fit_seconds = perf_counter() - start
    actual = float(data.iloc[target_position]["realized_variance"])
    qlike, mse = losses(actual, predicted)
    return {
        "model": model, "origin_date": data.iloc[origin]["date"],
        "target_date": data.iloc[target_position]["date"],
        "actual_variance": actual, "predicted_variance": float(predicted),
        "actual_log_variance": float(np.log(actual)), "predicted_log_variance": float(np.log(predicted)),
        "training_rows": count, "qlike": float(qlike), "log_variance_squared_error": float(mse),
        "fit_seconds": fit_seconds, **params,
    }


def expanding_forecasts(data, start_date, end_date, models=MODELS, feature_columns=None, **model_kwargs):
    supervised = prepare_supervised_forecasting_data(data, feature_columns)
    positions = np.flatnonzero(data["date"].between(pd.Timestamp(start_date), pd.Timestamp(end_date)))
    if len(positions) == 0 or positions[0] < 24:
        raise ValueError("The forecast window needs dates with earlier complete training examples.")
    rows = []
    for model in models:
        for number, position in enumerate(positions):
            rows.append(forecast_origin(data, supervised, int(position), model,
                                        feature_columns=feature_columns, **model_kwargs))
            if (number + 1) % 100 == 0:
                print(f"  {model}: {number + 1}/{len(positions)} forecast days", flush=True)
    return pd.DataFrame(rows)


def summarize_forecasts(forecasts):
    return forecasts.groupby("model", sort=False).agg(
        forecast_days=("target_date", "size"), qlike=("qlike", "mean"),
        log_variance_mse=("log_variance_squared_error", "mean"), fit_seconds=("fit_seconds", "sum"),
    ).reset_index()


# These column names remain compatible with the exploratory notebooks.
def forecast_har_rv(start_date, end_date, dataset_path=DEFAULT_DATASET_PATH):
    f = expanding_forecasts(load_forecasting_data(dataset_path), start_date, end_date, models=("HAR",))
    f["date"] = f["target_date"].dt.strftime("%Y-%m-%d")
    f = f.rename(columns={"predicted_log_variance": "forecast_log_variance", "actual_log_variance": "log_realized_variance"})
    return f[["date", "forecast_log_variance", "log_realized_variance", "training_rows", "const",
              "beta_log_rv_1", "beta_log_rv_5", "beta_log_rv_22"]]


def forecast_garch11(start_date, end_date, dataset_path=DEFAULT_DATASET_PATH):
    f = expanding_forecasts(load_forecasting_data(dataset_path), start_date, end_date, models=("GARCH",))
    f["date"] = f["target_date"].dt.strftime("%Y-%m-%d")
    f["optimization_success"] = True
    f = f.rename(columns={"predicted_variance": "forecast_conditional_variance", "actual_variance": "realized_variance"})
    return f[["date", "forecast_conditional_variance", "realized_variance", "training_rows",
              "mu", "omega", "alpha", "beta", "optimization_success"]]


def forecast_xgboost(start_date, end_date, dataset_path=DEFAULT_DATASET_PATH, feature_columns=None, **model_kwargs):
    f = expanding_forecasts(load_forecasting_data(dataset_path), start_date, end_date, models=("XGBoost",),
                            feature_columns=feature_columns, **model_kwargs)
    f["date"] = f["target_date"].dt.strftime("%Y-%m-%d")
    f = f.rename(columns={"predicted_variance": "forecast_realized_variance", "actual_variance": "realized_variance"})
    return f[["date", "forecast_realized_variance", "realized_variance", "training_rows"]]
