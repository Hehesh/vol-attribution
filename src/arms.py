"""The experimental arms of the weekly and total-variance extension: datasets, information sets and settings.

An arm is (horizon, variance definition, sample, information set, model). Every script resolves arms through
this module so that the window, regime and block experiments share one definition.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.utils import read_pipeline_config
from src.data.weekly import load_weekly_rows
from src.forecasting import load_forecasting_data
from src.models import HAR_RV_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = read_pipeline_config(ROOT / "config/data.yaml")
WEEKLY = CONFIG["weekly"]
PROCESSED = ROOT / CONFIG["paths"]["processed_dir"]

MODELS = ("HAR", "XGBoost")
VARIANCES_ALL = ("total", "session")       # total is primary
INFO_SETS = {"rv": (), "vix9d": ("log_vix9d",), "iv7": ("log_iv7",), "iv14": ("log_iv14",),
             "vix9dlag": ("log_vix9d_lag",), "vix9d+iv7": ("log_vix9d", "log_iv7")}
# Information sets that are defined for each sample (a signal must be observed on every row of the sample).
SAMPLE_INFO = {"S7": ("rv", "vix9d", "iv7", "vix9dlag", "vix9d+iv7"), "S14": ("rv", "vix9d", "iv7", "iv14"), "L": ("rv",)}
WEEKLY_RULES = {"expanding": None, **{f"roll{w}": w for w in WEEKLY["windows"]}}
WEEKLY_MIN_ROWS = 20        # regime game: smallest coalition that is fitted rather than replaced by the naive forecast
WEEKLY_NAIVE = "log_rv_5"   # that naive log forecast


def columns_for(info: str) -> list[str]:
    return [*HAR_RV_COLUMNS, *INFO_SETS[info]]


def check_arm(sample: str, info: str):
    if info not in SAMPLE_INFO[sample]:
        raise ValueError(f"Information set {info!r} is not defined on sample {sample!r}: {SAMPLE_INFO[sample]}")


def daily_path(variance: str) -> Path:
    if variance == "session":
        return PROCESSED / CONFIG["files"]["processed_dataset"]
    if variance == "total":
        return PROCESSED / CONFIG["weekly_files"]["daily_total_dataset"]
    raise ValueError(variance)


def load_daily(variance: str) -> pd.DataFrame:
    return load_forecasting_data(daily_path(variance))


def load_weekly(sample: str, variance: str) -> pd.DataFrame:
    return load_weekly_rows(PROCESSED / CONFIG["weekly_files"]["weekly_rows_pattern"].format(sample=sample, variance=variance))


def arm_tag(horizon: str, variance: str, sample: str, info: str, model: str) -> str:
    stem = f"daily_{variance}" if horizon == "daily" else f"weekly_{variance}_{sample}_{info}"
    return f"{stem}_{model}"
