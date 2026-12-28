from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_RUNNER = REPO_ROOT / "scripts" / "run_data_pipeline.py"
CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
RAW_PARQUET = REPO_ROOT / "data" / "raw" / "SPY_clean_5min.parquet"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecasting import (
    forecast_garch11,
    forecast_har_rv,
    forecast_xgboost,
    load_forecasting_data,
    prepare_supervised_forecasting_data,
)


def main() -> None:
    with TemporaryDirectory(prefix="thesis-forecasting-") as temp_dir:
        temp_root = Path(temp_dir)
        (temp_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (temp_root / "config").mkdir(parents=True, exist_ok=True)

        shutil.copy2(RAW_PARQUET, temp_root / "data" / "raw" / RAW_PARQUET.name)
        shutil.copy2(CONFIG_PATH, temp_root / "config" / CONFIG_PATH.name)

        result = subprocess.run(
            [sys.executable, str(PIPELINE_RUNNER), str(temp_root / "config" / "data.yaml"), str(temp_root)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)

        dataset_path = temp_root / "data" / "processed" / "daily_volatility_dataset.csv"

        har_forecasts = forecast_har_rv("2004-02-02", "2004-02-06", dataset_path)
        expected_har_columns = [
            "date",
            "forecast_log_variance",
            "log_realized_variance",
            "training_rows",
            "const",
            "beta_log_rv_1",
            "beta_log_rv_5",
            "beta_log_rv_22",
        ]
        if list(har_forecasts.columns) != expected_har_columns:
            raise AssertionError(f"Unexpected HAR-RV forecast columns: {har_forecasts.columns.tolist()}")
        if len(har_forecasts) != 5:
            raise AssertionError("Expected five HAR-RV forecast rows for the requested test window.")
        numeric_har = har_forecasts.drop(columns=["date"])
        if not np.isfinite(numeric_har.to_numpy(dtype=float)).all():
            raise AssertionError("HAR-RV forecast output contains missing or non-finite values.")

        garch_forecasts = forecast_garch11("2004-02-10", "2004-02-12", dataset_path)
        expected_garch_columns = [
            "date",
            "forecast_conditional_variance",
            "realized_variance",
            "training_rows",
            "mu",
            "omega",
            "alpha",
            "beta",
            "optimization_success",
        ]
        if list(garch_forecasts.columns) != expected_garch_columns:
            raise AssertionError(f"Unexpected GARCH forecast columns: {garch_forecasts.columns.tolist()}")
        if len(garch_forecasts) != 3:
            raise AssertionError("Expected three GARCH forecast rows for the requested test window.")
        if not garch_forecasts["optimization_success"].all():
            raise AssertionError("GARCH optimizer should succeed for the smoke-test window.")

        forecasting_data = load_forecasting_data(dataset_path)
        supervised = prepare_supervised_forecasting_data(forecasting_data)
        alignment_row = supervised.loc[supervised["target_date"] == pd.Timestamp("2004-02-09")].iloc[0]
        if alignment_row["feature_date"] != pd.Timestamp("2004-02-06"):
            raise AssertionError("Expected the 2004-02-09 target to use 2004-02-06 features.")

        xgb_forecasts = forecast_xgboost("2004-02-09", "2004-02-11", dataset_path)
        expected_xgb_columns = [
            "date",
            "forecast_realized_variance",
            "realized_variance",
            "training_rows",
        ]
        if list(xgb_forecasts.columns) != expected_xgb_columns:
            raise AssertionError(f"Unexpected XGBoost forecast columns: {xgb_forecasts.columns.tolist()}")
        if len(xgb_forecasts) != 3:
            raise AssertionError("Expected three XGBoost forecast rows for the requested test window.")
        if xgb_forecasts.loc[0, "date"] != "2004-02-09":
            raise AssertionError("Expected the first XGBoost forecast date to be 2004-02-09.")
        if not np.isfinite(xgb_forecasts[["forecast_realized_variance", "realized_variance"]].to_numpy(dtype=float)).all():
            raise AssertionError("XGBoost forecast output contains missing or non-finite values.")

    print("Forecasting smoke test passed.")


if __name__ == "__main__":
    main()
