from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import exchange_calendars as xcals


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "run_data_pipeline.py"
CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
RAW_PARQUET = REPO_ROOT / "data" / "raw" / "SPY_clean_5min.parquet"


def build_expected_daily(raw_path: Path) -> pd.DataFrame:
    raw = pd.read_parquet(raw_path)
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    raw["date"] = raw["datetime"].dt.normalize()
    raw = raw.loc[
        raw["date"].between(pd.Timestamp("2003-09-22"), pd.Timestamp("2022-03-04"), inclusive="both")
        & (raw["source"] == "pitrading")
    ].sort_values("datetime")

    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for trading_date, group in raw.groupby("date", sort=True):
        opens = group["Open"].to_numpy(dtype=float)
        closes = group["Close"].to_numpy(dtype=float)
        log_returns = np.empty(len(group), dtype=float)
        log_returns[0] = np.log(closes[0] / opens[0])
        if len(group) > 1:
            log_returns[1:] = np.log(closes[1:] / closes[:-1])

        realized_variance = float(np.square(log_returns).sum())
        rows.append(
            {
                "date": trading_date,
                "open_price": float(opens[0]),
                "close_price": float(closes[-1]),
                "traded_bars": int(len(group)),
                "daily_return": float(closes[-1] / opens[0] - 1.0),
                "realized_variance": realized_variance,
            }
        )

    daily = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    calendar = xcals.get_calendar("XNYS", start="2003-09-22", end="2022-03-04")
    sessions = calendar.sessions_in_range("2003-09-22", "2022-03-04")
    variance = daily.set_index("date")["realized_variance"].reindex(sessions)
    daily["log_rv_1"] = np.log(daily["realized_variance"])
    daily["log_rv_5"] = daily["date"].map(np.log(variance.rolling(5).mean()))
    daily["log_rv_22"] = daily["date"].map(np.log(variance.rolling(22).mean()))
    return daily


def test_pipeline_smoke() -> None:
    with TemporaryDirectory(prefix="thesis-data-pipeline-") as temp_dir:
        temp_root = Path(temp_dir)
        (temp_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (temp_root / "config").mkdir(parents=True, exist_ok=True)

        shutil.copy2(RAW_PARQUET, temp_root / "data" / "raw" / RAW_PARQUET.name)
        shutil.copy2(CONFIG_PATH, temp_root / "config" / CONFIG_PATH.name)

        result = subprocess.run(
            [sys.executable, str(RUNNER), str(temp_root / "config" / "data.yaml"), str(temp_root)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)

        processed_path = temp_root / "data" / "processed" / "daily_volatility_dataset.csv"
        interim_path = temp_root / "data" / "interim" / "aligned_daily_features.csv"
        source_metadata_path = temp_root / "data" / "metadata" / "source_metadata.json"
        validation_path = temp_root / "data" / "metadata" / "validation_report.json"
        exclusions_path = temp_root / "data" / "metadata" / "exclusions_and_transformations.json"
        log_path = temp_root / "outputs" / "logs" / "data_collection.log"

        for expected_path in [
            processed_path,
            interim_path,
            source_metadata_path,
            validation_path,
            exclusions_path,
            log_path,
        ]:
            if not expected_path.exists():
                raise FileNotFoundError(f"Missing expected pipeline output: {expected_path}")

        processed = pd.read_csv(processed_path, parse_dates=["date"])
        interim = pd.read_csv(interim_path, parse_dates=["date"])
        expected = build_expected_daily(temp_root / "data" / "raw" / RAW_PARQUET.name)

        expected_processed_columns = [
            "date",
            "realized_variance",
            "log_rv_1",
            "log_rv_5",
            "log_rv_22",
            "daily_return",
        ]
        expected_interim_columns = [
            "date",
            "open_price",
            "close_price",
            "traded_bars",
            "realized_variance",
            "log_rv_1",
            "log_rv_5",
            "log_rv_22",
            "daily_return",
        ]

        if list(processed.columns) != expected_processed_columns:
            raise AssertionError(f"Unexpected processed columns: {processed.columns.tolist()}")
        if list(interim.columns) != expected_interim_columns:
            raise AssertionError(f"Unexpected interim columns: {interim.columns.tolist()}")

        if len(processed) != 4645 or len(interim) != 4645:
            raise AssertionError("Expected 4,645 trading days in the processed and interim datasets.")
        if processed["date"].duplicated().any() or interim["date"].duplicated().any():
            raise AssertionError("Pipeline output contains duplicate dates.")

        if processed["date"].min().strftime("%Y-%m-%d") != "2003-09-22":
            raise AssertionError("Processed dataset start date is incorrect.")
        if processed["date"].max().strftime("%Y-%m-%d") != "2022-03-04":
            raise AssertionError("Processed dataset end date is incorrect.")

        np.testing.assert_allclose(processed["realized_variance"], expected["realized_variance"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(processed["daily_return"], expected["daily_return"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(interim["open_price"], expected["open_price"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(interim["close_price"], expected["close_price"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(interim["traded_bars"], expected["traded_bars"])
        np.testing.assert_allclose(processed["log_rv_1"], np.log(processed["realized_variance"]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(interim["log_rv_1"], expected["log_rv_1"], rtol=0, atol=1e-12)

        if interim.loc[:3, "log_rv_5"].notna().any():
            raise AssertionError("HAR(5) should be NA during the first four rows.")
        np.testing.assert_allclose(interim["log_rv_5"], expected["log_rv_5"], equal_nan=True)
        if interim.loc[:20, "log_rv_22"].notna().any():
            raise AssertionError("HAR(22) should be NA during the first twenty-one rows.")
        np.testing.assert_allclose(interim["log_rv_22"], expected["log_rv_22"], equal_nan=True)

        with source_metadata_path.open("r", encoding="utf-8") as handle:
            source_metadata = json.load(handle)
        source_entry = source_metadata["sources"]["spy_5min_intraday"]
        if source_entry["allowed_source"] != "pitrading":
            raise AssertionError("Source metadata should document the allowed pitrading source.")
        if source_entry["row_count"] != 460434:
            raise AssertionError("Source metadata should reflect the raw parquet row count.")

        with validation_path.open("r", encoding="utf-8") as handle:
            validation_report = json.load(handle)
        if validation_report["errors"]:
            raise AssertionError("Validation report should not contain errors for the provided SPY parquet.")
        if validation_report["calendar"]["missing_sessions"] != ["2007-01-30"]:
            raise AssertionError("Calendar audit must identify the missing source session.")
        if validation_report["processed_dataset"]["checksum_md5"] is None:
            raise AssertionError("Processed checksum is missing.")
        if validation_report["source_filter"] != {"column": "source", "value": "pitrading"}:
            raise AssertionError("Validation report should record the enforced pitrading source filter.")
        if validation_report["filtered_summary"]["row_count"] != 359495:
            raise AssertionError("Validation report filtered row count is incorrect.")

        with exclusions_path.open("r", encoding="utf-8") as handle:
            exclusions = json.load(handle)
        if exclusions["counts"]["trading_days"] != 4645:
            raise AssertionError("Exclusions report trading-day count is incorrect.")
        if exclusions["counts"]["har_usable_rows"] != 4603:
            raise AssertionError("Exclusions report HAR usable row count is incorrect.")
        if exclusions["counts"]["days_with_partial_session"] <= 0:
            raise AssertionError("Exclusions report should record partial sessions from the raw data.")


def main() -> None:
    test_pipeline_smoke()
    print("Data pipeline smoke test passed.")


if __name__ == "__main__":
    main()
