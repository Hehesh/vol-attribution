from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import exchange_calendars as xcals

from .utils import compute_checksum, ensure_pipeline_dirs, log_message, resolve_pipeline_paths, utc_timestamp, write_json_file


EXPECTED_BARS_PER_DAY = 78


def build_daily_base_features(intraday: pd.DataFrame) -> pd.DataFrame:
    working = intraday.copy()
    working["datetime"] = pd.to_datetime(working["datetime"], errors="coerce")
    working = working.sort_values("datetime").reset_index(drop=True)
    working["date"] = working["datetime"].dt.normalize()

    records: list[dict[str, float | int | pd.Timestamp]] = []
    for trading_date, group in working.groupby("date", sort=True):
        opens = group["Open"].to_numpy(dtype=float)
        closes = group["Close"].to_numpy(dtype=float)

        log_returns = np.empty(len(group), dtype=float)
        log_returns[0] = np.log(closes[0] / opens[0])
        if len(group) > 1:
            log_returns[1:] = np.log(closes[1:] / closes[:-1])

        realized_variance = float(np.square(log_returns).sum())

        records.append(
            {
                "date": trading_date,
                "open_price": float(opens[0]),
                "close_price": float(closes[-1]),
                "traded_bars": int(len(group)),
                "daily_return": float(closes[-1] / opens[0] - 1.0),
                "realized_variance": realized_variance,
            }
        )

    daily = pd.DataFrame.from_records(records).sort_values("date").reset_index(drop=True)
    return daily


def build_features(
    validated_data: dict[str, Any],
    config: dict[str, Any],
    project_root: str | Path,
    log_path: str | Path | None = None,
) -> pd.DataFrame:
    paths = resolve_pipeline_paths(config, project_root)
    ensure_pipeline_dirs(paths)
    log_path = Path(log_path) if log_path is not None else None

    log_message("Building daily SPY features.", log_path)

    daily = build_daily_base_features(validated_data["intraday"])
    if daily.empty:
        raise ValueError("No daily observations remain after filtering the intraday SPY source data.")

    if daily["date"].duplicated().any():
        raise ValueError("Daily feature dataset contains duplicate dates.")
    if (daily["realized_variance"] <= 0).any():
        raise ValueError("Daily feature dataset contains nonpositive realized variance values.")

    daily["rv_1"] = daily["realized_variance"]
    calendar = xcals.get_calendar("XNYS", start=config["sample"]["start_date"], end=config["sample"]["end_date"])
    sessions = calendar.sessions_in_range(config["sample"]["start_date"], config["sample"]["end_date"]).tz_localize(None)
    calendar_variance = daily.set_index("date")["realized_variance"].reindex(sessions)
    # A missing market session invalidates windows that cross it, without filling.
    for window in (5, 22):
        daily[f"rv_{window}"] = daily["date"].map(calendar_variance.rolling(window, min_periods=window).mean())
    daily["log_rv_1"] = np.log(daily["rv_1"])
    daily["log_rv_5"] = np.log(daily["rv_5"])
    daily["log_rv_22"] = np.log(daily["rv_22"])

    interim = daily[
        [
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
    ].copy()
    processed = daily[
        [
            "date",
            "realized_variance",
            "log_rv_1",
            "log_rv_5",
            "log_rv_22",
            "daily_return",
        ]
    ].copy()

    interim.to_csv(paths.files["interim_dataset"], index=False)
    processed.to_csv(paths.files["processed_dataset"], index=False)
    report = validated_data["report"]
    report["processed_dataset"] = {
        "checksum_md5": compute_checksum(paths.files["processed_dataset"]),
        "row_count": len(processed),
        "missingness": processed.isna().sum().astype(int).to_dict(),
        "har_warmup_rows": 21,
        "har_usable_rows": int(processed["log_rv_22"].notna().sum()),
        "imputation": "none",
    }
    write_json_file(report, paths.files["validation_report"])

    partial_days = interim.loc[interim["traded_bars"] != EXPECTED_BARS_PER_DAY, ["date", "traded_bars"]].head(10)
    exclusions = {
        "generated_at": utc_timestamp(),
        "sample_window": {
            "start_date": config["sample"]["start_date"],
            "end_date": config["sample"]["end_date"],
        },
        "counts": {
            "raw_rows_read": int(len(validated_data["raw_intraday"])),
            "rows_in_sample_window": int(validated_data["rows_in_window"]),
            "rows_after_source_filter": int(len(validated_data["intraday"])),
            "trading_days": int(len(interim)),
            "days_with_full_78_bar_session": int((interim["traded_bars"] == EXPECTED_BARS_PER_DAY).sum()),
            "days_with_partial_session": int((interim["traded_bars"] != EXPECTED_BARS_PER_DAY).sum()),
            "har_usable_rows": int(interim[["log_rv_1", "log_rv_5", "log_rv_22"]].notna().all(axis=1).sum()),
        },
        "exclusions": {
            "rows_outside_sample_window": int(len(validated_data["raw_intraday"]) - validated_data["rows_in_window"]),
            "rows_excluded_for_source_mismatch": int(validated_data["rows_excluded_for_source"]),
            "partial_session_examples": [
                {
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "traded_bars": int(row["traded_bars"]),
                }
                for _, row in partial_days.iterrows()
            ],
        },
        "transformations": [
            f"Restricted SPY 5-minute bars to {config['sample']['start_date']} through {config['sample']['end_date']}, inclusive.",
            "Explicitly verified that all retained observations come from source == 'pitrading'.",
            "Computed daily_return as close_price_last / open_price_first - 1.",
            "Computed realized_variance as the within-day sum of squared log close-to-close returns, using log(first_close / first_open) for the first bar.",
            "Built the HAR-RV feature trio log_rv_1, log_rv_5, and log_rv_22 from realized-variance windows in data/interim.",
            "Left missing XNYS sessions empty when constructing rolling windows; crossing windows have NA features.",
            "Wrote the slim processed dataset to data/processed for downstream forecasting scripts.",
        ],
    }

    write_json_file(exclusions, paths.files["exclusions_transformations"])
    log_message(f"Wrote interim feature dataset to {paths.files['interim_dataset']}.", log_path)
    log_message(f"Wrote processed feature dataset to {paths.files['processed_dataset']}.", log_path)
    log_message(f"Wrote exclusions metadata to {paths.files['exclusions_transformations']}.", log_path)

    return interim
