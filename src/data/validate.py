from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import exchange_calendars as xcals

from .build_features import EXPECTED_BARS_PER_DAY, build_daily_base_features
from .utils import ensure_pipeline_dirs, log_message, resolve_pipeline_paths, top_records, utc_timestamp, write_json_file


REQUIRED_COLUMNS = {"datetime", "Open", "High", "Low", "Close", "Volume", "source"}
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


def make_issue(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    issue: dict[str, Any] = {"code": code, "message": message}
    if details:
        issue["details"] = details
    return issue


def validate_data(
    collected_data: dict[str, Any],
    config: dict[str, Any],
    project_root: str | Path,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    paths = resolve_pipeline_paths(config, project_root)
    ensure_pipeline_dirs(paths)
    log_path = Path(log_path) if log_path is not None else None

    log_message("Validating SPY intraday source data.", log_path)

    raw_intraday = collected_data["intraday"].copy()
    report: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "sample_window": {
            "start_date": config["sample"]["start_date"],
            "end_date": config["sample"]["end_date"],
        },
        "source_filter": {
            "column": "source",
            "value": config["sources"]["allowed_source"],
        },
        "raw_summary": {
            "row_count": int(len(raw_intraday)),
            "column_names": list(raw_intraday.columns),
        },
        "filtered_summary": {},
        "errors": [],
        "warnings": [],
        "extreme_flags": {},
    }

    missing_columns = sorted(REQUIRED_COLUMNS.difference(raw_intraday.columns))
    if missing_columns:
        report["errors"].append(
            make_issue(
                "missing_required_columns",
                "Intraday parquet is missing required columns.",
                {"missing_columns": missing_columns},
            )
        )
        write_json_file(report, paths.files["validation_report"])
        raise ValueError(
            f"Validation failed: missing required columns in intraday parquet: {', '.join(missing_columns)}."
        )

    raw_intraday["datetime"] = pd.to_datetime(raw_intraday["datetime"], errors="coerce")
    report["raw_summary"]["timestamps_ordered_before_sort"] = bool(raw_intraday["datetime"].is_monotonic_increasing)
    if not report["raw_summary"]["timestamps_ordered_before_sort"]:
        report["warnings"].append(make_issue("timestamps_reordered", "Raw timestamps were unordered; sorted before aggregation."))
    raw_intraday = raw_intraday.sort_values("datetime").reset_index(drop=True)
    raw_intraday["date"] = raw_intraday["datetime"].dt.normalize()

    report["raw_summary"].update(
        {
            "datetime_start": raw_intraday["datetime"].min().strftime("%Y-%m-%d %H:%M:%S"),
            "datetime_end": raw_intraday["datetime"].max().strftime("%Y-%m-%d %H:%M:%S"),
            "source_counts": {
                str(source): int(count)
                for source, count in raw_intraday["source"].value_counts(dropna=False).sort_index().items()
            },
        }
    )

    if raw_intraday["datetime"].isna().any():
        report["errors"].append(
            make_issue(
                "invalid_datetimes",
                "Intraday parquet contains unparseable datetimes.",
                {"count": int(raw_intraday["datetime"].isna().sum())},
            )
        )

    for column in PRICE_COLUMNS:
        invalid_count = int(((~np.isfinite(raw_intraday[column])) | raw_intraday[column].isna()).sum())
        if invalid_count > 0:
            report["errors"].append(
                make_issue(
                    f"{column.lower()}_missing_or_nonfinite",
                    f"Column {column} contains missing or non-finite values.",
                    {"count": invalid_count},
                )
            )

    volume_invalid_count = int(((~np.isfinite(raw_intraday["Volume"])) | raw_intraday["Volume"].isna()).sum())
    if volume_invalid_count > 0:
        report["errors"].append(
            make_issue(
                "volume_missing_or_nonfinite",
                "Column Volume contains missing or non-finite values.",
                {"count": volume_invalid_count},
            )
        )

    if report["errors"]:
        write_json_file(report, paths.files["validation_report"])
        raise ValueError(
            f"Validation failed with {len(report['errors'])} error(s). Inspect {paths.files['validation_report']}."
        )

    start_date = pd.Timestamp(config["sample"]["start_date"])
    end_date = pd.Timestamp(config["sample"]["end_date"])
    allowed_source = config["sources"]["allowed_source"]

    in_window = raw_intraday["date"].between(start_date, end_date, inclusive="both")
    rows_in_window = int(in_window.sum())
    window_intraday = raw_intraday.loc[in_window].copy()
    if window_intraday.empty:
        report["errors"].append(
            make_issue("empty_sample_window", "No intraday rows fall within the configured sample window.")
        )

    unexpected_source = window_intraday.loc[window_intraday["source"] != allowed_source].copy()
    if not unexpected_source.empty:
        report["warnings"].append(
            make_issue(
                "unexpected_source_values",
                "Excluded sample-window rows from sources other than pitrading.",
                {
                    "count": int(len(unexpected_source)),
                    "source_counts": {
                        str(source): int(count)
                        for source, count in unexpected_source["source"].value_counts(dropna=False).sort_index().items()
                    },
                    "examples": unexpected_source["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").head(10).tolist(),
                },
            )
        )

    filtered_intraday = window_intraday.loc[window_intraday["source"] == allowed_source].copy()
    if filtered_intraday.empty:
        report["errors"].append(
            make_issue("empty_source_filter", "No rows remain after applying the required source filter.")
        )

    duplicate_timestamps = filtered_intraday.loc[filtered_intraday["datetime"].duplicated(), "datetime"]
    if not duplicate_timestamps.empty:
        report["errors"].append(
            make_issue(
                "duplicate_timestamps",
                "Filtered intraday data contains duplicate timestamps.",
                {
                    "count": int(duplicate_timestamps.nunique()),
                    "examples": duplicate_timestamps.dt.strftime("%Y-%m-%d %H:%M:%S").head(10).tolist(),
                },
            )
        )

    nonpositive_prices = filtered_intraday.loc[(filtered_intraday[PRICE_COLUMNS] <= 0).any(axis=1)]
    if not nonpositive_prices.empty:
        report["errors"].append(
            make_issue(
                "nonpositive_prices",
                "Filtered intraday data contains nonpositive OHLC prices.",
                {
                    "count": int(len(nonpositive_prices)),
                    "examples": nonpositive_prices["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").head(10).tolist(),
                },
            )
        )

    invalid_high_low = filtered_intraday.loc[filtered_intraday["High"] < filtered_intraday["Low"]]
    if not invalid_high_low.empty:
        report["errors"].append(
            make_issue(
                "invalid_high_low",
                "Filtered intraday data contains bars where High < Low.",
                {
                    "count": int(len(invalid_high_low)),
                    "examples": invalid_high_low["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").head(10).tolist(),
                },
            )
        )

    outside_range = filtered_intraday.loc[
        (filtered_intraday["Open"] < filtered_intraday["Low"])
        | (filtered_intraday["Open"] > filtered_intraday["High"])
        | (filtered_intraday["Close"] < filtered_intraday["Low"])
        | (filtered_intraday["Close"] > filtered_intraday["High"])
    ]
    if not outside_range.empty:
        report["errors"].append(
            make_issue(
                "open_close_outside_range",
                "Filtered intraday data contains bars where Open or Close lies outside [Low, High].",
                {
                    "count": int(len(outside_range)),
                    "examples": outside_range["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").head(10).tolist(),
                },
            )
        )

    daily = build_daily_base_features(filtered_intraday)
    calendar = xcals.get_calendar("XNYS", start=start_date, end=end_date)
    expected_dates = calendar.sessions_in_range(start_date, end_date).tz_localize(None)
    observed_dates = pd.DatetimeIndex(daily["date"])
    missing_dates = expected_dates.difference(observed_dates)
    unexpected_dates = observed_dates.difference(expected_dates)
    report["calendar"] = {
        "name": "XNYS", "expected_sessions": len(expected_dates),
        "missing_sessions": missing_dates.strftime("%Y-%m-%d").tolist(),
        "unexpected_sessions": unexpected_dates.strftime("%Y-%m-%d").tolist(),
        "forward_filled": False,
    }
    if len(missing_dates):
        report["warnings"].append(make_issue("missing_sessions", "Missing XNYS sessions remain empty; model timelines preserve them and overlapping supervised examples are excluded."))
    if len(unexpected_dates):
        report["errors"].append(make_issue("session_coverage", "Daily dates do not match XNYS sessions; no filling is performed."))
    daily_values = daily[["realized_variance", "daily_return"]]
    report["daily_missingness"] = daily_values.isna().sum().astype(int).to_dict()
    if not np.isfinite(daily_values.to_numpy()).all() or (daily["realized_variance"] <= 0).any():
        report["errors"].append(make_issue("invalid_daily_values", "Daily returns/variance must be finite and variance positive."))
    partial_days = daily.loc[daily["traded_bars"] != EXPECTED_BARS_PER_DAY, ["date", "traded_bars"]]
    if not partial_days.empty:
        report["warnings"].append(
            make_issue(
                "partial_trading_days",
                "Some trading days contain fewer than 78 observed 5-minute bars; realized variance still uses the observed sequence.",
                {
                    "count": int(len(partial_days)),
                    "examples": [
                        {
                            "date": row["date"].strftime("%Y-%m-%d"),
                            "traded_bars": int(row["traded_bars"]),
                        }
                        for _, row in partial_days.head(10).iterrows()
                    ],
                },
            )
        )

    report["filtered_summary"] = {
        "row_count": int(len(filtered_intraday)),
        "trading_days": int(filtered_intraday["date"].nunique()),
        "start_date": filtered_intraday["date"].min().strftime("%Y-%m-%d"),
        "end_date": filtered_intraday["date"].max().strftime("%Y-%m-%d"),
        "source_counts": {
            str(source): int(count)
            for source, count in filtered_intraday["source"].value_counts(dropna=False).sort_index().items()
        },
        "rows_in_sample_window": rows_in_window,
        "rows_excluded_for_source_mismatch": int(len(window_intraday) - len(filtered_intraday)),
        "daily_bar_count_summary": {
            "min": int(daily["traded_bars"].min()),
            "median": float(daily["traded_bars"].median()),
            "mean": float(daily["traded_bars"].mean()),
            "max": int(daily["traded_bars"].max()),
        },
    }
    report["extreme_flags"] = {
        "daily_return": top_records(daily, "daily_return", absolute=True),
        "realized_variance": top_records(daily, "realized_variance", absolute=False),
    }

    write_json_file(report, paths.files["validation_report"])
    log_message(f"Wrote validation report to {paths.files['validation_report']}.", log_path)

    if report["errors"]:
        raise ValueError(
            f"Validation failed with {len(report['errors'])} error(s). Inspect {paths.files['validation_report']}."
        )

    return {
        "raw_intraday": raw_intraday,
        "intraday": filtered_intraday,
        "report": report,
        "rows_in_window": rows_in_window,
        "rows_excluded_for_source": int(len(window_intraday) - len(filtered_intraday)),
    }
