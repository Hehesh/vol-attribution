"""Build the total-variance daily dataset, daily implied volatility and weekly supervised rows.

Run scripts/run_options_coverage.py first (it writes the per-expiry ATM table). The original processed
dataset is not rewritten; this script checks that its session-variance construction reproduces it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.options import bucket_iv, load_cboe_close
from src.data.utils import compute_checksum, read_pipeline_config
from src.data.weekly import SAMPLES, VARIANCES, daily_variance_components, har_dataset, sample_rows, weekly_rows
from src.forecasting import load_forecasting_data


def main():
    config = read_pipeline_config(ROOT / "config/data.yaml")
    implied_cfg, weekly, files = config["implied"], config["weekly"], config["weekly_files"]
    raw = ROOT / config["paths"]["raw_dir"]
    interim = ROOT / config["paths"]["interim_dir"]
    processed = ROOT / config["paths"]["processed_dir"]

    intraday = pd.read_parquet(raw / config["files"]["intraday_parquet"])
    intraday = intraday[intraday["source"] == config["sources"]["allowed_source"]]
    start, end = config["sample"]["start_date"], config["sample"]["end_date"]
    components = daily_variance_components(intraday, start, end)
    components.to_csv(interim / files["daily_variance"], index=False)

    original = pd.read_csv(processed / config["files"]["processed_dataset"], parse_dates=["date"])
    session = har_dataset(components, "session")
    pd.testing.assert_frame_equal(session[original.columns], original, check_dtype=False, check_exact=False, rtol=1e-12, atol=0)
    total_path = processed / files["daily_total_dataset"]
    har_dataset(components, "total").to_csv(total_path, index=False)

    table = pd.read_csv(interim / files["atm_iv_by_expiry"], parse_dates=["date", "expiry"])
    buckets = {k: tuple(v) for k, v in implied_cfg["dte_buckets"].items()}
    iv = bucket_iv(table, buckets)
    vix9d = load_cboe_close(raw / implied_cfg["vix9d_file"], "vix9d") / 100
    vix = load_cboe_close(raw / implied_cfg["vix_file"], "vix")
    daily_implied = pd.concat([iv, vix9d, vix], axis=1, join="outer").sort_index().loc[start:end]
    daily_implied.rename_axis("date").to_csv(processed / files["daily_implied"])

    dataset = {"session": processed / config["files"]["processed_dataset"], "total": total_path}
    for variance in VARIANCES:
        rows = weekly_rows(load_forecasting_data(dataset[variance]), daily_implied, weekly["end_date"])
        for sample in SAMPLES:
            part = sample_rows(rows, sample, weekly["start_date"], weekly["long_start_date"])
            path = processed / files["weekly_rows_pattern"].format(sample=sample, variance=variance)
            part.to_csv(path, index=False)
            train = (part["target_date"] <= weekly["train_end"]).sum()
            test = (part["feature_date"] >= weekly["test_origin_start"]).sum()
            print(f"{sample:3s} {variance:7s}: rows {len(part)}, pre-2017 training {train}, test origins {test}, "
                  f"first {part.feature_date.min().date()}, last {part.feature_date.max().date()}")

    share = components.assign(year=components.date.dt.year, on=components.overnight_return ** 2)
    share = share.dropna(subset=["total_variance"]).groupby("year")[["on", "total_variance"]].sum()
    print("\nOvernight share of total variance by year\n", (share["on"] / share["total_variance"]).round(3).to_string())
    print(f"\nmissing total variance days: {int(components.total_variance.isna().sum())}")
    print("original processed dataset reproduced; checksum", compute_checksum(processed / config["files"]["processed_dataset"]))


if __name__ == "__main__":
    main()
