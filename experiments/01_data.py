"""Experiment 0: build the datasets every other experiment reads.

Inputs (see data/README.md; supply these yourself, they are not in the repository):
    data/raw/SPY_clean_5min.parquet, data/raw/VIX_History.csv, data/raw/VIX9D_History.csv,
    data/raw/SPY EOD Options 2010-2023/spy_eod_YYYY.parquet
Outputs: data/interim/, data/processed/, data/metadata/, outputs/weekly/coverage/
"""
from _runner import Pipeline

p = Pipeline("01_data", __doc__)

# stage 1: 5-minute bars -> daily realized variance and HAR features
p.step("daily dataset", "run_data_pipeline.py")

# stage 2: validate the option files and build ATM implied volatility for the 7- and 14-day buckets
p.step("options coverage and ATM implied volatility", "run_options_coverage.py")

# stage 3: total-variance daily data (session plus overnight) and the weekly samples S7, S14 and L
p.step("weekly samples", "build_weekly_data.py")

# stage 4: check that the refactored code reproduces the stored daily results
p.step("reproduction check", "check_reproduction.py")
