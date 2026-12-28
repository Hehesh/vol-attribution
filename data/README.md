# Data

No data files are kept in version control. Place the raw inputs below in `data/raw/`, then build the derived files. Settings, including file names, are in `config/data.yaml`.

## Raw inputs (supply these yourself)

| Path | Content |
|---|---|
| `raw/SPY_clean_5min.parquet` | SPY 5-minute bars with columns `datetime, Open, High, Low, Close, Volume, source`; only rows with `source == "pitrading"` are used (HF Data Library, documentation URL in the config) | everything | `53b68a63eb55d7597c59587b4128a8cc` |
| `raw/VIX_History.csv` | Cboe-format daily history: `DATE` (mm/dd/yyyy), `OPEN, HIGH, LOW, CLOSE` | regime experiments, weekly work | `b8736c2a8a447dcc1fbb16eb092037f3` |
| `raw/VIX9D_History.csv` | Same format, from 2011-01-04 | weekly work | `65b7c184bb67061ee1487c2d741fb288` |
| `raw/SPY EOD Options 2010-2023/spy_eod_YYYY.parquet` | One file per year, 2010-2023, of end-of-day SPY option chains (quote and expiry dates, underlying price, strike, call and put bid, ask and implied volatility) | weekly work | recorded in `metadata/weekly_source_metadata.json` after step 2 |

The origin of the `pitrading` bars is not established and is no longer accessible through HF Data Library. Prior documentation is available through the Wayback Machine at this [link](https://web.archive.org/web/20260912062717/https://hfdatalibrary.com/pages/dictionary). The site may redirect users to a login page, so disable JavaScript. 

## Build the derived files

Run from the project root, in this order:

```sh
python scripts/run_data_pipeline.py      # interim/aligned_daily_features.csv, processed/daily_volatility_dataset.csv, metadata/
python scripts/run_options_coverage.py   # interim/spy_atm_iv_by_expiry.csv, outputs/weekly/coverage/
python scripts/build_weekly_data.py      # total-variance daily data, daily implied volatility, weekly samples
```

| Folder | Contents |
|---|---|
| `raw/` | inputs above |
| `interim/` | aligned daily features, daily variance components, ATM implied volatility by expiry |
| `processed/` | datasets the experiments read |
| `metadata/` | source records, checksums and validation reports written by the scripts |
