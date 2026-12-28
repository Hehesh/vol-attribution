"""Validate the SPY option files for the 7-day and 14-day maturity buckets.

Writes the per-expiry ATM implied-volatility table to data/interim and coverage reports to
outputs/weekly/coverage/. No forecast is fitted and no forecast loss is computed here.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.options import atm_iv_table, bucket_iv, load_cboe_close, load_option_year, option_paths, usable_quote
from src.data.utils import compute_checksum, read_pipeline_config, utc_timestamp, write_json_file
from src.data.weekly import week_end_sessions


def _one_year(args):
    year, path, buckets, max_distance, day_count, max_spread = args
    chain = load_option_year(path)
    near = chain[(np.abs(chain["strike"] / chain["spot"] - 1) <= max_distance) & chain["dte"].between(5, 16)]
    quotes = {"year": year, "near_atm_rows_5_16dte": len(near),
              "share_call_unusable": float(1 - usable_quote(near.c_bid, near.c_ask, max_spread).mean()),
              "share_put_unusable": float(1 - usable_quote(near.p_bid, near.p_ask, max_spread).mean())}
    return year, atm_iv_table(chain, buckets, max_distance, day_count, max_spread), chain.attrs["quote_dates"], quotes


def main():
    config = read_pipeline_config(ROOT / "config/data.yaml")
    implied, weekly = config["implied"], config["weekly"]
    buckets = {k: tuple(v) for k, v in implied["dte_buckets"].items()}
    paths = option_paths(config, ROOT)
    missing_files = [str(p) for p in paths.values() if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing option files: {missing_files}")
    out = ROOT / "outputs/weekly/coverage"
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(y, p, buckets, implied["max_strike_distance"], implied["day_count"], implied["max_relative_spread"])
            for y, p in paths.items()]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(_one_year, jobs))
    table = pd.concat([r[1] for r in results], ignore_index=True)
    quote_dates = pd.DatetimeIndex(np.concatenate([r[2].values for r in results])).sort_values()
    pd.DataFrame([r[3] for r in results]).to_csv(out / "quote_filters.csv", index=False)

    start, end = quote_dates.min(), quote_dates.max()
    calendar = xcals.get_calendar("XNYS", start=start, end=end + pd.Timedelta(days=14))
    sessions = calendar.sessions_in_range(start, end).tz_localize(None)
    missing, extra = sessions.difference(quote_dates), quote_dates.difference(sessions)
    pd.DataFrame({"date": [*missing, *extra], "kind": ["session_without_options"] * len(missing) + ["options_date_not_a_session"] * len(extra)}
                 ).sort_values("date").to_csv(out / "calendar.csv", index=False)

    # Dates that are not exchange sessions (holiday snapshots) are dropped.
    table = table[table["date"].isin(sessions)].reset_index(drop=True)
    table.to_csv(ROOT / config["paths"]["interim_dir"] / config["weekly_files"]["atm_iv_by_expiry"], index=False)
    table.groupby([table.date.dt.year, "status"]).size().unstack(fill_value=0).to_csv(out / "expiry_status.csv")

    iv = bucket_iv(table, buckets).reindex(sessions)
    week_ends = week_end_sessions(start, end)
    week_ends = week_ends[week_ends.isin(sessions)]
    cov = []
    for scope, index in (("all_sessions", sessions), ("week_ends", week_ends)):
        has = iv.reindex(index)[list(buckets)].notna()
        has["both"] = has[list(buckets)].all(axis=1)
        for year, group in has.groupby(has.index.year):
            cov.append({"scope": scope, "year": year, "dates": len(group), **{c: int(group[c].sum()) for c in has.columns}})
        periods = {"train_2011_2016": (weekly["start_date"], weekly["train_end"]), "test": (weekly["test_origin_start"], weekly["end_date"])}
        for label, (a, b) in periods.items():
            group = has.loc[a:b]
            cov.append({"scope": scope, "year": label, "dates": len(group), **{c: int(group[c].sum()) for c in has.columns}})
    cov = pd.DataFrame(cov)
    cov.to_csv(out / "coverage.csv", index=False)

    raw_dir = ROOT / config["paths"]["raw_dir"]
    vix = load_cboe_close(raw_dir / implied["vix_file"], "vix")
    vix9d = load_cboe_close(raw_dir / implied["vix9d_file"], "vix9d")
    train_weeks = week_ends[(week_ends >= weekly["start_date"]) & (week_ends < weekly["test_origin_start"])]
    level = vix.reindex(train_weeks)
    stress = train_weeks[level.to_numpy() >= level.quantile(0.9)]
    stress_rows = []
    for year in sorted(set(stress.year)):
        s = stress[stress.year == year]
        stress_rows.append({"year": year, "top_decile_vix_weeks": len(s), **{b: int(iv.reindex(s)[b].notna().sum()) for b in buckets}})
    stress_rows.append({"year": "total", "top_decile_vix_weeks": len(stress), **{b: int(iv.reindex(stress)[b].notna().sum()) for b in buckets}})
    pd.DataFrame(stress_rows).to_csv(out / "stress_week_coverage.csv", index=False)

    # Cross-checks: own ATM volatility against the vendor's, and against VIX9D.
    ok = table[table.status == "ok"]
    vend = ok.dropna(subset=["vendor_iv"])
    vend.assign(diff=vend.iv - vend.vendor_iv).groupby(vend.date.dt.year).agg(
        expiries=("iv", "size"), mean_diff=("diff", "mean"), median_abs_diff=("diff", lambda d: d.abs().median()),
        p99_abs_diff=("diff", lambda d: d.abs().quantile(0.99)), p99_abs_call_put_gap=("vendor_call_put_gap", lambda d: d.abs().quantile(0.99))
    ).to_csv(out / "own_vs_vendor_iv.csv")
    both = iv[list(buckets)].join(vix9d / 100, how="left")
    rows = []
    for name in buckets:
        d = both[[name, "vix9d"]].dropna()
        for year, g in [("all", d), *d.groupby(d.index.year)]:
            if len(g) < 20:
                continue
            lg = np.log(g)
            rows.append({"bucket": name, "year": year, "dates": len(g), "corr_log": float(lg.corr().iloc[0, 1]),
                         "mean_ratio_to_vix9d": float((g[name] / g["vix9d"]).mean()),
                         "corr_daily_changes": float(lg.diff().corr().iloc[0, 1])})
    pd.DataFrame(rows).to_csv(out / "iv_vs_vix9d.csv", index=False)

    v_sessions = xcals.get_calendar("XNYS", start=implied["vix9d_start_date"], end=weekly["end_date"]).sessions_in_range(
        implied["vix9d_start_date"], weekly["end_date"]).tz_localize(None)
    meta = {"generated_at": utc_timestamp(),
            "files": {name: {"checksum_md5": compute_checksum(raw_dir / implied[key]), "first_date": str(s.index.min().date()),
                             "last_date": str(s.index.max().date()), "rows": int(len(s))}
                      for name, key, s in (("vix", "vix_file", vix), ("vix9d", "vix9d_file", vix9d))},
            "vix9d_missing_sessions_in_sample": [str(d.date()) for d in v_sessions.difference(vix9d.index)],
            "option_files": {str(y): compute_checksum(p) for y, p in paths.items()},
            "option_sessions_missing": len(missing), "option_dates_not_sessions_dropped": len(extra),
            "rules": {"dte_buckets": implied["dte_buckets"], "max_strike_distance": implied["max_strike_distance"],
                      "max_relative_spread": implied["max_relative_spread"],
                      "quote_rule": "bid > 0, ask > bid, spread <= max_relative_spread x mid; mids; no filling"}}
    write_json_file(meta, ROOT / config["paths"]["metadata_dir"] / config["weekly_files"]["metadata"])

    pd.set_option("display.width", 200)
    print(cov[cov.scope == "week_ends"].to_string(index=False))
    print("\nTop-VIX-decile training week-ends\n", pd.DataFrame(stress_rows).to_string(index=False))
    print("\nATM IV against VIX9D\n", pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nsessions without options {len(missing)}; option dates that are not sessions {len(extra)}")
    print(f"VIX9D missing sessions in sample: {len(meta['vix9d_missing_sessions_in_sample'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
