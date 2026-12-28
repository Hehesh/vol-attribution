"""Prespecified richer daily features built from the same 5-minute bars (no feature search).

Literature-standard realized-volatility extensions:
  * signed semivariances (Patton & Sheppard 2015, SHAR): downside / upside realized variance;
  * realized quarticity (Bollerslev, Patton & Quaedvlieg 2016, HARQ): measurement-error proxy;
  * jump share from bipower variation (Barndorff-Nielsen & Shephard 2004);
  * the lagged open-to-close return (leverage effect).

Every feature uses only the day's own bars, so it is known at the forecast origin and its
lookback (one day) sits inside the 22-session window used by overlap-aware deletion.
Only bars with source == 'pitrading' are used, as in the main pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = REPO_ROOT / "data/raw/SPY_clean_5min.parquet"
RICH_COLUMNS = ["log_rv_1", "log_rv_5", "log_rv_22", "log_rs_neg_1", "log_rs_pos_1",
                "log_rq_1", "jump_share_1", "ret_1"]


def daily_rich_features(raw_path=RAW_PATH):
    bars = pd.read_parquet(raw_path)
    bars = bars.loc[bars["source"] == "pitrading"].sort_values("datetime")
    bars["date"] = bars["datetime"].dt.normalize()
    rows = []
    for date, g in bars.groupby("date", sort=True):
        o, c = g["Open"].to_numpy(float), g["Close"].to_numpy(float)
        r = np.empty(len(g))
        r[0] = np.log(c[0] / o[0])
        r[1:] = np.log(c[1:] / c[:-1])
        n = len(r)
        rv = float(np.sum(r ** 2))
        bv = float((np.pi / 2) * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))) if n > 1 else rv
        rows.append({"date": date, "rs_neg": float(np.sum(r[r < 0] ** 2)), "rs_pos": float(np.sum(r[r > 0] ** 2)),
                     "rq": float(n / 3 * np.sum(r ** 4)), "jump_share": float(max(rv - bv, 0.0) / rv),
                     "ret": float(c[-1] / o[0] - 1.0)})
    d = pd.DataFrame(rows)
    out = pd.DataFrame({"date": d["date"], "log_rs_neg_1": np.log(d["rs_neg"].clip(lower=1e-12)),
                        "log_rs_pos_1": np.log(d["rs_pos"].clip(lower=1e-12)),
                        "log_rq_1": np.log(d["rq"].clip(lower=1e-20)), "jump_share_1": d["jump_share"],
                        "ret_1": d["ret"]})
    return out


def add_rich_features(data, raw_path=RAW_PATH):
    """Left-join onto the forecasting frame; missing sessions stay NaN (never filled)."""
    return data.merge(daily_rich_features(raw_path), on="date", how="left", validate="one_to_one")
