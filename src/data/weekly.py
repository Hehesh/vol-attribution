"""Daily variance with and without the overnight return, and weekly supervised rows.

Definitions
- session variance V_t: the existing sum of squared 5-minute log returns within the session.
- total variance: V_t + log(open_t / close_{t-1})^2. It is missing when the previous exchange session is
  missing from the source (no return is computed across a gap). The 5-minute prices are proportionally
  dividend adjusted, so ex-dividend days do not create artificial overnight returns.
- HAR inputs at t: logs of the daily variance and of its 5- and 22-session means (log after averaging),
  on the exchange calendar so that a missing session invalidates the windows crossing it.
- Weekly row: origin t is the last exchange session of a calendar week (Saturday-Friday). The target is
  the mean daily variance over all sessions of the following week. A row exists only if every target
  session is observed. The target column keeps the name used by the experiment code,
  `next_day_realized_variance`, and means "next-period variance".

Samples (all end with target dates on or before `weekly.end_date`)
- S7:  origins from `weekly.start_date` with VIX9D and the 7-day ATM bucket.
- S14: S7 rows that also have the 14-day ATM bucket.
- L:   every weekly row before `weekly.start_date` (from `long_start_date`) followed by exactly the S7 rows,
       so that L and S7 differ only by the pre-2011 history. Options columns are absent before 2011.
"""
from __future__ import annotations

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from src.data.build_features import build_daily_base_features

SAMPLES = ("S7", "S14", "L")
VARIANCES = ("total", "session")
IMPLIED_COLUMNS = {"vix9d": "log_vix9d", "vix9d_lag": "log_vix9d_lag", "iv7": "log_iv7", "iv14": "log_iv14"}


def exchange_sessions(start, end) -> pd.DatetimeIndex:
    calendar = xcals.get_calendar("XNYS", start=start, end=pd.Timestamp(end) + pd.Timedelta(days=21))
    return calendar.sessions_in_range(start, calendar.last_session).tz_localize(None)


def week_end_sessions(start, end) -> pd.DatetimeIndex:
    """Last exchange session of each calendar week in [start, end] (judged on the calendar, not on the data)."""
    sessions = exchange_sessions(start, end)
    last = pd.Series(sessions, index=sessions).groupby(sessions.to_period("W-FRI")).max()
    out = pd.DatetimeIndex(last.to_numpy())
    return out[out <= pd.Timestamp(end)]


def daily_variance_components(intraday: pd.DataFrame, start, end) -> pd.DataFrame:
    """Per-session session variance, overnight return and total variance for [start, end].

    `intraday` is the source-filtered 5-minute table and may begin before `start`, which provides the
    previous close for the first overnight return.
    """
    daily = build_daily_base_features(intraday)
    daily = daily[daily["date"] <= pd.Timestamp(end)].reset_index(drop=True)
    sessions = exchange_sessions(daily["date"].min(), end)
    close = daily.set_index("date")["close_price"].reindex(sessions)
    previous = daily["date"].map(close.shift(1))
    daily["overnight_return"] = np.log(daily["open_price"] / previous)
    daily["session_variance"] = daily["realized_variance"]
    daily["total_variance"] = daily["session_variance"] + daily["overnight_return"] ** 2
    keep = ["date", "open_price", "close_price", "traded_bars", "daily_return", "overnight_return",
            "session_variance", "total_variance"]
    return daily.loc[daily["date"] >= pd.Timestamp(start), keep].reset_index(drop=True)


def har_dataset(components: pd.DataFrame, variance: str) -> pd.DataFrame:
    """The processed-dataset layout (date, realized_variance, HAR logs, daily_return) for one variance definition."""
    column = f"{variance}_variance"
    value = components.set_index("date")[column]
    sessions = exchange_sessions(value.index.min(), value.index.max())
    sessions = sessions[sessions <= value.index.max()]
    on_calendar = value.reindex(sessions)
    out = components[["date"]].copy()
    out["realized_variance"] = components[column].to_numpy()
    out["log_rv_1"] = np.log(out["realized_variance"])
    for window in (5, 22):
        rolled = on_calendar.rolling(window, min_periods=window).mean()
        out[f"log_rv_{window}"] = np.log(out["date"].map(rolled))
    out["daily_return"] = components["daily_return"].to_numpy()
    return out


def implied_features(implied: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Log implied variances on the session calendar. `implied` has volatilities in decimals by date."""
    frame = implied.reindex(sessions)
    out = pd.DataFrame(index=sessions)
    out["log_vix9d"] = 2 * np.log(frame["vix9d"])
    out["log_vix9d_lag"] = out["log_vix9d"].shift(1)         # previous session's close, a timing sensitivity
    out["log_iv7"] = 2 * np.log(frame["iv7"])
    out["log_iv14"] = 2 * np.log(frame["iv14"])
    out["vix"] = frame["vix"]
    return out


def weekly_rows(data: pd.DataFrame, implied: pd.DataFrame, end_date) -> pd.DataFrame:
    """All weekly supervised rows from a calendar-reindexed daily frame (as from `load_forecasting_data`).

    `feature_position` and `target_position` index that frame, so training eligibility (target on or before the
    origin) and overlap-aware block deletion work exactly as for daily rows.
    """
    dates = pd.DatetimeIndex(data["date"])
    sessions = exchange_sessions(dates.min(), end_date)
    if not dates.equals(sessions[: len(dates)]):
        raise ValueError("Daily data must be reindexed on the exchange calendar.")
    position = pd.Series(np.arange(len(sessions)), index=sessions)
    weeks = [g.to_numpy() for _, g in position.groupby(sessions.to_period("W-FRI"))]
    features = implied_features(implied, sessions)
    variance = data["realized_variance"].to_numpy(float)
    columns = ["log_rv_1", "log_rv_5", "log_rv_22"]
    inputs = data[columns].to_numpy(float)
    rows = []
    for current, following in zip(weeks[:-1], weeks[1:]):
        origin, last = int(current[-1]), int(following[-1])
        if sessions[last] > pd.Timestamp(end_date) or last >= len(dates) or origin < 21:
            continue
        target = variance[following]
        if not (np.isfinite(inputs[origin]).all() and np.isfinite(target).all()):
            continue
        mean = float(target.mean())
        rows.append({"feature_date": sessions[origin], "feature_position": origin,
                     "input_start_position": origin - 21, "input_start_date": sessions[origin - 21],
                     "target_start_position": int(following[0]), "target_start_date": sessions[following[0]],
                     "target_position": last, "target_date": sessions[last], "n_target_sessions": len(following),
                     **dict(zip(columns, inputs[origin])), **features.iloc[origin].to_dict(),
                     "next_day_realized_variance": mean, "next_day_log_realized_variance": float(np.log(mean))})
    return pd.DataFrame(rows)


def sample_rows(rows: pd.DataFrame, sample: str, start_date, long_start_date) -> pd.DataFrame:
    """Rows of one sample. Signals are never filled; a row without a required signal is absent."""
    recent = rows[rows["feature_date"] >= pd.Timestamp(start_date)]
    s7 = recent.dropna(subset=["log_vix9d", "log_iv7"])
    if sample == "S7":
        out = s7
    elif sample == "S14":
        out = s7.dropna(subset=["log_iv14"])
    elif sample == "L":
        early = rows[(rows["feature_date"] >= pd.Timestamp(long_start_date)) & (rows["feature_date"] < pd.Timestamp(start_date))]
        out = pd.concat([early, s7])
    else:
        raise ValueError(f"Unknown sample {sample!r}")
    return out.reset_index(drop=True)


def load_weekly_rows(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["feature_date", "input_start_date", "target_start_date", "target_date"])
