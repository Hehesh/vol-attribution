"""At-the-money implied volatility from end-of-day SPY option chains.

Conventions
- Moneyness uses the option file's own `UNDERLYING_LAST`. The 5-minute SPY prices are dividend adjusted and
  must never be compared with strikes.
- Days to expiry are calendar days between the quote date and the expiry date.
- A quote is usable if bid > 0, ask > bid and the spread is at most `max_relative_spread` of the mid; prices
  are mids.
- Per (date, expiry): the forward is the median of the put-call parity values K + call - put over the (up to)
  five usable strikes where |call - put| is smallest, which one bad quote cannot move (discount factor set to 1,
  immaterial below a month). Black-76 implied volatility is computed for
  the out-of-the-money option at the nearest usable strike on each side of the forward (put below, call above)
  and interpolated linearly in strike to the forward. Out-of-the-money quotes keep the American early-exercise
  premium negligible.
- Nothing is filled: a date or expiry that fails a rule has no value.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

SOURCE_COLUMNS = {
    "QUOTE_DATE": "date", "EXPIRE_DATE": "expiry", "UNDERLYING_LAST": "spot", "STRIKE": "strike",
    "C_BID": "c_bid", "C_ASK": "c_ask", "P_BID": "p_bid", "P_ASK": "p_ask", "C_IV": "c_iv_vendor", "P_IV": "p_iv_vendor",
}
VOL_BOUNDS = (1e-4, 8.0)
PARITY_STRIKES = 5


def load_option_year(path, max_dte=45) -> pd.DataFrame:
    """One yearly file with clean column names, calendar days to expiry, and 0 < dte <= max_dte.

    Every quote date is returned by `quote_dates`, so calendar checks do not depend on this filter.
    """
    import pyarrow.parquet as pq

    names = pq.ParquetFile(path).schema_arrow.names
    wanted = {n: SOURCE_COLUMNS[n.strip().strip("[]")] for n in names if n.strip().strip("[]") in SOURCE_COLUMNS}
    if len(wanted) != len(SOURCE_COLUMNS):
        raise ValueError(f"{path} lacks option columns: {sorted(set(SOURCE_COLUMNS.values()) - set(wanted.values()))}")
    chain = pd.read_parquet(path, columns=list(wanted)).rename(columns=wanted)
    for column in ("date", "expiry"):
        chain[column] = pd.to_datetime(chain[column].astype(str).str.strip(), format="%Y-%m-%d")
    for column in ("spot", "strike", "c_bid", "c_ask", "p_bid", "p_ask", "c_iv_vendor", "p_iv_vendor"):
        chain[column] = pd.to_numeric(chain[column], errors="coerce")
    chain["dte"] = (chain["expiry"] - chain["date"]).dt.days
    if chain.duplicated(["date", "expiry", "strike"]).any():
        raise ValueError(f"{path} has duplicate (date, expiry, strike) rows.")
    dates = np.sort(chain["date"].unique())
    out = chain[(chain["dte"] > 0) & (chain["dte"] <= max_dte)].reset_index(drop=True)
    out.attrs["quote_dates"] = pd.DatetimeIndex(dates)
    return out


def black76(forward, strike, years, vol, is_call):
    """Undiscounted Black-76 price."""
    sd = vol * np.sqrt(years)
    d1 = np.log(forward / strike) / sd + 0.5 * sd
    d2 = d1 - sd
    if is_call:
        return forward * ndtr(d1) - strike * ndtr(d2)
    return strike * ndtr(-d2) - forward * ndtr(-d1)


def implied_vol(price, forward, strike, years, is_call, tol=1e-8):
    """Black-76 implied volatility by bisection; NaN outside the no-arbitrage range of VOL_BOUNDS."""
    low, high = VOL_BOUNDS
    if not (price > black76(forward, strike, years, low, is_call) and price < black76(forward, strike, years, high, is_call)):
        return np.nan
    while high - low > tol:
        mid = 0.5 * (low + high)
        if black76(forward, strike, years, mid, is_call) > price:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def usable_quote(bid, ask, max_relative_spread):
    with np.errstate(invalid="ignore"):
        return (bid > 0) & (ask > bid) & (ask - bid <= max_relative_spread * 0.5 * (ask + bid))


def atm_iv_for_expiry(strike, c_bid, c_ask, p_bid, p_ask, dte, spot, max_distance=0.02, day_count=365,
                      max_relative_spread=0.5):
    """ATM implied volatility of one expiry: dict with forward, iv and a `status` explaining any failure."""
    strike = np.asarray(strike, float)
    c_bid, c_ask = np.asarray(c_bid, float), np.asarray(c_ask, float)
    p_bid, p_ask = np.asarray(p_bid, float), np.asarray(p_ask, float)
    c_ok, p_ok = usable_quote(c_bid, c_ask, max_relative_spread), usable_quote(p_bid, p_ask, max_relative_spread)
    c_mid, p_mid = 0.5 * (c_bid + c_ask), 0.5 * (p_bid + p_ask)
    fail = lambda status, forward=np.nan: {"forward": forward, "iv": np.nan, "status": status}
    both = np.flatnonzero(c_ok & p_ok & (np.abs(strike / spot - 1) <= max_distance))
    if len(both) == 0:
        return fail("no_parity_pair")
    pairs = both[np.argsort(np.abs(c_mid[both] - p_mid[both]), kind="stable")[:PARITY_STRIKES]]
    forward = float(np.median(strike[pairs] + c_mid[pairs] - p_mid[pairs]))
    near = np.abs(strike / forward - 1) <= max_distance
    below = np.flatnonzero(p_ok & near & (strike <= forward))
    above = np.flatnonzero(c_ok & near & (strike > forward))
    if len(below) == 0 or len(above) == 0:
        return fail("one_sided", forward)
    lo = below[np.argmax(strike[below])]
    hi = above[np.argmin(strike[above])]
    years = dte / day_count
    iv_lo = implied_vol(p_mid[lo], forward, strike[lo], years, is_call=False)
    iv_hi = implied_vol(c_mid[hi], forward, strike[hi], years, is_call=True)
    if not (np.isfinite(iv_lo) and np.isfinite(iv_hi)):
        return fail("no_implied_vol", forward)
    weight = (forward - strike[lo]) / (strike[hi] - strike[lo])
    return {"forward": forward, "iv": float((1 - weight) * iv_lo + weight * iv_hi), "status": "ok"}


def atm_iv_table(chain: pd.DataFrame, buckets: dict, max_distance=0.02, day_count=365,
                 max_relative_spread=0.5) -> pd.DataFrame:
    """One row per (date, expiry) whose days to expiry fall in some bucket."""
    wanted = np.zeros(len(chain), bool)
    for low, high in buckets.values():
        wanted |= chain["dte"].between(low, high).to_numpy()
    rows = []
    for (date, expiry), group in chain[wanted].groupby(["date", "expiry"], sort=True):
        spot, dte = float(group["spot"].iloc[0]), int(group["dte"].iloc[0])
        res = atm_iv_for_expiry(group["strike"], group["c_bid"], group["c_ask"], group["p_bid"], group["p_ask"],
                                dte, spot, max_distance, day_count, max_relative_spread)
        nearest = group.iloc[int(np.argmin(np.abs(group["strike"].to_numpy() - (res["forward"] if np.isfinite(res["forward"]) else spot))))]
        vendor = np.array([nearest["c_iv_vendor"], nearest["p_iv_vendor"]], float)
        vendor_ok = np.isfinite(vendor).all() and (vendor > 0.02).all()
        rows.append({"date": date, "expiry": expiry, "dte": dte, "spot": spot, **res,
                     "vendor_iv": float(vendor.mean()) if vendor_ok else np.nan,
                     "vendor_call_put_gap": float(vendor[0] - vendor[1]) if vendor_ok else np.nan})
    return pd.DataFrame(rows)


def bucket_iv(table: pd.DataFrame, buckets: dict) -> pd.DataFrame:
    """Date-indexed bucket volatilities: sqrt of the mean implied variance over the bucket's usable expiries."""
    ok = table[table["status"] == "ok"]
    out = {}
    for name, (low, high) in buckets.items():
        part = ok[ok["dte"].between(low, high)]
        grouped = part.assign(variance=part["iv"] ** 2).groupby("date")["variance"]
        out[name] = np.sqrt(grouped.mean())
        out[f"{name}_expiries"] = grouped.size()
    frame = pd.DataFrame(out).sort_index()
    for name in buckets:
        frame[f"{name}_expiries"] = frame[f"{name}_expiries"].fillna(0).astype(int)
    return frame.rename_axis("date")


def load_cboe_close(path, name) -> pd.Series:
    """Cboe daily history file as a date-indexed close series."""
    raw = pd.read_csv(path)
    out = pd.Series(raw["CLOSE"].to_numpy(float), index=pd.to_datetime(raw["DATE"], format="%m/%d/%Y"), name=name)
    if out.index.duplicated().any() or not out.index.is_monotonic_increasing or not (out > 0).all():
        raise ValueError(f"{path}: dates must be unique and ordered and closes positive.")
    return out.rename_axis("date")


def option_paths(config, root) -> dict[int, Path]:
    implied = config["implied"]
    directory = Path(root) / config["paths"]["raw_dir"] / implied["options_dir"]
    years = range(implied["options_first_year"], implied["options_last_year"] + 1)
    return {y: directory / implied["options_file_pattern"].format(year=y) for y in years}
