"""Training-sample rules and past-only selection for HAR-RV.

Origin convention: an origin is a session t at which a one-day-ahead forecast of day t+1 is made.
A training row is *eligible* at origin t only if its target date is on or before t (matured), so
no row uses information from after the origin. A rule picks which eligible rows to fit on:
expanding (all) or the last N eligible rows.

Policies are complete forecast-producing procedures:
- every fixed rule;
- `adaptive`: at each origin pick the rule with the lowest mean QLIKE over the last `validation`
  matured origins (losses of origin s are known at origin t only if s < t, since target s+1 <= t);
  ties go to the earlier rule in the menu;
- `combination`: equal-weight average of the rules' variance forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting import losses, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, make_xgboost_regressor

RULES = {"expanding": None, "roll250": 250, "roll500": 500, "roll1000": 1000}   # illustrative menu
FINAL_TEST_START = pd.Timestamp("2017-01-01")        # target dates on/after this are locked until the spec is frozen


def eligible_slice(n_eligible: int, window) -> slice:
    """Rows (by position among eligible rows) a rule trains on."""
    return slice(0, n_eligible) if window is None else slice(max(0, n_eligible - window), n_eligible)


def har_fit_predict(x_train, y_train, x_new):
    design = np.column_stack([np.ones(len(x_train)), x_train])
    beta, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return np.column_stack([np.ones(len(x_new)), x_new]) @ beta


def model_fit_predict(model, x_train, y_train, x_new, **model_kwargs):
    """Fit one model on (x_train, y_train); return log forecasts for x_new and for the training rows."""
    if model == "HAR":
        return har_fit_predict(x_train, y_train, x_new), har_fit_predict(x_train, y_train, x_train)
    if model == "XGBoost":
        reg = make_xgboost_regressor(**model_kwargs)
        reg.fit(x_train, y_train)
        return reg.predict(x_new), reg.predict(x_train)
    raise ValueError(f"Unknown model {model!r}")


def rule_forecasts(data: pd.DataFrame = None, rules=None, end_date=None, *, rows=None, columns=HAR_RV_COLUMNS,
                   model="HAR", min_rows=1, smearing=False, **model_kwargs) -> pd.DataFrame:
    """Next-period variance forecasts for every rule at every origin where all rules are feasible.

    `data` is the daily forecasting frame; alternatively pass prepared supervised `rows` (for example weekly
    rows), ordered by origin, whose positions index the daily calendar. `end_date` restricts target dates (use it
    to keep the final test period untouched). `min_rows` is the fewest eligible rows a menu without any fixed
    window needs. With `smearing`, columns `<rule>_smear` hold the forecast multiplied by Duan's factor,
    the training mean of exp(residual).
    """
    rules = RULES if rules is None else rules
    if rows is None:
        rows = prepare_supervised_forecasting_data(data)
    rows = rows.reset_index(drop=True)
    if end_date is not None:
        rows = rows[rows["target_date"] <= pd.Timestamp(end_date)].reset_index(drop=True)
    x = rows[list(columns)].to_numpy(float)
    y = rows["next_day_log_realized_variance"].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Predictors contain missing values; build the sample without them.")
    target_pos = rows["target_position"].to_numpy()
    feat_pos = rows["feature_position"].to_numpy()
    biggest = max((w for w in rules.values() if w is not None), default=min_rows)
    out = []
    for j in range(len(rows)):
        n_eligible = int(np.searchsorted(target_pos, feat_pos[j], side="right"))     # rows with target_position <= origin
        if n_eligible < biggest:
            continue
        rec = {"origin_date": rows.at[j, "feature_date"], "target_date": rows.at[j, "target_date"],
               "actual": rows.at[j, "next_day_realized_variance"], "n_eligible": n_eligible}
        for name, window in rules.items():
            sl = eligible_slice(n_eligible, window)
            pred, fitted = model_fit_predict(model, x[sl], y[sl], x[j:j + 1], **model_kwargs)
            rec[name] = float(np.exp(pred[0]))
            if smearing:
                rec[f"{name}_smear"] = rec[name] * float(np.mean(np.exp(y[sl] - fitted)))
        out.append(rec)
    return pd.DataFrame(out)


def use_corrected(fc: pd.DataFrame, rules=None) -> pd.DataFrame:
    """Make the Duan-corrected forecasts (`<rule>_smear`) the forecasts every policy is built from and scored on.

    The uncorrected forecasts are kept as `<rule>_raw`. Apply before `add_policies`, so that validation losses,
    selection, combination and evaluation all use the same conversion.
    """
    rules = list(RULES if rules is None else rules)
    fc = fc.copy()
    for r in rules:
        fc[f"{r}_raw"] = fc[r]
        fc[r] = fc[f"{r}_smear"]
    return fc


def add_policies(fc: pd.DataFrame, rules=None, validation=250) -> pd.DataFrame:
    """Append QLIKE per rule, the adaptive selector and the equal-weight combination (all past-only)."""
    rules = list(RULES if rules is None else rules)
    fc = fc.copy()
    actual = fc["actual"].to_numpy()
    loss = np.column_stack([losses(actual, fc[r].to_numpy())[0] for r in rules])
    for k, r in enumerate(rules):
        fc[f"loss_{r}"] = loss[:, k]
    chosen = np.full(len(fc), -1)
    for t in range(validation, len(fc)):
        chosen[t] = int(np.argmin(loss[t - validation:t].mean(axis=0)))          # origins s < t only
    ok = chosen >= 0
    fc["selected"] = [rules[c] if c >= 0 else None for c in chosen]
    adaptive = np.full(len(fc), np.nan)
    adaptive[ok] = fc[rules].to_numpy()[np.flatnonzero(ok), chosen[ok]]
    fc["adaptive"] = adaptive
    fc["combination"] = fc[rules].mean(axis=1)
    fc["loss_adaptive"] = np.where(ok, losses(actual, np.where(ok, adaptive, 1.0))[0], np.nan)
    fc["loss_combination"] = losses(actual, fc["combination"].to_numpy())[0]
    return fc


def switching_rate(selected: pd.Series) -> float:
    s = selected.dropna()
    return float((s != s.shift()).iloc[1:].mean()) if len(s) > 1 else np.nan


def sign_agreement(diff: np.ndarray, validation: int, horizon: int, stride: int) -> dict:
    """Does the sign of a loss differential over a trailing validation block predict its sign on the next block?

    `diff` is a per-origin loss differential (rule a minus rule b). Blocks advance by `stride`; use
    stride >= validation + horizon for non-overlapping evidence.
    """
    pairs = []
    for start in range(0, len(diff) - validation - horizon + 1, stride):
        v = diff[start:start + validation].mean()
        h = diff[start + validation:start + validation + horizon].mean()
        pairs.append((v, h))
    if not pairs:
        return {"blocks": 0, "agreement": np.nan, "corr": np.nan}
    v, h = np.array(pairs).T
    return {"blocks": len(pairs), "agreement": float(np.mean(np.sign(v) == np.sign(h))),
            "corr": float(np.corrcoef(v, h)[0, 1]) if len(pairs) > 2 else np.nan}


RULES_EXT = {**RULES, "roll1500": 1500, "roll2000": 2000}       # extended menu (Feng & Zhang 2025 range), sensitivity only


def add_conservative(fc: pd.DataFrame, rules, validation: int, tau: float, default: str = "expanding") -> pd.DataFrame:
    """Switch away from `default` only if the best trailing rule beats it by more than `tau` standard errors.

    The standard error treats trailing loss differentials as independent, which overstates the z-statistic when
    they are autocorrelated; `tau` is therefore a tuning constant chosen on the development period only.
    """
    rules = list(rules)
    fc = fc.copy()
    loss = np.column_stack([fc[f"loss_{r}"].to_numpy() for r in rules])
    d0 = rules.index(default)
    chosen = np.full(len(fc), -1)
    for t in range(validation, len(fc)):
        trail = loss[t - validation:t]
        best = int(np.argmin(trail.mean(axis=0)))
        pick = d0
        if best != d0:
            d = trail[:, d0] - trail[:, best]
            sd = d.std(ddof=1)
            if sd > 0 and d.mean() / (sd / np.sqrt(validation)) > tau:
                pick = best
        chosen[t] = pick
    ok = chosen >= 0
    fc["selected_cons"] = [rules[c] if c >= 0 else None for c in chosen]
    fc["conservative"] = np.where(ok, fc[rules].to_numpy()[np.arange(len(fc)), np.where(ok, chosen, 0)], np.nan)
    fc["loss_conservative"] = np.where(ok, loss[np.arange(len(fc)), np.where(ok, chosen, 0)], np.nan)
    return fc


def dm_test(d: np.ndarray, lag=None):
    """Diebold-Mariano on a one-step loss differential with Newey-West variance and the Harvey-Leybourne-Newbold
    small-sample correction (statistic scaled by sqrt((T-1)/T), Student-t with T-1 degrees of freedom)."""
    from scipy import stats
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    T = len(d)
    lag = int(4 * (T / 100) ** (2 / 9)) if lag is None else lag
    dc = d - d.mean()
    var = dc @ dc / T
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k] / T)
    stat = d.mean() / np.sqrt(var / T) * np.sqrt((T - 1) / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), T - 1))
