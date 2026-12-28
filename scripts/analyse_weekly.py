"""Registered cross-arm contrasts P1-P4 and secondary comparisons (docs/WEEKLY_PREREG.md).

Reads saved forecasts (outputs/weekly/windows), per-row regime losses (outputs/weekly/regimes) and block
experiment files (outputs/weekly/blocks). Parts whose inputs are not there yet are skipped with a message.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.bootstrap import optimal_block_length

from scripts.analyse_exp import holm
from src.arms import WEEKLY, load_weekly
from src.exp_analysis import load, rho, shapley
from src.stats import default_block_length, stationary_bootstrap_indices

BASE = ROOT / "outputs/weekly"
TEST_ORIGIN = pd.Timestamp(WEEKLY["test_origin_start"])
SIGNALS = ("vix9d", "iv7")
MODELS = ("HAR", "XGBoost")
VARIANCES = ("total", "session")
DRAWS = 4000


# ------------------------------------------------------------------------------------------- inference
def contrast(d, draws=DRAWS, seed=0) -> dict:
    """Mean of a time-ordered series with stationary-bootstrap interval, p-value and detectable effect."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    out = {"estimate": float(d.mean()), "n": len(d)}
    if np.ptp(d) == 0:
        return {**out, "lo": out["estimate"], "hi": out["estimate"], "p": 1.0, "mde": 0.0, "block": np.nan,
                "lo_n13": out["estimate"], "hi_n13": out["estimate"]}
    block = float(max(2.0, optimal_block_length(pd.Series(d))["stationary"].iloc[0]))
    for suffix, length in (("", block), ("_n13", default_block_length(len(d)))):
        idx = stationary_bootstrap_indices(len(d), length, np.random.default_rng(seed), draws)
        means = d[idx].mean(axis=1)
        out[f"lo{suffix}"], out[f"hi{suffix}"] = (float(v) for v in np.percentile(means, [2.5, 97.5]))
        if not suffix:
            out["p"] = float(min(1.0, max(2 * min((means <= 0).mean(), (means >= 0).mean()), 1.0 / draws)))
            out["mde"] = float(2.8 * means.std(ddof=1))
    out["block"] = block
    return out


def add_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """Holm within the family on total variance, then the registered verdict (session variance is the sign check)."""
    table = table.copy()
    table["p_holm"], table["verdict"] = np.nan, ""
    total = table["variance"] == "total"
    if total.any():
        table.loc[total, "p_holm"] = holm(table.loc[total, "p"].to_numpy())
    keys = [k for k in ("model", "signal", "window", "policy") if k in table]
    for i in table.index[total]:
        row = table.loc[i]
        same = table[(table["variance"] == "session") & np.logical_and.reduce([table[k] == row[k] for k in keys])]
        if row["p_holm"] < 0.05 and len(same) and np.sign(same["estimate"].iloc[0]) == np.sign(row["estimate"]):
            table.loc[i, "verdict"] = "established"
        elif "delta" in table and -row["delta"] < row["lo"] and row["hi"] < row["delta"]:
            table.loc[i, "verdict"] = "null"
        else:
            table.loc[i, "verdict"] = "inconclusive"
    return table


# ------------------------------------------------------------------------------------------- windows
def forecasts(variance, sample, info, model, base=BASE) -> pd.DataFrame:
    path = base / "windows/forecasts" / f"weekly_{variance}_{sample}_{info}_{model}.csv"
    frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"]).set_index("origin_date")
    return frame[frame.index >= TEST_ORIGIN]


def aligned(*series) -> pd.DataFrame:
    """Join on the origin date and keep origins present in every series."""
    return pd.concat(series, axis=1, join="inner").dropna()


def p1(base=BASE):
    rows = []
    for variance in VARIANCES:
        for model in MODELS:
            rv = forecasts(variance, "S7", "rv", model, base)
            for signal in SIGNALS:
                s = forecasts(variance, "S7", signal, model, base)
                for w in WEEKLY["windows"]:
                    d = aligned((rv[f"loss_roll{w}"] - rv["loss_expanding"]).rename("rv"),
                                (s[f"loss_roll{w}"] - s["loss_expanding"]).rename("signal"))
                    sm_ = aligned(((rv[f"loss_roll{w}_smear"] - rv["loss_expanding_smear"])
                                   - (s[f"loss_roll{w}_smear"] - s["loss_expanding_smear"])).rename("s"))
                    rows.append({"variance": variance, "model": model, "signal": signal, "window": w,
                                 "cost_rv": d["rv"].mean(), "cost_signal": d["signal"].mean(),
                                 "relative_cost_rv": d["rv"].mean() / rv["loss_expanding"].mean(),
                                 "relative_cost_signal": d["signal"].mean() / s["loss_expanding"].mean(),
                                 "delta": 0.05 * rv["loss_expanding"].mean(), "estimate_smeared": sm_["s"].mean(),
                                 **contrast(d["rv"] - d["signal"])})
    return add_verdicts(pd.DataFrame(rows))


def p2(base=BASE):
    rows, levels = [], []
    train_vix = load_weekly("S7", "total")
    cuts = train_vix.loc[train_vix.target_date <= WEEKLY["train_end"], "vix"].quantile([1 / 3, 2 / 3]).to_numpy()
    vix = train_vix.set_index("feature_date")["vix"]
    for variance in VARIANCES:
        for policy in ("expanding", "adaptive", "roll208"):
            gap = {}
            for info in ("rv", *SIGNALS):
                har = forecasts(variance, "S7", info, "HAR", base)[f"loss_{policy}"]
                xgb = forecasts(variance, "S7", info, "XGBoost", base)[f"loss_{policy}"]
                gap[info] = (har - xgb).dropna()
                g = gap[info]
                top = g.abs().sort_values(ascending=False).head(max(1, int(round(0.05 * len(g))))).index
                state = np.searchsorted(cuts, vix.reindex(g.index).to_numpy(), side="right")
                covid = g.index >= pd.Timestamp("2020-03-01")
                levels.append({"variance": variance, "policy": policy, "info": info, **contrast(g),
                               "mean_without_top5pct_weeks": g.drop(top).mean(), "top5pct_share_of_total": g[top].sum() / g.sum(),
                               "low_vix": g[state == 0].mean(), "mid_vix": g[state == 1].mean(), "high_vix": g[state == 2].mean(),
                               "before_2020_03": g[~covid].mean(), "from_2020_03": g[covid].mean()})
            if policy == "roll208":
                continue                                   # descriptive only
            delta = 0.05 * forecasts(variance, "S7", "rv", "HAR", base)[f"loss_{policy}"].mean()
            for signal in SIGNALS:
                d = aligned(gap[signal].rename("s"), gap["rv"].rename("rv"))
                rows.append({"variance": variance, "policy": policy, "signal": signal, "gap_rv": d["rv"].mean(),
                             "gap_signal": d["s"].mean(), "delta": delta, **contrast(d["s"] - d["rv"])})
    return add_verdicts(pd.DataFrame(rows)), pd.DataFrame(levels)


def p3(base=BASE):
    rows = []
    weekly = load_weekly("S7", "total")
    p90 = weekly.loc[weekly.target_date <= WEEKLY["train_end"], "vix"].quantile(0.9)
    high = weekly.set_index("feature_date")["vix"] >= p90
    for variance in VARIANCES:
        for model in MODELS:
            long = forecasts(variance, "L", "rv", model, base)["loss_expanding"]
            short = forecasts(variance, "S7", "rv", model, base)["loss_expanding"]
            value = aligned(short.rename("short"), long.rename("long"))
            v = contrast(value["short"] - value["long"])
            for signal in SIGNALS:
                s = forecasts(variance, "S7", signal, model, base)["loss_expanding"]
                d = aligned(long.rename("long"), s.rename("signal"))
                diff = d["long"] - d["signal"]
                h = diff[high.reindex(diff.index).to_numpy(bool)]
                rows.append({"variance": variance, "model": model, "signal": signal,
                             "V_history": v["estimate"], "V_lo": v["lo"], "V_hi": v["hi"], "delta": 0.05 * short.mean(),
                             "loss_rv_from2003": d["long"].mean(), "loss_signal_from2011": d["signal"].mean(),
                             "high_vix_weeks": len(h), "R_high_vix": h.mean(), **contrast(diff)})
    table = add_verdicts(pd.DataFrame(rows))
    # Registered rule: without a distinguishable value of the early history there is nothing to substitute for.
    empty = (table.variance == "total") & (table.V_lo <= 0) & (table.V_hi >= 0)
    table.loc[empty, "verdict"] += " for R; V not distinguishable from zero, so uninformative about substitution"
    return table


def secondary_signals(base=BASE):
    """VIX9D against the SPY ATM buckets: paired losses and forecast encompassing."""
    rows = []
    for variance in VARIANCES:
        for model in MODELS:
            for sample, pairs in (("S7", [("vix9d", "iv7")]), ("S14", [("vix9d", "iv7"), ("vix9d", "iv14"), ("iv7", "iv14")])):
                for a, b in pairs:
                    fa, fb = forecasts(variance, sample, a, model, base), forecasts(variance, sample, b, model, base)
                    d = aligned(fa["actual"], fa["expanding"].rename("a"), fb["expanding"].rename("b"),
                                fa["loss_expanding"].rename("la"), fb["loss_expanding"].rename("lb"))
                    x = sm.add_constant(np.log(d[["a", "b"]]))
                    fit = sm.OLS(np.log(d["actual"]), x).fit(cov_type="HAC", cov_kwds={"maxlags": int(4 * (len(d) / 100) ** (2 / 9))})
                    rows.append({"variance": variance, "sample": sample, "model": model, "a": a, "b": b,
                                 "loss_a": d["la"].mean(), "loss_b": d["lb"].mean(),
                                 **{f"loss_diff_{k}": v for k, v in contrast(d["la"] - d["lb"]).items()},
                                 "encompass_coef_a": fit.params["a"], "encompass_se_a": fit.bse["a"],
                                 "encompass_coef_b": fit.params["b"], "encompass_se_b": fit.bse["b"]})
        for model in MODELS:                       # timing sensitivity: previous close of VIX9D
            if variance == "total":
                now, lag = forecasts(variance, "S7", "vix9d", model, base), forecasts(variance, "S7", "vix9dlag", model, base)
                d = aligned(now["loss_expanding"].rename("la"), lag["loss_expanding"].rename("lb"))
                rows.append({"variance": variance, "sample": "S7", "model": model, "a": "vix9d", "b": "vix9dlag",
                             "loss_a": d["la"].mean(), "loss_b": d["lb"].mean(),
                             **{f"loss_diff_{k}": v for k, v in contrast(d["la"] - d["lb"]).items()}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- regimes
def p4a(base=BASE):
    rows = []
    for variance in VARIANCES:
        for model in MODELS:
            def load_arm(info):
                directory = base / "regimes" / f"weekly_{variance}_S7_{info}"
                losses_ = pd.read_csv(directory / f"test_losses_{model}.csv", parse_dates=["origin_date"]).set_index("origin_date")
                effects = pd.read_csv(directory / f"effects_{model}.csv")
                arm = [c for c in losses_ if c.startswith("remove above")][0]
                band = arm.replace("remove ", "")
                top = losses_[losses_["test_band"] == losses_["test_band"].max()]
                cell = effects[(effects.arm == arm) & (effects.test_stratum == band)].iloc[0]
                return (top[arm] - top["full"]), cell, top["full"].mean()
            e_rv, cell_rv, full_rv = load_arm("rv")
            for signal in SIGNALS:
                e_s, cell_s, _ = load_arm(signal)
                d = aligned(e_rv.rename("rv"), e_s.rename("s"))
                rows.append({"variance": variance, "model": model, "signal": signal, "E_rv": d["rv"].mean(), "E_signal": d["s"].mean(),
                             "E_rv_null_q95": cell_rv["null_q95"], "E_signal_null_q95": cell_s["null_q95"],
                             "E_rv_flag_cell": bool(cell_rv["important_cellwise"]), "E_signal_flag_cell": bool(cell_s["important_cellwise"]),
                             "E_rv_flag_family": bool(cell_rv["important_familywise"]), "E_signal_flag_family": bool(cell_s["important_familywise"]),
                             "delta": 0.05 * full_rv, **contrast(d["rv"] - d["s"])})
    table = add_verdicts(pd.DataFrame(rows))
    unflagged = (table.variance == "total") & ~table.E_rv_flag_cell
    table.loc[unflagged, "verdict"] = "inconclusive (E_rv not flagged)"
    return table


# ------------------------------------------------------------------------------------------- blocks
def block_credit(o):
    """High-volatility block credit (Shapley and LOO) and split halves of the value-window Shapley values."""
    state = o["block_mean_log_rv"]
    high = state >= np.quantile(state, 0.90)
    a, b = shapley(o, 0, "A"), shapley(o, 0, "B")
    out = {"A": a, "B": b}
    for name, v in (("Shapley", (a + b) / 2), ("LOO", o["loo"][:, 0])):
        total = np.abs(v).sum()
        out[name] = float(v[high].sum() / total) if total > 0 else np.nan
    return out


def p4bc(base=BASE):
    rows, agreement = [], []
    for variance in VARIANCES:
        for model in MODELS:
            arms = {}
            for info in ("rv", *SIGNALS):
                directory = base / "blocks" / f"weekly_{variance}_S7_{info}_{model}"
                files = sorted(directory.glob("origin_*.npz"))
                if not files:
                    raise FileNotFoundError(directory)
                arms[info] = {}
                for path in files:
                    o = load(path)
                    meta = json.loads(str(o.pop("meta")))
                    arms[info][meta["origin"]] = {**block_credit(o), "ids": o["block_id"]}
            for signal in SIGNALS:
                origins = sorted(set(arms["rv"]) & set(arms[signal]))
                if len(origins) != len(arms["rv"]) or len(origins) != len(arms[signal]):
                    raise ValueError(f"{variance} {model} {signal}: arms have different origins")
                for o in origins:
                    if not np.array_equal(arms["rv"][o]["ids"], arms[signal][o]["ids"]):
                        raise ValueError("Block identities differ between information sets.")
                for method in ("Shapley", "LOO"):
                    x = np.array([arms["rv"][o][method] for o in origins])
                    y = np.array([arms[signal][o][method] for o in origins])
                    rows.append({"variance": variance, "model": model, "signal": signal, "method": method,
                                 "credit_rv": np.nanmean(x), "credit_signal": np.nanmean(y), **contrast(x - y)})
                cross = np.array([np.nanmean([rho(arms["rv"][o]["A"], arms[signal][o]["B"]), rho(arms["rv"][o]["B"], arms[signal][o]["A"])]) for o in origins])
                r0 = np.array([rho(arms["rv"][o]["A"], arms["rv"][o]["B"]) for o in origins])
                r1 = np.array([rho(arms[signal][o]["A"], arms[signal][o]["B"]) for o in origins])

                def ratio(ix):
                    return np.nanmean(cross[ix]) / np.sqrt(np.nanmean(r0[ix]) * np.nanmean(r1[ix]))
                n = len(origins)
                idx = stationary_bootstrap_indices(n, default_block_length(n), np.random.default_rng(0), DRAWS)
                with np.errstate(invalid="ignore"):
                    boot = np.array([ratio(i) for i in idx])
                agreement.append({"variance": variance, "model": model, "signal": signal, "origins": n,
                                  "cross_rank_corr": np.nanmean(cross), "reliability_rv": np.nanmean(r0), "reliability_signal": np.nanmean(r1),
                                  "disattenuated": ratio(np.arange(n)), "lo": np.nanpercentile(boot, 2.5), "hi": np.nanpercentile(boot, 97.5)})
    credit = pd.DataFrame(rows)
    shap = add_verdicts(credit[credit.method == "Shapley"])
    return pd.concat([shap, credit[credit.method == "LOO"]]), pd.DataFrame(agreement)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    args = ap.parse_args()
    out = args.base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    parts = {"p1": lambda: {"p1_substitution": p1(args.base)},
             "p2": lambda: dict(zip(("p2_advantage_tests", "p2_advantage_levels"), p2(args.base))),
             "p3": lambda: {"p3_old_crises": p3(args.base)},
             "signals": lambda: {"secondary_signals": secondary_signals(args.base)},
             "p4a": lambda: {"p4a_regime": p4a(args.base)},
             "p4bc": lambda: dict(zip(("p4b_block_credit", "p4c_agreement"), p4bc(args.base)))}
    for name, build in parts.items():
        try:
            tables = build()
        except FileNotFoundError as error:
            print(f"[{name}] skipped, missing input: {error}")
            continue
        for stem, table in tables.items():
            table.to_csv(out / f"{stem}.csv", index=False)
            shown = table[table["variance"] == "total"] if "variance" in table else table
            print(f"\n== {stem} (total variance)\n{shown.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
