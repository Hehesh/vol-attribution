"""Unregistered checks, run after the registered results were seen. No multiple-testing adjustment.

1. posthoc_model_comparisons.csv  HAR against XGBoost, and whether shortening the window costs XGBoost more.
2. posthoc_p1_har.csv             P1 for HAR with the smearing correction, without 2020, and without the 13 weeks
                                  (5%) with the largest absolute contrast.
3. posthoc_p4a_ex2020.csv         the P4a contrast without 2020.
4. posthoc_smearing_windows.csv   each fixed rolling window against the expanding window, with and without Duan's
                                  smearing correction (smearing is a registered sensitivity; these intervals are not).
5. posthoc_vix_state.csv          mean loss of each policy by VIX level at the origin (terciles with cutpoints from
                                  pre-2017 data). Listed in the approved plan; computed at write-up.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts import analyse_weekly
from scripts.analyse_weekly import SIGNALS, TEST_ORIGIN, aligned, contrast

BASE = analyse_weekly.BASE          # replaced by --base
OUT = BASE / "analysis"


def forecasts(variance, sample, info, model):
    return analyse_weekly.forecasts(variance, sample, info, model, BASE)


def read(tag):
    f = pd.read_csv(BASE / "windows/forecasts" / f"{tag}.csv", parse_dates=["origin_date"]).set_index("origin_date")
    return f[f.index >= TEST_ORIGIN]


def model_comparisons():
    arms = [(f"daily_{v}", (250, 500, 1000)) for v in ("session", "total")]
    arms += [(f"weekly_{v}_S7_{i}", (52, 104, 208)) for v in ("total", "session") for i in ("rv", *SIGNALS)]
    rows = []
    for stem, windows in arms:
        har, xgb = read(f"{stem}_HAR"), read(f"{stem}_XGBoost")
        for policy in ("expanding", "adaptive"):
            for days in ("all", "ex2020"):
                d = aligned(har[f"loss_{policy}"].rename("h"), xgb[f"loss_{policy}"].rename("x"))
                if days == "ex2020":
                    d = d[d.index.year != 2020]
                rows.append({"arm": stem, "quantity": f"HAR minus XGBoost loss, {policy}", "days": days,
                             "har": d.h.mean(), "xgb": d.x.mean(), **contrast(d.h - d.x)})
        for w in windows:
            d = aligned((har[f"loss_roll{w}"] - har["loss_expanding"]).rename("h"),
                        (xgb[f"loss_roll{w}"] - xgb["loss_expanding"]).rename("x"))
            rows.append({"arm": stem, "quantity": f"extra cost of the {w} window, XGBoost minus HAR", "days": "all",
                         "har": d.h.mean(), "xgb": d.x.mean(), **contrast(d.x - d.h)})
    return pd.DataFrame(rows)


def p1_har():
    rows = []
    for variance in ("total", "session"):
        rv = forecasts(variance, "S7", "rv", "HAR")
        for signal in SIGNALS:
            s = forecasts(variance, "S7", signal, "HAR")
            for w in (52, 104, 208):
                for suffix in ("", "_smear"):
                    d = aligned((rv[f"loss_roll{w}{suffix}"] - rv[f"loss_expanding{suffix}"]).rename("a"),
                                (s[f"loss_roll{w}{suffix}"] - s[f"loss_expanding{suffix}"]).rename("b"))
                    x = d.a - d.b
                    top = x.abs().sort_values(ascending=False).head(13).index
                    rows.append({"variance": variance, "signal": signal, "window": w, "smeared": bool(suffix), **contrast(x),
                                 "mean_ex2020": x[x.index.year != 2020].mean(), "mean_without_top13": x.drop(top).mean(),
                                 "median": x.median(), "loss_expanding_rv": rv[f"loss_expanding{suffix}"].mean(),
                                 "loss_expanding_signal": s[f"loss_expanding{suffix}"].mean()})
    return pd.DataFrame(rows)


def p4a_ex2020():
    rows = []
    for variance in ("total", "session"):
        for model in ("HAR", "XGBoost"):
            effect = {}
            for info in ("rv", *SIGNALS):
                d = pd.read_csv(BASE / "regimes" / f"weekly_{variance}_S7_{info}" / f"test_losses_{model}.csv",
                                parse_dates=["origin_date"]).set_index("origin_date")
                arm = [c for c in d if c.startswith("remove above")][0]
                top = d[d.test_band == d.test_band.max()]
                effect[info] = top[arm] - top["full"]
            for signal in SIGNALS:
                x = aligned(effect["rv"].rename("rv"), effect[signal].rename("s"))
                x = x[x.index.year != 2020]
                rows.append({"variance": variance, "model": model, "signal": signal, "E_rv": x.rv.mean(),
                             "E_signal": x.s.mean(), **contrast(x.rv - x.s)})
    return pd.DataFrame(rows)


def window_tags():
    daily = [(f"daily_{v}_{m}", (1000, 500, 250)) for v in ("session", "total") for m in ("HAR", "XGBoost")]
    weekly = [(f"weekly_{v}_S7_{i}_{m}", (208, 104, 52)) for v in ("total", "session") for i in ("rv", *SIGNALS)
              for m in ("HAR", "XGBoost")]
    return daily + weekly


def common(tag):
    """Test origins on which the past-only selector is defined (all of them except early in some samples)."""
    return read(tag).dropna(subset=["loss_adaptive"])


def smearing_windows():
    rows = []
    for tag, windows in window_tags():
        f = common(tag)
        for suffix in ("", "_smear"):
            for w in windows:
                d = f[f"loss_roll{w}{suffix}"] - f[f"loss_expanding{suffix}"]
                rows.append({"tag": tag, "window": w, "smeared": bool(suffix), "loss_expanding": f[f"loss_expanding{suffix}"].mean(),
                             "loss_window": f[f"loss_roll{w}{suffix}"].mean(), **contrast(d)})
    return pd.DataFrame(rows)


def vix_state():
    daily_vix = pd.read_csv(ROOT / "data/processed/daily_implied_volatility.csv", parse_dates=["date"]).set_index("date")["vix"]
    cuts = daily_vix[daily_vix.index <= "2016-12-31"].quantile([1 / 3, 2 / 3]).to_numpy()
    rows = []
    for tag, windows in window_tags():
        f = common(tag)
        state = np.searchsorted(cuts, daily_vix.reindex(f.index).to_numpy(), side="right")
        for policy in ("expanding", *[f"roll{w}" for w in windows], "adaptive"):
            for k, label in enumerate(("low", "mid", "high")):
                part = f.loc[state == k, f"loss_{policy}"]
                rows.append({"tag": tag, "policy": policy, "state": label, "n": len(part), "mean_qlike": part.mean()})
    return pd.DataFrame(rows)


def main():
    global BASE, OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    BASE = ap.parse_args().base
    OUT = BASE / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("posthoc_model_comparisons", model_comparisons), ("posthoc_p1_har", p1_har),
                        ("posthoc_p4a_ex2020", p4a_ex2020), ("posthoc_smearing_windows", smearing_windows),
                        ("posthoc_vix_state", vix_state)):
        table = build()
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"wrote {name}.csv ({len(table)} rows)")


if __name__ == "__main__":
    main()
