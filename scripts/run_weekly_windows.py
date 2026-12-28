"""Training-window comparison for every weekly and daily arm (docs/WEEKLY_PREREG.md, section 4).

Stage `forecast` writes one file of forecasts and past-only policies per run.
Stage `summarise` turns each file into loss tables, pairwise comparisons and a model confidence set.
The registered cross-run contrasts are computed by scripts/analyse_weekly.py.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from arch.bootstrap import MCS

from scripts.run_hssr_final import boot_ci, stat_block
from src.arms import SAMPLE_INFO, VARIANCES_ALL, WEEKLY, WEEKLY_RULES, columns_for, load_daily, load_weekly
from src.forecasting import losses
from src.sample_rules import RULES, add_conservative, add_policies, dm_test, rule_forecasts, switching_rate

OUT = ROOT / "outputs/weekly/windows"
TAU = 3.0                                                  # inherited from the daily development period, not retuned
TEST_ORIGIN = pd.Timestamp(WEEKLY["test_origin_start"])
MODEL_SPECS = {"HAR": ("HAR", {}), "XGBoost": ("XGBoost", {}), "XGBoost_d2": ("XGBoost", {"max_depth": 2})}


def runs() -> list[dict]:
    """Every (horizon, variance, sample, information set, model specification)."""
    out = []
    for variance in VARIANCES_ALL:
        for sample, infos in SAMPLE_INFO.items():
            for info in infos:
                for spec in MODEL_SPECS:
                    # depth-2 and the timing / encompassing information sets are sensitivities on the primary variance
                    if variance != "total" and (spec == "XGBoost_d2" or info in ("vix9dlag", "vix9d+iv7")):
                        continue
                    out.append({"horizon": "weekly", "variance": variance, "sample": sample, "info": info, "spec": spec})
        for spec in MODEL_SPECS:
            out.append({"horizon": "daily", "variance": variance, "sample": "daily", "info": "rv", "spec": spec})
    return out


def tag_of(run) -> str:
    stem = f"daily_{run['variance']}" if run["horizon"] == "daily" else f"weekly_{run['variance']}_{run['sample']}_{run['info']}"
    return f"{stem}_{run['spec']}"


def forecast_run(run, out=OUT):
    model, kwargs = MODEL_SPECS[run["spec"]]
    if run["horizon"] == "daily":
        rules, validations = RULES, (250,)
        fc = rule_forecasts(load_daily(run["variance"]), rules, model=model, smearing=True, **kwargs)
    else:
        rows = load_weekly(run["sample"], run["variance"])
        # On the long sample only the expanding window differs from S7 at test origins; the rest are identical.
        rules, validations = WEEKLY_RULES, (WEEKLY["validation"], *WEEKLY["validation_sensitivity"])
        fc = rule_forecasts(rows=rows, rules=rules, columns=columns_for(run["info"]), model=model, smearing=True, **kwargs)
    main_v = validations[0]
    full = add_conservative(add_policies(fc, rules, main_v), rules, main_v, TAU)
    for v in validations[1:]:
        other = add_policies(fc, rules, v)
        for column in ("selected", "adaptive", "loss_adaptive"):
            full[f"{column}_v{v}"] = other[column]
    for rule in rules:
        full[f"loss_{rule}_smear"] = losses(full["actual"].to_numpy(), full[f"{rule}_smear"].to_numpy())[0]
    path = Path(out) / "forecasts" / f"{tag_of(run)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(path, index=False)
    return tag_of(run), len(full)


def summarise_run(run, out=OUT):
    out, tag = Path(out), tag_of(run)
    fc = pd.read_csv(out / "forecasts" / f"{tag}.csv", parse_dates=["origin_date", "target_date"])
    rules = list(RULES if run["horizon"] == "daily" else WEEKLY_RULES)
    test = fc[fc["origin_date"] >= TEST_ORIGIN]
    policies = [*rules, "combination", "adaptive", "conservative"]
    # All policies are compared on the same origins: those where the past-only selector is already defined.
    common = test.dropna(subset=["loss_adaptive", "loss_conservative"]).reset_index(drop=True)
    table = pd.DataFrame({"tag": tag, "policy": policies,
                          "mean_qlike_all_test": [test[f"loss_{p}"].mean() for p in policies],
                          "n_all_test": [int(test[f"loss_{p}"].notna().sum()) for p in policies],
                          "mean_qlike_common": [common[f"loss_{p}"].mean() for p in policies], "n_common": len(common),
                          "mean_qlike_common_ex2020": [common.loc[common.target_date.dt.year != 2020, f"loss_{p}"].mean() for p in policies]})
    losses_ = pd.DataFrame({p: common[f"loss_{p}"] for p in policies})
    duplicate = {c: next(k for k in losses_ if np.array_equal(losses_[k], losses_[c])) for c in losses_}
    unique = losses_[[c for c in losses_ if duplicate[c] == c]]
    block = max(int(round(np.median([stat_block(unique[c].to_numpy()) for c in unique]))), 2)
    mcs = MCS(unique, size=0.10, reps=1000, block_size=block, method="R", seed=0)
    mcs.compute()
    table["in_mcs10"] = [duplicate[p] in set(mcs.included) for p in policies]
    pairs = []
    for a, b in [(r, "expanding") for r in rules if r != "expanding"] + [("adaptive", "expanding"), ("combination", "expanding"), ("conservative", "expanding")]:
        d = (common[f"loss_{b}"] - common[f"loss_{a}"]).to_numpy()
        mean, lo, hi, blk = boot_ci(d)
        stat, p = dm_test(d) if np.any(d) else (np.nan, np.nan)
        pairs.append({"tag": tag, "a": a, "b": b, "gain_of_a": mean, "lo": lo, "hi": hi, "block": blk, "dm_hln": stat, "dm_p": p, "n": len(d)})
    info = {"tag": tag, "switching_rate": switching_rate(fc.loc[fc.origin_date >= TEST_ORIGIN, "selected"]),
            **{f"share_{r}": float((common["selected"] == r).mean()) for r in rules}}
    for column in [c for c in fc if c.startswith("loss_adaptive_v")]:
        info[f"mean_{column}"] = float(test[column].mean())
        info[f"n_{column}"] = int(test[column].notna().sum())
        shared = test.dropna(subset=[column, "loss_adaptive"])
        info[f"main_on_same_origins_{column}"] = float(shared["loss_adaptive"].mean())
        info[f"mean_shared_{column}"] = float(shared[column].mean())
    return table, pd.DataFrame(pairs), info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("forecast", "summarise"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.stage == "forecast":
        todo = runs()
        with ProcessPoolExecutor(args.workers) as pool:
            for tag, n in pool.map(forecast_run, todo, [args.out] * len(todo)):
                print(f"{tag}: {n} origins", flush=True)
        return
    results = [summarise_run(r, args.out) for r in runs()]
    pd.concat([r[0] for r in results]).to_csv(args.out / "policy_losses.csv", index=False)
    pd.concat([r[1] for r in results]).to_csv(args.out / "pairwise.csv", index=False)
    pd.DataFrame([r[2] for r in results]).to_csv(args.out / "selection.csv", index=False)
    print(f"summarised {len(results)} runs into {args.out}")


if __name__ == "__main__":
    main()
