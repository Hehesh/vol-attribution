"""Corrected-conversion version of the training-window files (docs/AMENDMENT_2026-11-29.md, section 1).

The stored runs of scripts/run_weekly_windows.py hold, for every rule, both the uncorrected forecast and its Duan
factor times it (`<rule>_smear`), computed from each fit's own training residuals. This rebuilds every policy from
the corrected forecasts, so that validation losses, selection, combination and evaluation use one conversion. Nothing
is refitted. `--conversion raw` rebuilds the uncorrected files instead, as a check against the stored ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.run_weekly_windows import TAU, runs, tag_of
from src.arms import WEEKLY, WEEKLY_RULES
from src.forecasting import losses
from src.sample_rules import RULES, add_conservative, add_policies, use_corrected

BASE_COLUMNS = ["origin_date", "target_date", "actual", "n_eligible"]


def rebuild(stored: pd.DataFrame, horizon: str, tau: float, conversion: str = "smear") -> pd.DataFrame:
    daily = horizon == "daily"
    rules = RULES if daily else WEEKLY_RULES
    validations = (250,) if daily else (WEEKLY["validation"], *WEEKLY["validation_sensitivity"])
    fc = stored[[*BASE_COLUMNS, *rules, *[f"{r}_smear" for r in rules]]].copy()
    if conversion == "smear":
        fc = use_corrected(fc, rules)
    main_v = validations[0]
    full = add_conservative(add_policies(fc, rules, main_v), rules, main_v, tau)
    for v in validations[1:]:
        other = add_policies(fc, rules, v)
        for column in ("selected", "adaptive", "loss_adaptive"):
            full[f"{column}_v{v}"] = other[column]
    for rule in rules:
        full[f"loss_{rule}_smear"] = losses(full["actual"].to_numpy(), full[f"{rule}_smear"].to_numpy())[0]
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT / "outputs/weekly/windows/forecasts")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/amend/weekly/windows")
    ap.add_argument("--tuning", type=Path, default=ROOT / "outputs/amend/hssr/dev_tuning.json",
                    help="Repeated daily development tuning; its threshold is inherited.")
    ap.add_argument("--conversion", choices=("smear", "raw"), default="smear")
    args = ap.parse_args()
    tau = json.loads(args.tuning.read_text())["tau_star"] if args.conversion == "smear" else TAU
    (args.out / "forecasts").mkdir(parents=True, exist_ok=True)
    for run in runs():
        tag = tag_of(run)
        stored = pd.read_csv(args.source / f"{tag}.csv", parse_dates=["origin_date", "target_date"])
        rebuild(stored, run["horizon"], tau, args.conversion).to_csv(args.out / "forecasts" / f"{tag}.csv", index=False)
    print(f"rebuilt {len(runs())} runs with conversion={args.conversion}, conservative threshold {tau}, into {args.out}")


if __name__ == "__main__":
    main()
