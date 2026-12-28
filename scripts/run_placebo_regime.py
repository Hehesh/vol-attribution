"""Placebo version of the P4a contrast (docs/AMENDMENT_2026-11-29.md, section 4).

For one variance definition and model: the weekly S7 regime game with past variance, with each signal, and with
`--draws` placebo versions of each signal, all with Duan-corrected forecasts. Saves the per-week effect of removing
the top VIX band on top-band test weeks, with the in-range flags the robustness variants need.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.arms import INFO_SETS, WEEKLY, WEEKLY_MIN_ROWS, WEEKLY_NAIVE, columns_for, load_weekly
from src.placebo import Placebo
from src.regime_game import RegimeGame

SIGNALS = ("vix9d", "iv7")
SEED = 20261129


def game(frame, model, info):
    return RegimeGame(frame, WEEKLY["train_end"], model=model, min_rows=WEEKLY_MIN_ROWS, columns=columns_for(info),
                      naive_column=WEEKLY_NAIVE, smear=True)


def top_band_effect(g):
    """(effect, in-range flag) on top-band test weeks of removing the top training band."""
    top = g.n_players - 1
    keep = g.arm_keep_rows()[f"remove {g.band_names[top]}"]
    weeks = g.test_band == top
    effect = g.daily_loss_rows(keep) - g.daily_loss(g.full_mask)
    return effect[weeks], g.in_range_selector(keep)[weeks]


def run(variance, model, draws):
    frame = load_weekly("S7", variance).dropna(subset=["vix"]).reset_index(drop=True)
    fit_rows = frame[frame["target_date"] <= pd.Timestamp(WEEKLY["train_end"])]
    base = game(frame, model, "rv")
    weeks = base.test_band == base.n_players - 1
    out = {"origin_date": base.test["feature_date"][weeks].to_numpy(dtype="datetime64[D]").astype(str)}
    out["effect_rv"], out["inrange_rv"] = top_band_effect(base)
    for k, signal in enumerate(SIGNALS):
        column = INFO_SETS[signal][0]
        out[f"effect_{signal}"], out[f"inrange_{signal}"] = top_band_effect(game(frame, model, signal))
        placebo = Placebo(fit_rows, column)
        effects, inrange = np.empty((draws, weeks.sum())), np.empty((draws, weeks.sum()), dtype=bool)
        for d in range(draws):
            rng = np.random.default_rng([SEED, k, int(variance == "session"), d])
            substituted = frame.assign(**{column: placebo.draw(frame, rng)})
            effects[d], inrange[d] = top_band_effect(game(substituted, model, signal))
        out[f"placebo_{signal}"], out[f"placebo_inrange_{signal}"] = effects, inrange
        out[f"block_{signal}"], out[f"coef_{signal}"] = placebo.block, placebo.coef
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variance", default="total", choices=("total", "session"))
    ap.add_argument("--model", default="HAR", choices=("HAR", "XGBoost"))
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/amend/weekly/placebo")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"regime_{args.variance}_{args.model}.npz", **run(args.variance, args.model, args.draws))
    print(f"regime placebo {args.variance} {args.model}: {args.draws} draws per signal")


if __name__ == "__main__":
    main()
