"""Placebo version of the block experiment for P4b and P4c (docs/AMENDMENT_2026-11-29.md, section 4).

One task per (variance, origin), HAR only. For each signal and draw, the placebo is fitted on the rows matured by the
origin, the weekly block game is rebuilt with it, and value-window leave-one-out and both permutation halves are
computed. The permutations are those of the main run (same seed and random-number consumption), so placebo and signal
values at an origin differ only through the predictor.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_exp import weekly_origins
from src.arms import INFO_SETS, WEEKLY, columns_for, load_daily, load_weekly
from src.exp import WeeklyMultiWindowGame, _perm_half, block_state_table
from src.placebo import Placebo

SIGNALS = ("vix9d", "iv7")
SEED = 20261129
WINDOWS, WINDOW_LEN = 4, 4


def values(data, rows, date, signal, perms, seed):
    """Value-window LOO and permutation-half means of one game, using the main run's permutations."""
    game = WeeklyMultiWindowGame(data, rows, date, "HAR", windows=WINDOWS, window_len=WINDOW_LEN,
                                 columns=columns_for(signal), block_weeks=WEEKLY["block_weeks"],
                                 context_weeks=WEEKLY["context_weeks"], smear=True)
    K, rng = game.n_players, np.random.default_rng(seed)
    full = game.vec(game.full_mask)
    loo = np.array([full[0] - game.vec(game.full_mask & ~(1 << i))[0] for i in range(K)])
    half_a = _perm_half(game, K, perms, rng)[0][:, :, 0].mean(axis=0)
    rng.random((perms * K, K))          # the Bernoulli coalitions the main run draws between the two halves
    half_b = _perm_half(game, K, perms, rng)[0][:, :, 0].mean(axis=0)
    return game, loo, half_a, half_b


def placebo_rows(rows, date, signal, rng):
    """Copy of the sample in which the signal column is a placebo fitted on rows matured by the origin."""
    origin_position = int(rows.loc[rows["feature_date"] == date, "feature_position"].iat[0])
    column = INFO_SETS[signal][0]
    fit_rows = rows[rows["target_position"] <= origin_position]
    return rows.assign(**{column: Placebo(fit_rows, column).draw(rows, rng)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variance", required=True, choices=("total", "session"))
    ap.add_argument("--origin-index", type=int, required=True)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/amend/weekly/placebo/blocks")
    args = ap.parse_args()
    path = args.output_dir / args.variance / f"origin_{args.origin_index:03d}.npz"
    if path.exists():
        print(f"{path} exists; skipping")
        return
    data, rows = load_daily(args.variance), load_weekly("S7", args.variance)
    dates = weekly_origins(rows, WEEKLY["attribution_start"], WEEKLY["block_weeks"], WINDOWS, WINDOW_LEN)
    date = dates[args.origin_index]
    t0, out = time.time(), {}
    for k, signal in enumerate(SIGNALS):
        draws = {name: [] for name in ("loo", "A", "B")}
        for d in range(args.draws):
            rng = np.random.default_rng([SEED, k, int(args.variance == "session"), args.origin_index, d])
            game, loo, a, b = values(data, placebo_rows(rows, date, signal, rng), date, signal, args.perms,
                                     5000 + args.origin_index)
            for name, v in (("loo", loo), ("A", a), ("B", b)):
                draws[name].append(v)
        for name, v in draws.items():
            out[f"{name}_{signal}"] = np.array(v)
    out["block_id"] = game.blocks["block_id"].to_numpy()
    out["block_mean_log_rv"] = block_state_table(game)[0]
    meta = {"origin": str(date.date()), "index": args.origin_index, "variance": args.variance, "draws": args.draws,
            "perms": args.perms, "seconds": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    print(f"placebo blocks {args.variance} origin {args.origin_index} {meta['origin']} {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
