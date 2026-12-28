"""Collect raw coalition utilities for the block-attribution experiments (one origin per task).

Original daily runs:  python scripts/run_exp.py --model HAR --tag har --origin-index 0
Weekly arms:          python scripts/run_exp.py --model HAR --horizon weekly --variance total --sample S7 \\
                          --info vix9d --origin-index 0 --output-dir outputs/weekly/blocks
SLURM: --origin-index defaults to SLURM_ARRAY_TASK_ID.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.arms import WEEKLY, arm_tag, check_arm, columns_for, load_daily, load_weekly
from src.exp import WeeklyMultiWindowGame, collect_origin, origin_dates, save_origin


def weekly_origins(rows, start, step, windows, window_len):
    """Every `step`-th sample row from `start` that leaves room for all forward windows."""
    first = int((rows["feature_date"] < pd.Timestamp(start)).sum())
    return [rows["feature_date"].iat[i] for i in range(first, len(rows) - windows * window_len + 1, step)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=("HAR", "XGBoost"))
    ap.add_argument("--tag", default=None, help="Output subdirectory; defaults to the arm name.")
    ap.add_argument("--horizon", default="daily", choices=("daily", "weekly"))
    ap.add_argument("--variance", default="session", choices=("session", "total"))
    ap.add_argument("--sample", default="S7")
    ap.add_argument("--info", default="rv")
    ap.add_argument("--window-len", type=int, default=4, help="Weekly only: origins per forward window.")
    ap.add_argument("--origin-index", type=int, default=None, help="Defaults to SLURM_ARRAY_TASK_ID.")
    ap.add_argument("--start", default=None, help="Default 2012-01-03 (daily) or weekly.attribution_start.")
    ap.add_argument("--step", type=int, default=None, help="Origin spacing: 22-session blocks (daily, default 1) or weekly rows (default 4).")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--perms", type=int, default=100, help="Permutations per half (matched budget = perms x K fits).")
    ap.add_argument("--test-n", type=int, default=100)
    ap.add_argument("--curve-R", type=int, default=30)
    ap.add_argument("--curve-every", type=int, default=1, help="Run the m_i(k) curves at every n-th origin only.")
    ap.add_argument("--fit-noise", action="store_true")
    ap.add_argument("--list", action="store_true", help="Print the number of origins and exit.")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts (the amended primary conversion).")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/exp")
    args = ap.parse_args()

    data = load_daily(args.variance)
    weekly = args.horizon == "weekly"
    args.start = args.start or (WEEKLY["attribution_start"] if weekly else "2012-01-03")
    args.step = args.step or (WEEKLY["block_weeks"] if weekly else 1)
    if weekly:
        check_arm(args.sample, args.info)
        rows = load_weekly(args.sample, args.variance)
        dates = weekly_origins(rows, args.start, args.step, args.windows, args.window_len)
    else:
        dates = origin_dates(data, args.start, args.step, args.windows)
    if args.list:
        print(len(dates))
        return
    idx = args.origin_index if args.origin_index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    if idx >= len(dates):
        print(f"index {idx} >= {len(dates)} origins; nothing to do")
        return
    tag = args.tag or arm_tag(args.horizon, args.variance, args.sample, args.info, args.model)
    if weekly and args.window_len != 4 and args.tag is None:
        tag += f"_w{args.window_len}"
    out_path = args.output_dir / tag / f"origin_{idx:03d}.npz"
    if out_path.exists():
        print(f"{out_path} exists; skipping")
        return
    kwargs = {"max_depth": 2} if args.model == "XGBoost" else {}
    if args.smear:
        kwargs["smear"] = True
    factory = None
    if weekly:
        def factory(**kw):
            return WeeklyMultiWindowGame(data, rows, dates[idx], args.model, windows=args.windows,
                                         window_len=args.window_len, columns=columns_for(args.info),
                                         block_weeks=WEEKLY["block_weeks"], context_weeks=WEEKLY["context_weeks"], **kw)
    t0 = time.time()
    out = collect_origin(data, dates[idx], args.model, seed=5000 + idx, P=args.perms, test_n=args.test_n,
                         curve_R=args.curve_R, windows=args.windows, fit_noise=args.fit_noise,
                         curves=(idx % args.curve_every == 0), factory=factory, **kwargs)
    meta = {"model": args.model, "origin": str(pd.Timestamp(dates[idx]).date()), "index": idx, "seed": 5000 + idx,
            "seconds": round(time.time() - t0, 1), **{k: str(v) for k, v in vars(args).items() if k != "model"}}
    save_origin(out_path, out, meta)
    print(f"{tag} origin {idx} {meta['origin']} K={out['K']} fits={out['fits']} {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
