"""Layer C: run out-of-time attribution validity over many SPY forecast origins."""
from __future__ import annotations

# Import torch BEFORE anything that loads xgboost: the two ship conflicting OpenMP runtimes on macOS and
# the reverse order segfaults. Torch is needed only for the neural-network arm.
try:
    import torch  # noqa: F401
except ImportError:
    torch = None
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.empirical import run_origin
from src.forecasting import load_forecasting_data

_DATA = None
LAGS = [f"lag_{k}" for k in range(22)]


def prepare_data(rich=False):
    """Forecasting frame plus the raw 22-lag log-RV window (NN) and, optionally, richer features."""
    data = load_forecasting_data()
    data = data.assign(**{f"lag_{k}": data["log_rv_1"].shift(k) for k in range(22)})
    if rich:
        from src.data.extra_features import add_rich_features
        data = add_rich_features(data)
    return data


def _init(rich):
    global _DATA
    _DATA = prepare_data(rich)


def _task(args):
    date, model, perms, draws, subsets, seed, kwargs, extra = args
    return run_origin(_DATA, date, model, permutations=perms, banzhaf_draws=draws, n_subsets=subsets,
                      seed=seed, **extra, **kwargs)


def origin_dates(data, start, step_blocks, block=22, window=44):  # window = 2 x horizon
    """Origins spaced step_blocks*22 sessions apart, leaving room for the value and evaluation windows."""
    first = int(np.flatnonzero(data["date"] >= pd.Timestamp(start))[0])
    positions = range(first, len(data) - window, block * step_blocks)
    return [data["date"].iloc[p] for p in positions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("HAR", "GARCH", "XGBoost", "NN"))
    parser.add_argument("--start", default="2012-01-03")
    parser.add_argument("--step", type=int, default=1, help="Origin spacing in 22-session blocks.")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--banzhaf-draws", type=int, default=1000)
    parser.add_argument("--subsets", type=int, default=100)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--features", choices=("har", "rich"), default="har",
                        help="Feature arm for XGBoost / NN. 'har' = matched information set.")
    parser.add_argument("--block-size", type=int, default=22, help="Robustness: sessions per block.")
    parser.add_argument("--horizon", type=int, default=22, help="Robustness: value/evaluation window length.")
    parser.add_argument("--labels", choices=("tercile", "kmeans"), default="tercile", help="Regime-group labelling rule.")
    parser.add_argument("--max-origins", type=int, default=None)
    parser.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/layer_c")
    args = parser.parse_args()
    tag = args.tag or args.model.lower()

    data = load_forecasting_data()
    rich = args.features == "rich"
    dates = origin_dates(data, args.start, args.step, window=2 * args.horizon)[: args.max_origins]
    kwargs = {}
    if args.model == "XGBoost":
        kwargs = {"max_depth": 2}                                  # depth selected on the 2018-19 validation
        if rich:
            from src.data.extra_features import RICH_COLUMNS
            kwargs["feature_columns"] = RICH_COLUMNS
    elif args.model == "NN":
        kwargs = {"feature_columns": LAGS, "seeds": (0, 1, 2), "epochs": 150}
        if rich:
            from src.data.extra_features import RICH_COLUMNS
            kwargs["feature_columns"] = LAGS + RICH_COLUMNS[3:]
    if args.smear and args.model != "GARCH":
        kwargs["smear"] = True
    extra = {"horizon": args.horizon, "block_size": args.block_size, "labels": args.labels}
    tasks = [(d, args.model, args.permutations, args.banzhaf_draws, args.subsets, 1000 + i, kwargs, extra)
             for i, d in enumerate(dates)]
    print(f"{args.model}: {len(tasks)} origins {dates[0].date()} .. {dates[-1].date()}, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(rich,)) as pool:
        results = list(pool.map(_task, tasks, chunksize=1))
    metrics = pd.DataFrame([r for rows, _ in results for r in rows])
    values = pd.DataFrame([r for _, rows in results for r in rows])
    out = args.output_dir / tag
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "origin_metrics.csv", index=False)
    values.to_csv(out / "block_values.csv", index=False)
    (out / "settings.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "output_dir": os.path.relpath(args.output_dir, REPO_ROOT), "origins": len(dates), "xgboost_max_depth": kwargs.get("max_depth"),
         "feature_columns": kwargs.get("feature_columns")},
        indent=2) + "\n")
    print(f"Saved {len(metrics)} metric rows and {len(values)} block values to {out}", flush=True)


if __name__ == "__main__":
    main()
