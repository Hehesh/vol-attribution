"""Oracle calibration: one simulated path (all origins, all requested gaps) per task.

python scripts/run_oracle.py --model HAR --rep 0 --gaps 0 0.5 1
SLURM uses SLURM_ARRAY_TASK_ID as the replication index.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.oracle_cal import OracleSpec, run_replication


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("HAR", "XGBoost"))
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--perms", type=int, default=40)
    ap.add_argument("--continuations", type=int, default=300)
    ap.add_argument("--origins", type=int, nargs="+", default=[44, 46, 48, 50, 52, 54, 56, 58, 60])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/oracle")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    args = ap.parse_args()
    rep = args.rep if args.rep is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    dest = args.out / args.model.lower()
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"rep_{rep:03d}.csv"
    if path.exists():
        print(f"{path} exists; skipping")
        return
    rows, t0 = [], time.time()
    for gap in args.gaps:
        spec = OracleSpec(model=args.model, gap=gap, perms=args.perms, continuations=args.continuations,
                          origins=tuple(args.origins), smear=args.smear)
        # The same seed gives the same shocks across gaps (common random numbers) for a paired comparison.
        rows += run_replication(spec, seed=10_000 + rep)
        print(f"rep {rep} gap {gap} done {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
