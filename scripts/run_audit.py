"""Audit of the oracle break-detection statistic: one replication (all gaps, all origins) per task."""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.oracle_cal import OracleSpec, audit_replication


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/audit")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    args = ap.parse_args()
    rep = args.rep if args.rep is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"rep_{rep:03d}.csv"
    if path.exists():
        return
    rows = []
    for gap in args.gaps:                                    # same seed offsets as the first run (run_oracle.py)
        rows += audit_replication(OracleSpec(model="HAR", gap=gap, perms=args.perms, smear=args.smear),
                                  seed=10_000 + rep)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
