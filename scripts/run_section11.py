"""Audit, window-length and variance-decomposition tests, one replication per task.

python scripts/run_section11.py --test lengths --rep 0     # Test 1
python scripts/run_section11.py --test vardecomp --rep 0   # Test 2
"""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.oracle_cal import OracleSpec, lengths_replication, variance_decomposition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=("lengths", "vardecomp"))
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/section11")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    args = ap.parse_args()
    rep = args.rep if args.rep is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    dest = args.out / args.test
    dest.mkdir(parents=True, exist_ok=True)
    if args.test == "lengths":
        out = dest / f"rep_{rep:03d}.csv"
        if not out.exists():
            spec = OracleSpec(model="HAR", gap=0.0, perms=args.perms, extra_blocks=3, smear=args.smear)
            pd.DataFrame(lengths_replication(spec, seed=20_000 + rep)).to_csv(out, index=False)
    else:
        for gap in (0.0, 1.0):
            out_p, out_s = dest / f"players_gap{gap}_rep{rep:03d}.csv", dest / f"summary_gap{gap}_rep{rep:03d}.csv"
            if not out_s.exists():
                players, summary = variance_decomposition(seed=30_000 + rep, gap=gap, smear=args.smear)
                pd.DataFrame(players).to_csv(out_p, index=False)
                pd.DataFrame(summary).to_csv(out_s, index=False)


if __name__ == "__main__":
    main()
