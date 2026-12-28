"""HSSR H4: selection regret against an oracle under a known break (src/hssr_sim.py)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from src.hssr_sim import NAMES, run_replication


def job(a):
    seed, gap, smear = a
    return run_replication(seed, gap, smear=smear)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="outputs/hssr")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(1000 * i + r + 7, g, args.smear) for i, g in enumerate(args.gaps) for r in range(args.reps)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [row for part in ex.map(job, jobs, chunksize=2) for row in part]
    df = pd.DataFrame(rows); df.to_csv(out / "sim_raw.csv", index=False)
    print(f"{len(jobs)} replications in {time.time()-t0:.0f}s")
    df["phase"] = pd.cut(df.since_break, [-10_000, -1, 250, 10_000], labels=["before break", "0-250 after", ">250 after"])
    df["regret_adaptive"] = df.loss_adaptive - df.oracle_best_loss
    for c in ("expanding", "roll500", "combination"):
        df[f"regret_{c}"] = df[f"loss_{c}"] - df.oracle_best_loss
    df["regret_best_static"] = df.loss_best_static - df.oracle_best_loss
    df["correct"] = df.chosen == df.best
    df["adapt_minus_expanding"] = df.loss_expanding - df.loss_adaptive            # positive favors adaptation
    df["adapt_minus_roll500"] = df.loss_roll500 - df.loss_adaptive
    df["adapt_minus_combination"] = df.loss_combination - df.loss_adaptive
    df["sep"] = df.loss_expanding - df.oracle_best_loss
    df["sign_agree"] = np.sign(df.val_adv_roll500_vs_expanding) == np.sign(df.oracle_adv_roll500_vs_expanding)
    g = df.groupby(["gap", "validation", "phase"], observed=True).agg(
        n=("seed", "size"), oracle_separation=("sep", "mean"), accuracy=("correct", "mean"), regret_adaptive=("regret_adaptive", "mean"),
        regret_expanding=("regret_expanding", "mean"), regret_roll500=("regret_roll500", "mean"), regret_combination=("regret_combination", "mean"),
        adapt_minus_expanding=("adapt_minus_expanding", "mean"), adapt_minus_roll500=("adapt_minus_roll500", "mean"),
        adapt_minus_combination=("adapt_minus_combination", "mean"), sign_agree=("sign_agree", "mean")).reset_index()
    g.to_csv(out / "sim_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
