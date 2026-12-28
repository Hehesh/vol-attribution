"""Null calibration and power of the regime-importance label."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, time
import numpy as np, pandas as pd
from src.regime_cli import add_arm_arguments, build_game, model_tag
from src.regime_null import decide, run_replicates, thresholds

def main():
    ap = argparse.ArgumentParser()
    add_arm_arguments(ap)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--power-reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--in-range", action="store_true")
    ap.add_argument("--exclude-years", type=int, nargs="*", default=[])
    ap.add_argument("--out", default="outputs/des")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    game = build_game(args)
    arms = game.arm_names()
    tag = f"{model_tag(args)}{'_inrange' if args.in_range else ''}{'_ex' + '-'.join(map(str, args.exclude_years)) if args.exclude_years else ''}"
    ex = tuple(args.exclude_years)
    kinds = ["har", "xgb"]
    t0 = time.time()

    cal, val = {}, {}
    for i, k in enumerate(kinds):
        cal[k] = run_replicates(game, k, args.reps, seed=10_000 + 100_000 * i, in_range=args.in_range, exclude_years=ex, workers=args.workers)
        val[k] = run_replicates(game, k, args.reps, seed=50_000_000 + 100_000 * i, in_range=args.in_range, exclude_years=ex, workers=args.workers)
        print(f"[{time.time()-t0:5.0f}s] null replicates, mean={k}", flush=True)
    thr = [thresholds(cal[k]) for k in kinds]

    rows = []
    for k in kinds:                               # false-positive rate of the calibrated rule on fresh null draws
        flags = [decide(e, thr) for e in val[k]]
        cell = np.mean([f[0] for f in flags], axis=0)
        fam = np.mean([f[1] for f in flags], axis=0)
        anyfam = np.mean([f[1].any() for f in flags])
        anycell = np.mean([f[0].any() for f in flags])
        # the raw rule used before calibration: effect above the size-matched random p95 is not reproduced here; report cell-wise rule
        rows.append({"null_mean": k, "cellwise_fp_mean": np.nanmean(cell), "cellwise_fp_max": np.nanmax(cell),
                     "familywise_any_fp": anyfam, "cellwise_any_fp": anycell, "familywise_cell_fp_max": np.nanmax(fam)})
    fp = pd.DataFrame(rows)
    print("\nFalse-positive rates of the calibrated rule on fresh null replicates (nominal 0.05 per cell, 0.05 family-wise)\n", fp.round(3).to_string(index=False))
    fp.to_csv(out / f"null_fp_{tag}.csv", index=False)

    pw = []
    for delta in (0.1, 0.2, 0.4):
        for band in range(game.n_players):
            for k in kinds:
                e = run_replicates(game, k, args.power_reps, seed=90_000_000 + 1000 * band, delta=delta, band=band,
                                   in_range=args.in_range, exclude_years=ex, workers=args.workers)
                flags = [decide(x, thr) for x in e]
                j = arms.index(f"remove {game.band_names[band]}")
                col = game.strata.index(band)
                pw.append({"delta": delta, "band": band, "true_mean": k,
                           "cell_power_own": np.mean([f[0][j, col] for f in flags]),
                           "familywise_power_own": np.mean([f[1][j, col] for f in flags]),
                           "familywise_any": np.mean([f[1].any() for f in flags])})
        print(f"[{time.time()-t0:5.0f}s] power delta={delta}", flush=True)
    pw = pd.DataFrame(pw)
    print("\nPower of the label for the removed band on its own test stratum\n", pw.round(3).to_string(index=False))
    pw.to_csv(out / f"null_power_{tag}.csv", index=False)

    np.savez(out / f"null_thresholds_{tag}.npz", arms=np.array(arms), **{f"cell_q_{k}": t["cell_q"] for k, t in zip(kinds, thr)},
             **{f"mean_{k}": t["mean"] for k, t in zip(kinds, thr)}, **{f"sd_{k}": t["sd"] for k, t in zip(kinds, thr)},
             **{f"maxt_{k}": np.array(t["maxt_q"]) for k, t in zip(kinds, thr)},
             **{f"inter_lo_{k}": np.nanquantile(cal[k][:, arms.index("remove both tails (<p10 and >p90)")] - cal[k][:, 0] - cal[k][:, game.n_players - 1], 0.025, axis=0) for k in kinds},
             **{f"inter_hi_{k}": np.nanquantile(cal[k][:, arms.index("remove both tails (<p10 and >p90)")] - cal[k][:, 0] - cal[k][:, game.n_players - 1], 0.975, axis=0) for k in kinds})
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
