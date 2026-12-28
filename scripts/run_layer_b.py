"""Layer B: run the regime-switching simulation grid and summarise Shapley vs. LOO.

Replications use independent seeds, so ordinary percentile bootstraps over
replications are valid here (the block bootstrap is needed only for SPY origins).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.sim_regime import SimSpec, run_replication

GAPS, EPISODES, FORWARDS = (0.0, 0.5, 1.0), (1, 2, 4, 8), ("stress", "mixed")
METRICS = ("lds_10", "lds_25", "lds_50", "lds_75", "removal_auc")


def task(args):
    spec_kwargs, seed, permutations, banzhaf_draws = args
    return run_replication(SimSpec(**spec_kwargs), seed, permutations=permutations, banzhaf_draws=banzhaf_draws)


def bootstrap_median_ci(values, rng, draws=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan, np.nan
    meds = np.median(values[rng.integers(len(values), size=(draws, len(values)))], axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def summarise(df, seed=0):
    """Per cell: median metric by method, and paired Shapley-minus-LOO differences."""
    rng = np.random.default_rng(seed)
    keys = ["gap", "episodes", "forward"]
    medians = df.groupby(keys + ["method"])[list(METRICS)].median().reset_index()
    rows = []
    for cell, group in df.groupby(keys):
        wide = {m: group[group.method == m].set_index("seed") for m in ("LOO", "Shapley", "Banzhaf")}
        row = dict(zip(keys, cell))
        row["interaction_share"] = float(group["interaction_share"].median())
        row["stress_true_effect"] = float(group["stress_true_effect"].median())
        for metric in METRICS:
            diff = (wide["Shapley"][metric] - wide["LOO"][metric]).dropna()
            lo, hi = bootstrap_median_ci(diff, rng)
            row[f"{metric}_shap_minus_loo"] = float(diff.median())
            row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = lo, hi
            # LDS: higher is better. Removal AUC: more negative (utility falls faster) is better.
            better = (diff < 0) if metric == "removal_auc" else (diff > 0)
            row[f"{metric}_shap_better_rate"] = float(better.mean())
        if cell[0] > 0:
            for m in ("LOO", "Shapley", "Banzhaf"):
                ratio = wide[m]["stress_value_sum"] / wide[m]["stress_true_effect"]
                row[f"stress_ratio_{m.lower()}"] = float(ratio.median())
        rows.append(row)
    return medians, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--context-blocks", type=int, default=12)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--banzhaf-draws", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--tag", default="v2_context12")
    parser.add_argument("--model", default="HAR", choices=("HAR", "XGBoost", "GARCH"))
    parser.add_argument("--gaps", type=float, nargs="+", default=list(GAPS))
    parser.add_argument("--episodes", type=int, nargs="+", default=list(EPISODES))
    parser.add_argument("--forwards", nargs="+", default=list(FORWARDS))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/layer_b")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    parser.add_argument("--summarize-only", action="store_true", help="Recompute summaries from saved replications.")
    args = parser.parse_args()
    if args.summarize_only:
        out = args.output_dir / args.tag
        medians, summary = summarise(pd.read_csv(out / "replications.csv"))
        medians.to_csv(out / "medians_by_method.csv", index=False)
        summary.to_csv(out / "paired_summary.csv", index=False)
        print(f"Re-summarised {out}")
        return
    if args.smoke:
        args.reps, args.permutations, args.banzhaf_draws = 2, 10, 100

    cells = list(itertools.product(args.gaps, args.episodes, args.forwards))
    tasks = [({"gap": g, "episodes": k, "forward": f, "context_blocks": args.context_blocks,
               "model": args.model, "smear": args.smear},
              1000 * i + r, args.permutations, args.banzhaf_draws)
             for i, (g, k, f) in enumerate(cells) for r in range(args.reps)]
    print(f"{len(cells)} cells x {args.reps} reps = {len(tasks)} replications on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(task, tasks, chunksize=2))
    df = pd.DataFrame([row for rows in results for row in rows])
    out = args.output_dir / args.tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "replications.csv", index=False)
    medians, summary = summarise(df)
    medians.to_csv(out / "medians_by_method.csv", index=False)
    summary.to_csv(out / "paired_summary.csv", index=False)
    (out / "settings.json").write_text(json.dumps({**vars(args), "output_dir": os.path.relpath(args.output_dir, REPO_ROOT),
                                                   "spec_defaults": asdict(SimSpec())}, indent=2, default=str) + "\n")
    pd.set_option("display.width", 250)
    show = ["gap", "episodes", "forward", "interaction_share", "lds_25_shap_minus_loo", "lds_50_shap_minus_loo",
            "lds_75_shap_minus_loo", "removal_auc_shap_minus_loo", "removal_auc_shap_better_rate"]
    print(summary[show].round(3).to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
