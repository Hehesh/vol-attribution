"""Task lists for the amended (corrected-forecast) cluster runs: one `<script> <arguments>` line per task.

amend_regimes.txt   regime-game null calibrations and the regime placebo (run first)
amend_blocks.txt    weekly and daily-total block experiment (read by analyse_weekly_blocks.py)
amend_other.txt     block placebo, daily session block experiment, oracle calibrations
amend_pool.txt      multi-process runs (simulation layers, SPY origins, selection simulation)

Arguments are those of the original runs plus --smear and an output directory under outputs/amend/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import make_hpc_manifest as original
from scripts.run_exp import weekly_origins
from src.arms import MODELS, WEEKLY, load_weekly

AMEND = "outputs/amend"
SESSION_ORIGINS = 113
LAYER_B = ("har_v3", "xgboost_v3", "v1_context6", "v2_context12")          # garch_v3 needs no correction
LAYER_C = ("har", "har_block11", "har_block44", "har_h11", "har_h44", "har_kmeans", "xgboost", "xgboost_rich")


def regime_tasks():
    tasks = [t.replace(original.REGIMES, f"{AMEND}/weekly/regimes") + " --smear" for t in original.regime_tasks()]
    # the daily session-variance game, with the replication counts of the original calibrations
    for model in MODELS:
        for variant in original.NULL_VARIANTS:
            tasks.append(f"scripts/run_null_calibration.py --model {model} --horizon daily --variance session {variant} "
                         f"--workers 1 --out {AMEND}/des --smear")
    for variance in ("total", "session"):
        for model in MODELS:
            tasks.append(f"scripts/run_placebo_regime.py --variance {variance} --model {model}")
    return tasks


def block_tasks():
    tasks, _ = original.block_tasks()
    return [t.replace(original.BLOCKS, f"{AMEND}/weekly/blocks") + " --smear" for t in tasks]


def other_tasks():
    tasks = []
    for variance in ("total", "session"):
        rows = load_weekly("S7", variance)
        n = len(weekly_origins(rows, WEEKLY["attribution_start"], WEEKLY["block_weeks"], 4, 4))
        tasks += [f"scripts/run_placebo_blocks.py --variance {variance} --origin-index {i}" for i in range(n)]
    for model, tag, extra in (("HAR", "har", "--perms 200"), ("XGBoost", "xgb", "--perms 50 --fit-noise --curve-every 2")):
        tasks += [f"scripts/run_exp.py --model {model} --tag {tag} {extra} --output-dir {AMEND}/exp --origin-index {i} --smear"
                  for i in range(SESSION_ORIGINS)]
    for model, reps, perms in (("HAR", 100, 100), ("XGBoost", 40, 40)):
        tasks += [f"scripts/run_oracle.py --model {model} --perms {perms} --rep {i} --out {AMEND}/oracle --smear"
                  for i in range(reps)]
    tasks += [f"scripts/run_audit.py --rep {i} --out {AMEND}/audit --smear" for i in range(100)]
    for test, reps in (("lengths", 100), ("vardecomp", 60)):
        tasks += [f"scripts/run_section11.py --test {test} --rep {i} --out {AMEND}/section11 --smear" for i in range(reps)]
    return tasks


def pool_tasks(workers):
    tasks = []
    for tag in LAYER_B:
        s = json.loads((ROOT / f"outputs/layer_b/{tag}/settings.json").read_text())
        line = (f"scripts/run_layer_b.py --reps {s['reps']} --context-blocks {s['context_blocks']} --permutations "
                f"{s['permutations']} --banzhaf-draws {s['banzhaf_draws']} --tag {tag} --model {s.get('model', 'HAR')}")
        for key in ("gaps", "episodes", "forwards"):
            if key in s:
                line += f" --{key} " + " ".join(str(v) for v in s[key])
        tasks.append(line + f" --workers {workers} --output-dir {AMEND}/layer_b --smear")
    for tag in LAYER_C:
        s = json.loads((ROOT / f"outputs/layer_c/{tag}/settings.json").read_text())
        line = f"scripts/run_layer_c.py --model {s['model']} --tag {tag}"
        for key, flag in (("start", "--start"), ("step", "--step"), ("permutations", "--permutations"),
                          ("banzhaf_draws", "--banzhaf-draws"), ("subsets", "--subsets"), ("features", "--features"),
                          ("block_size", "--block-size"), ("horizon", "--horizon"), ("labels", "--labels")):
            if key in s:
                line += f" {flag} {s[key]}"
        tasks.append(line + f" --workers {workers} --output-dir {AMEND}/layer_c --smear")
    tasks.append(f"scripts/run_hssr_sim.py --reps 300 --workers {workers} --out {AMEND}/hssr --smear")
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "scripts/slurm")
    ap.add_argument("--pool-workers", type=int, default=8)
    args = ap.parse_args()
    for name, tasks in (("amend_regimes", regime_tasks()), ("amend_blocks", block_tasks()),
                        ("amend_other", other_tasks()), ("amend_pool", pool_tasks(args.pool_workers))):
        (args.out / f"{name}.txt").write_text("\n".join(tasks) + "\n")
        print(f"{name}: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
