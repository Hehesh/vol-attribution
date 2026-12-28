"""Write the task manifest for the Slurm array: one line per single-core task.

Each line is `<script> <arguments>`; scripts/slurm/weekly_array.sbatch runs line SLURM_ARRAY_TASK_ID (from 0).
Block tasks collect one origin of one arm; regime tasks run one null calibration of one arm.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.arms import MODELS, VARIANCES_ALL, arm_tag

BLOCKS = "outputs/weekly/blocks"
REGIMES = "outputs/weekly/regimes"
BUDGET = {"HAR": "--perms 200 --curve-every 1", "XGBoost": "--perms 50 --curve-every 2 --fit-noise"}   # as the daily runs
NULL_VARIANTS = ("--power-reps 200", "--power-reps 200 --in-range", "--power-reps 200 --exclude-years 2020",
                 "--power-reps 100 --cuts 5 50 95", "--power-reps 100 --cuts 33 67", "--power-reps 100 --cuts 10 30 70 90")


def weekly_arms():
    """(variance, sample, information set) arms shared by the regime and block experiments."""
    primary = [(v, s, i) for v in VARIANCES_ALL for s, i in (("S7", "rv"), ("S7", "vix9d"), ("S7", "iv7"), ("L", "rv"))]
    secondary = [("total", "S14", i) for i in ("rv", "vix9d", "iv7", "iv14")]
    return primary, secondary


def n_origins(arguments: str) -> int:
    out = subprocess.run([sys.executable, str(ROOT / "scripts/run_exp.py"), *arguments.split(), "--list"],
                         check=True, capture_output=True, text=True, cwd=ROOT)
    return int(out.stdout.strip().splitlines()[-1])


def block_tasks():
    primary, secondary = weekly_arms()
    arms = []
    for variance, sample, info in [*primary, *secondary]:
        arms.append((f"--horizon weekly --variance {variance} --sample {sample} --info {info}", ""))
    for variance, sample, info in primary:                       # 13-week windows, primary variance
        if variance == "total":
            arms.append((f"--horizon weekly --variance {variance} --sample {sample} --info {info}", "--window-len 13"))
    arms.append(("--horizon daily --variance total", ""))
    counts, tasks = {}, []
    for arm, extra in arms:
        for model in MODELS:
            base = f"--model {model} {arm} {extra}".strip()
            counts[base] = n_origins(base)
            for i in range(counts[base]):
                tasks.append(f"scripts/run_exp.py {base} {BUDGET[model]} --origin-index {i} --output-dir {BLOCKS}")
    return tasks, counts


def regime_tasks():
    primary, secondary = weekly_arms()
    tasks = []
    for variance, sample, info in [*primary, *secondary]:
        arm = f"--horizon weekly --variance {variance} --sample {sample} --info {info}"
        out = f"{REGIMES}/weekly_{variance}_{sample}_{info}"
        for model in MODELS:
            for variant in NULL_VARIANTS:
                tasks.append(f"scripts/run_null_calibration.py --model {model} {arm} {variant} --workers 1 --out {out}")
        if (variance, sample) == ("total", "S7"):
            tasks.append(f"scripts/run_null_calibration.py --model XGBoost --depth 2 {arm} --power-reps 200 --workers 1 --out {out}")
    for model in MODELS:
        for variant in NULL_VARIANTS:
            tasks.append(f"scripts/run_null_calibration.py --model {model} --horizon daily --variance total {variant} "
                         f"--workers 1 --out {REGIMES}/daily_total")
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "scripts/slurm")
    args = ap.parse_args()
    blocks, counts = block_tasks()
    regimes = regime_tasks()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.txt").write_text("\n".join([*regimes, *blocks]) + "\n")
    for arm, n in counts.items():
        print(f"{n:4d} origins  {arm}")
    print(f"\n{len(regimes)} regime tasks (indices 0-{len(regimes) - 1}), {len(blocks)} block tasks "
          f"(indices {len(regimes)}-{len(regimes) + len(blocks) - 1}); total {len(regimes) + len(blocks)}")
    assert arm_tag("daily", "total", "", "", "HAR") == "daily_total_HAR"


if __name__ == "__main__":
    main()
