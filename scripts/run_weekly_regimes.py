"""Run the VIX-band game for every arm whose null calibrations are present (after the cluster array).

Reads outputs/weekly/regimes/<arm>/null_thresholds_*.npz and writes effects, attribution, per-row test losses
and size-matched controls next to them. Then collects one summary table.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

DROP = {"--power-reps": 1, "--workers": 1, "--in-range": 0, "--exclude-years": 1}


def game_runs(manifest: Path):
    """One regime-game run per (arm, model, depth, cutpoints), derived from the calibration lines."""
    runs = {}
    for line in manifest.read_text().splitlines():
        if not line.startswith("scripts/run_null_calibration.py"):
            continue
        tokens, kept, i = shlex.split(line)[1:], [], 0
        while i < len(tokens):
            if tokens[i] in DROP:
                i += 1 + DROP[tokens[i]]
                continue
            kept.append(tokens[i])
            i += 1
        runs[" ".join(kept)] = kept
    return list(runs.values())


def option(tokens, key, default=None):
    return tokens[tokens.index(key) + 1] if key in tokens else default


def run_one(tokens):
    done = subprocess.run([sys.executable, str(ROOT / "scripts/run_regime_game.py"), *tokens], cwd=ROOT,
                          capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    if done.returncode:
        raise RuntimeError(f"{tokens} failed:\n{done.stderr[-3000:]}")
    out = Path(option(tokens, "--out"))
    depth = f"_d{option(tokens, '--depth')}" if "--depth" in tokens else ""
    cuts = ""
    if "--cuts" in tokens:
        values, i = [], tokens.index("--cuts") + 1
        while i < len(tokens) and not tokens[i].startswith("--"):
            values.append(f"{float(tokens[i]):g}")
            i += 1
        cuts = "_cuts" + "-".join(values)
    stem = f"{option(tokens, '--model')}{depth}{cuts}"
    (out / f"game_{stem}.log").write_text(done.stdout)
    return out, stem


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT / "scripts/slurm/manifest.txt")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary", type=Path, default=ROOT / "outputs/weekly/regimes/summary.csv")
    args = ap.parse_args()
    runs = game_runs(args.manifest)
    missing = []
    for tokens in runs:
        if not list(Path(ROOT / option(tokens, "--out")).glob("null_thresholds_*.npz")):
            missing.append(" ".join(tokens))
    if missing:
        raise SystemExit("Calibrations missing for:\n" + "\n".join(missing))
    with ThreadPoolExecutor(args.workers) as pool:
        done = list(pool.map(run_one, runs))
    rows = []
    for out, stem in done:
        arm = out.name
        variants = [("all test rows", f"effects_{stem}.csv"), ("in-range rows", f"effects_{stem}_in-range.csv"),
                    ("excluding 2020", f"effects_{stem}_excluding_2020.csv")]
        att = pd.read_csv(ROOT / out / f"attribution_{stem}.csv").set_index("method")["fidelity_spearman"]
        for variant, name in variants:
            if not (ROOT / out / name).exists():
                continue
            t = pd.read_csv(ROOT / out / name)
            removal = t[t.arm.str.startswith("remove above")]
            top = removal[removal.test_stratum == removal.arm.str.replace("remove ", "", regex=False)].iloc[0]
            overall = removal[removal.test_stratum == "all"].iloc[0]
            rows.append({"arm": arm, "model_spec": stem, "variant": variant, "top_effect_on_top_days": top.effect,
                         "null_q95": top.null_q95, "flag_cell": bool(top.important_cellwise), "flag_family": bool(top.important_familywise),
                         "top_effect_all_days": overall.effect, "cellwise_flags": int(t.important_cellwise.sum()),
                         "familywise_flags": int(t.important_familywise.sum()),
                         **{f"fidelity_{m}": att.get(m) for m in ("LOO", "Shapley", "Banzhaf")}})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.summary, index=False)
    pd.set_option("display.width", 250)
    print(f"{len(done)} regime games")
    print(summary[summary.model_spec.isin(["HAR", "XGBoost"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
