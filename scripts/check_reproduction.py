"""Check that the default (uncorrected) code paths still reproduce stored results after the amendment's changes.

Reruns a small sample of each experiment family without `--smear` and compares with the saved outputs.
Writes outputs/amend/summary/reproduction.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
try:                                  # torch must precede xgboost on macOS; not needed on the cluster
    import torch  # noqa: F401
except ImportError:
    pass
import glob
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

OUT = ROOT / "outputs/amend/summary"
RESULTS = []


def run(*args):
    done = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{args} failed:\n{done.stderr[-3000:]}")


def record(check, difference, tolerance, compared):
    RESULTS.append({"check": check, "max_abs_difference": float(difference), "tolerance": tolerance,
                    "values_compared": int(compared), "passed": bool(difference <= tolerance)})
    print(f"{check:55s} max|diff| {difference:.2e} (n={compared})", flush=True)


def frames(check, new, old, tolerance=1e-8):
    if len(new) != len(old):
        return record(check, np.inf, tolerance, 0)
    columns = [c for c in old.columns if c in new.columns and pd.api.types.is_numeric_dtype(old[c])]
    a, b = new[columns].to_numpy(float), old[columns].to_numpy(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return record(check, np.inf, tolerance, a.size)
    record(check, np.nanmax(np.abs(a - b)), tolerance, a.size)


def arrays(check, new, old, tolerance=1e-8):
    with np.load(new) as a, np.load(old) as b:
        keys = [k for k in b.files if k != "meta"]
        worst, n = 0.0, 0
        for k in keys:
            x, y = np.asarray(a[k]), np.asarray(b[k])
            if x.shape != y.shape:
                return record(check, np.inf, tolerance, 0)
            if x.dtype.kind in "fiub":
                worst = max(worst, float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0)
                n += x.size
    record(check, worst, tolerance, n)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="repro_"))
    # block experiments: one daily and two weekly origins
    run("scripts/run_exp.py", "--model", "HAR", "--tag", "har", "--perms", 200, "--origin-index", 0, "--output-dir", tmp)
    arrays("REG daily HAR origin 0", tmp / "har/origin_000.npz", ROOT / "outputs/exp/har/origin_000.npz")
    for model, extra in (("HAR", ["--perms", 200]), ("XGBoost", ["--perms", 50, "--curve-every", 2, "--fit-noise"])):
        tag = f"weekly_total_S7_rv_{model}"
        run("scripts/run_exp.py", "--model", model, "--horizon", "weekly", "--variance", "total", "--sample", "S7",
            "--info", "rv", *extra, "--origin-index", 0, "--output-dir", tmp)
        arrays(f"WKL9 {tag} origin 0", tmp / tag / "origin_000.npz", ROOT / "outputs/weekly/blocks" / tag / "origin_000.npz")
    # regime games, using the stored null thresholds
    for out_name, args, stem in (("des", ["--model", "HAR"], "HAR"), ("des", ["--model", "XGBoost"], "XGBoost"),
                                 ("weekly/regimes/weekly_total_S7_rv", ["--model", "HAR", "--horizon", "weekly",
                                  "--variance", "total", "--sample", "S7", "--info", "rv"], "HAR")):
        stored = ROOT / "outputs" / out_name
        target = tmp / out_name
        target.mkdir(parents=True, exist_ok=True)
        for f in stored.glob(f"null_thresholds_{stem}*.npz"):
            shutil.copy(f, target)
        run("scripts/run_regime_game.py", *args, "--out", target)
        for name in (f"effects_{stem}.csv", f"attribution_{stem}.csv"):
            frames(f"RGM {out_name} {name}", pd.read_csv(target / name), pd.read_csv(stored / name))
    # selection: development tuning and final period
    h = tmp / "hssr"
    run("scripts/run_hssr_final.py", "dev", "--out", h)
    run("scripts/run_hssr_final.py", "final", "--out", h)
    for name in ("final_policy_losses.csv", "final_pairwise.csv", "final_mcs.csv", "final_validation_sensitivity.csv"):
        frames(f"SEL {name}", pd.read_csv(h / name), pd.read_csv(ROOT / "outputs/hssr" / name))
    # window files rebuilt from the stored forecasts
    w = tmp / "windows"
    run("scripts/make_corrected_windows.py", "--conversion", "raw", "--out", w)
    worst, n = 0.0, 0
    for path in sorted((ROOT / "outputs/weekly/windows/forecasts").glob("*.csv")):
        new, old = pd.read_csv(w / "forecasts" / path.name), pd.read_csv(path)
        columns = [c for c in old.columns if c in new.columns and pd.api.types.is_numeric_dtype(old[c])]
        if set(old.columns) - set(new.columns):
            worst = np.inf
            break
        a, b = new[columns].to_numpy(float), old[columns].to_numpy(float)
        worst, n = max(worst, float(np.nanmax(np.abs(a - b)))), n + a.size
    # losses are recomputed from forecasts that went through CSV text, hence the looser tolerance
    record("WKL windows rebuilt from stored forecasts", worst, 1e-9, n)
    # one oracle replication (stored run was made on the cluster)
    run("scripts/run_oracle.py", "--model", "HAR", "--rep", 0, "--perms", 100, "--out", tmp / "oracle")
    # match_* used tie-broken ranks, which are machine dependent and superseded (outputs/RESULTS_MANIFEST.md, ORC2)
    unstable = ["match_real", "match_orc", "match_cont"]
    frames("ORC1 HAR replication 0 (without superseded match_*)",
           pd.read_csv(tmp / "oracle/har/rep_000.csv").drop(columns=unstable),
           pd.read_csv(ROOT / "outputs/oracle/har/rep_000.csv").drop(columns=unstable))
    # one simulation replication and one SPY origin
    from src.sim_regime import SimSpec, run_replication
    settings = json.loads((ROOT / "outputs/layer_b/har_v3/settings.json").read_text())
    stored = pd.read_csv(ROOT / "outputs/layer_b/har_v3/replications.csv")
    first = stored.iloc[0]
    new = pd.DataFrame(run_replication(SimSpec(gap=first.gap, episodes=int(first.episodes), forward=first.forward,
                                               context_blocks=settings["context_blocks"], model="HAR"), int(first.seed),
                                       settings["permutations"], settings["banzhaf_draws"]))
    frames("SIM har_v3 first replication", new.reset_index(drop=True), stored.iloc[: len(new)].reset_index(drop=True), 1e-8)
    from src.empirical import run_origin
    from src.forecasting import load_forecasting_data
    stored = pd.read_csv(ROOT / "outputs/layer_c/har/origin_metrics.csv", parse_dates=["origin_target_date"])
    date = stored.origin_target_date.iloc[0]
    rows, _ = run_origin(load_forecasting_data(), date, "HAR", permutations=100, banzhaf_draws=1000, n_subsets=100, seed=1000)
    new = pd.DataFrame(rows)
    old = stored[stored.origin_target_date == date].reset_index(drop=True)
    frames("SPY har first origin", new, old, 1e-8)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(RESULTS).to_csv(OUT / "reproduction.csv", index=False)
    shutil.rmtree(tmp)
    failed = [r for r in RESULTS if not r["passed"]]
    print(f"{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    if failed:
        print(pd.DataFrame(failed).to_string(index=False))


if __name__ == "__main__":
    main()
