"""Experiment 5: regime-trimming game (RGM1-RGM4, WKL7, WKL8; P4a).

Question: if the training rows from one volatility regime (a band of VIX levels) are removed, how much worse does
the forecast get on test days in that regime, and is that more than a regime-invariant model would lose anyway?

Design (docs/DES_RESULTS.md, docs/WEEKLY_PREREG.md section 5): VIX bands from the 10/50/90 percentiles of the
training period (target dates to 2016-12-31), test from 2017-01-01. The effect of removing each band is compared
with a Monte Carlo null (1,000 replications) built from a regime-invariant mean function; power is checked with
shifts in the top band. Variants: in-range scoring, excluding 2020, cutpoints 5/50/95, 33/67 and 10/30/70/90.
Arms: daily and weekly forecasts, session and total variance, samples S7, S14 and L, information sets rv, vix9d, iv7
(iv14 on S14), HAR and XGBoost. Forecasts Duan-corrected.
Outputs: outputs/amend/des (daily), outputs/amend/weekly/regimes (weekly)
"""
import sys

from _runner import Pipeline, ROOT

sys.path.insert(0, str(ROOT))
from scripts.make_amend_manifest import regime_tasks

MANIFEST = "scripts/slurm/amend_regimes.txt"


def calibrations():
    """One null calibration per (arm, model, variant), exactly as in the amended run list."""
    out = []
    for line in regime_tasks():
        script, *argv = line.split()
        if script.endswith("run_null_calibration.py"):
            out.append((script.removeprefix("scripts/"), argv))
    return out


p = Pipeline("06_regime_game", __doc__)

# stage 1: write the task lists the later steps read (regimes, blocks, other, pool)
p.step("write task manifests", "make_amend_manifest.py")

# stage 2: null calibrations (thresholds and power), one task per (arm, model, variant)
p.tasks("null calibrations", calibrations)

# stage 3: the game itself for every calibrated arm: effects, attribution (LOO, Shapley, Banzhaf), controls, summary table
p.step("regime game and summary", "run_weekly_regimes.py", "--manifest", MANIFEST,
       "--summary", "outputs/amend/weekly/regimes/summary.csv")
