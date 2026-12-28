"""Experiment 7: placebo predictors, and the side-by-side summary of every corrected result (P4a-P4c gates).

Question: would an extra predictor that carries no information about the coming week beyond past volatility
produce the same change as the options signal? A placebo is built per signal by regressing log implied variance on
the HAR inputs and replacing it with the fitted values plus residuals resampled with a stationary bootstrap
(docs/AMENDMENT_2026-11-29.md, section 4).

Regime placebo (P4a): 200 draws per signal, weekly S7, both variance definitions, HAR and XGBoost.
Block placebo (P4b, P4c): HAR only, 20 draws per signal, one task per origin, value-window Shapley (200 permutations
per half) and LOO. The final step applies the decision rules of section 5 and writes the gate and claim tables.
Outputs: outputs/amend/weekly/placebo, outputs/amend/summary
"""
import sys

from _runner import Pipeline, ROOT

sys.path.insert(0, str(ROOT))
from scripts.make_amend_manifest import other_tasks

p = Pipeline("08_placebo_and_summary", __doc__)

# stage 1: regime-game placebo, one task per (variance, model)
p.tasks("regime placebo", [("run_placebo_regime.py", ["--variance", v, "--model", m, "--draws", 200])
                           for v in ("total", "session") for m in ("HAR", "XGBoost")])

# stage 2: block-game placebo, one task per (variance, origin)
def block_placebo():
    out = []
    for line in other_tasks():
        script, *argv = line.split()
        if script.endswith("run_placebo_blocks.py"):
            out.append((script.removeprefix("scripts/"), argv))
    return out

p.tasks("block placebo", block_placebo)

# stage 3: gates and side-by-side tables: corrected against uncorrected results, claim status per decision rule
p.step("summary tables", "analyse_amendment.py")
