"""Experiment 2: block attribution at the weekly horizon, with overnight variance and implied volatility
(docs/WEEKLY_PREREG.md, section 6; P4b and P4c).

Question: the daily block experiment, repeated for weekly forecasts and for models that also see an options-based
signal (VIX9D or SPY at-the-money implied volatility). Does the signal change which blocks matter?

Arms are (variance, sample, information set). Blocks are 4 calendar weeks, the latest 52 weeks are always kept,
the value window is the next 4 weekly forecasts. Primary: total variance on sample S7. Sensitivities: sample S14,
sample L (history from 2003), 13-week windows, and the daily total-variance design.
Outputs: outputs/amend/weekly/blocks (raw, large, not in version control), outputs/amend/weekly/blocks_analysis
"""
import subprocess
import sys

from _runner import Pipeline, ROOT

BLOCKS = "outputs/amend/weekly/blocks"
BASE = "outputs/amend/weekly"
BUDGET = {"HAR": ["--perms", 200, "--curve-every", 1],
          "XGBoost": ["--perms", 50, "--curve-every", 2, "--fit-noise"]}
VARIANCES = ("total", "session")
PRIMARY = [(v, s, i) for v in VARIANCES for s, i in (("S7", "rv"), ("S7", "vix9d"), ("S7", "iv7"), ("L", "rv"))]
SECONDARY = [("total", "S14", i) for i in ("rv", "vix9d", "iv7", "iv14")]


def arm_args(variance, sample, info, window=None):
    a = ["--horizon", "weekly", "--variance", variance, "--sample", sample, "--info", info]
    return a + (["--window-len", window] if window else [])


ARMS = [arm_args(*a) for a in PRIMARY + SECONDARY]
ARMS += [arm_args(*a, window=13) for a in PRIMARY if a[0] == "total"]     # 13-week windows, total variance
ARMS += [["--horizon", "daily", "--variance", "total"]]                  # daily total variance, from 2012

# stage 1: one collection task per (arm, model, origin); the number of origins comes from `run_exp.py --list`
def n_origins(model, arm):
    out = subprocess.run([sys.executable, "scripts/run_exp.py", "--model", model, *map(str, arm), "--list"],
                         cwd=ROOT, check=True, capture_output=True, text=True)
    return int(out.stdout.split()[-1])


p = Pipeline("03_block_attribution_weekly", __doc__)
p.tasks("collect coalition utilities", lambda: [
    ("run_exp.py", ["--model", model, *arm, *budget, "--origin-index", i, "--output-dir", BLOCKS, "--smear"])
    for arm in ARMS for model, budget in BUDGET.items() for i in range(n_origins(model, arm))])

# stage 2: summarise every arm: H1-H5, transfer, criteria (writes blocks_analysis/all_h5.csv, all_criteria.csv, ...)
p.step("analyse block experiments", "analyse_weekly_blocks.py", "--base", BASE)

# stage 3: registered contrasts across arms, including P4b (credit to high-volatility blocks) and P4c (agreement)
p.step("registered contrasts", "analyse_weekly.py", "--base", BASE)
