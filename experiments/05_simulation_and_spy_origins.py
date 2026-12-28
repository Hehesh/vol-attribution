"""Experiment 4: attribution on simulated regime-switching data and on many forecast origins of the real series
(the earlier "layers" B and C, and the proof of concept; SIM1-SIM5, SPY1-SPY7, POC1-POC4).

Question: in simulation, where the importance of historical regimes is known, do Shapley and Banzhaf recover
repeated stress episodes that LOO under-credits? On the real series, do the methods agree with one another, and
how stable are their values across adjacent origins?

Run settings (replications, permutations, origin spacing, block size, ...) are read from the settings.json stored with
the original runs in outputs/layer_b/<tag>/ and outputs/layer_c/<tag>/, via scripts/make_amend_manifest.pool_tasks.
All forecasts Duan-corrected. Outputs: outputs/amend/{layer_b,layer_c,poc}
"""
from _runner import Pipeline

import sys
from _runner import Pipeline, ROOT

sys.path.insert(0, str(ROOT))
from scripts.make_amend_manifest import LAYER_B, LAYER_C, pool_tasks

OUT = "outputs/amend"
WORKERS = 8                                             # worker processes per task


def command(line):
    """'scripts/run_x.py --a 1 ...' -> ('run_x.py', ['--a', '1', ...])"""
    script, *argv = line.split()
    return script.removeprefix("scripts/"), argv


LINES = [command(l) for l in pool_tasks(WORKERS)]
by_tag = {argv[argv.index("--tag") + 1]: (s, argv) for s, argv in LINES if "--tag" in argv}

p = Pipeline("05_simulation_and_spy_origins", __doc__)

# stage 1: simulation grid (gap, number of stress episodes, forward regime): HAR, XGBoost, two context lengths
for tag in LAYER_B:
    p.step(f"simulation {tag}", *by_tag[tag][:1], *by_tag[tag][1])

# stage 2: real-series origins: main runs and robustness (block size, horizon, grouping rule, richer inputs)
for tag in LAYER_C:
    p.step(f"SPY origins {tag}", *by_tag[tag][:1], *by_tag[tag][1])

# stage 3: summaries of the SPY origin runs
p.step("summarise SPY origins", "summarise_layer_c.py", *LAYER_C, "--root", f"{OUT}/layer_c")

# stage 4: the original proof-of-concept attributions with corrected forecasts (HAR and XGBoost)
p.step("proof of concept", "run_poc_amend.py")
