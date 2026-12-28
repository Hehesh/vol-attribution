"""Experiment 1: block attribution on daily session variance (hypotheses H1-H5 of docs/PREREG.md).

Question: do LOO, Data Shapley and Banzhaf values for 22-session blocks of history agree with what removing the
blocks does to the forecast, and do the values carry over to later windows?

Design (as registered): 22-session blocks, latest 252 sessions fixed, model fitted once per origin and frozen,
utility = minus mean QLIKE over the next 22 sessions, 4 consecutive windows per origin. HAR 200 permutations per
half; XGBoost 50, with the fit-noise arm and marginal-contribution curves at every second origin.
Forecasts are Duan-corrected (the amended primary conversion). Outputs: outputs/amend/exp, outputs/amend/exp_analysis
"""
from _runner import Pipeline

SMEAR = ["--smear"]
N_ORIGINS = 113                                   # daily origins from 2012-01-03, one per 22-session block
OUT, ANALYSIS = "outputs/amend/exp", "outputs/amend/exp_analysis"
MODELS = {  # tag: (model, extra run_exp arguments)
    "har": ("HAR", ["--perms", 200]),
    "xgb": ("XGBoost", ["--perms", 50, "--fit-noise", "--curve-every", 2]),
}

p = Pipeline("02_block_attribution_daily", __doc__)

# stage 1: collect raw coalition utilities, one task per (model, origin)
p.tasks("collect coalition utilities", [
    ("run_exp.py", ["--model", model, "--tag", tag, *extra, "--output-dir", OUT, "--origin-index", i, *SMEAR])
    for tag, (model, extra) in MODELS.items() for i in range(N_ORIGINS)])

# stage 2: per-model analysis: H1 (reliability), H2 (size-matched weighting), H3 (instability), fidelity tables
for tag, (model, _) in MODELS.items():
    p.step(f"H1-H3 and fidelity, {model}", "analyse_exp.py", "--tag", tag, "--model", model, "--dir", OUT, "--out", ANALYSIS)

# stage 3: H4 (regime-conditioned attribution: similarity of a block to the present state)
for tag, (model, _) in MODELS.items():
    p.step(f"H4, {model}", "analyse_h4.py", "--tag", tag, "--model", model, "--dir", OUT, "--out", ANALYSIS)

# stage 4: H5 (fragility: reliance on an episode and prospective transfer loss)
for tag, (model, _) in MODELS.items():
    p.step(f"H5, {model}", "analyse_h5.py", "--tag", tag, "--model", model, "--dir", OUT, "--out", ANALYSIS)

# stage 5: marginal-contribution curves (descriptive) and the Holm-adjusted family of ten tests
p.step("marginal-contribution curves", "analyse_curves.py", "--root", ANALYSIS)
p.step("Holm adjustment", "make_holm.py", "--root", ANALYSIS)
