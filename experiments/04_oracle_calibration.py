"""Experiment 3: oracle calibration, audit, window length and variance decomposition (ORC1-ORC4).

Question: how much of the instability of attribution values comes from scoring them on one realized evaluation
window, rather than from the expected value itself changing? A simulated process with a known structural break
gives an "oracle" value (mean utility over 300 fresh continuations) to compare single-window values against.

Design (docs/PREREG.md, "Oracle calibration" and "Audit and two final tests"): stationary HAR-type log-variance
process with a break of size `gap` in {0, 0.5, 1}; nine origins at 44-60 blocks; 100 replications for HAR and 40 for
XGBoost; length test over windows of 5-66 sessions (100 replications); variance decomposition with 10 grouped players
(60 histories). All forecasts Duan-corrected. Outputs: outputs/amend/{oracle,audit,section11}*
"""
from _runner import Pipeline

OUT = "outputs/amend"
ORACLE_REPS = {"HAR": (100, 100), "XGBoost": (40, 40)}      # model: (replications, permutations per half)
AUDIT_REPS, LENGTH_REPS, VARDECOMP_REPS = 100, 100, 60

p = Pipeline("04_oracle_calibration", __doc__)

# stage 1: oracle calibration, one simulated path per task (all gaps, all origins)
p.tasks("oracle calibration", [
    ("run_oracle.py", ["--model", m, "--perms", perms, "--rep", i, "--out", f"{OUT}/oracle", "--smear"])
    for m, (reps, perms) in ORACLE_REPS.items() for i in range(reps)])

# stage 2: audit of the break-detection statistic (HAR)
p.tasks("audit", [("run_audit.py", ["--rep", i, "--out", f"{OUT}/audit", "--smear"]) for i in range(AUDIT_REPS)])

# stage 3: window-length test and variance decomposition
p.tasks("window length", [("run_section11.py", ["--test", "lengths", "--rep", i, "--out", f"{OUT}/section11", "--smear"])
                          for i in range(LENGTH_REPS)])
p.tasks("variance decomposition", [("run_section11.py", ["--test", "vardecomp", "--rep", i, "--out", f"{OUT}/section11", "--smear"])
                                   for i in range(VARDECOMP_REPS)])

# stage 4: analysis (oracle_analysis/{har,xgboost}_comparisons.csv, section11_analysis/{audit_power,lengths,vardecomp}.csv)
for m in ORACLE_REPS:
    p.step(f"oracle comparisons, {m}", "analyse_oracle.py", "--model", m, "--dir", f"{OUT}/oracle", "--out", f"{OUT}/oracle_analysis")
for part in ("audit", "lengths", "vardecomp"):
    p.step(f"{part} analysis", "analyse_section11.py", part, "--root", OUT, "--out", f"{OUT}/section11_analysis")
