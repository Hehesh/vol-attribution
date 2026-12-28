"""Experiment 6: training-window choice (SEL1-SEL6, WKL1-WKL6, WKL11, P1-P3).

Question: does an expanding window beat the rolling windows practitioners use (last 250, 500, 1000 sessions, or
52, 104, 208 weeks), can the window be chosen adaptively, and does an options-based signal change the answer?

Design (docs/WEEKLY_PREREG.md section 4, docs/AMENDMENT_2026-11-29.md): rules are expanding, three rolling
lengths, adaptive (lowest trailing QLIKE over the last 52 matured origins), equal-weight combination and a
conservative selector. Daily: development period to 2016-12-31 tunes the selector, then the frozen specification
runs from 2017. Weekly: paired per-origin loss differences with stationary bootstrap, Holm within each family
(P1 substitution, P2 model advantage, P3 old crises), model confidence sets, switching, ex-2020.
Forecasts Duan-corrected; uncorrected results are reported beside them. Outputs: outputs/amend/hssr, outputs/amend/weekly/{windows,analysis}
"""
from _runner import Pipeline

OUT = "outputs/amend"
S = ["--smear"]

p = Pipeline("07_training_window_selection", __doc__)

# stage 1: daily rules: tune on the development period, then run the frozen specification (once) and its extension
p.step("daily development stage", "run_hssr_final.py", "dev", "--out", f"{OUT}/hssr", *S)
p.step("daily final stage", "run_hssr_final.py", "final", "--out", f"{OUT}/hssr", *S)
p.step("daily final stage, extended rules", "run_hssr_final.py", "final_ext", "--out", f"{OUT}/hssr", *S)

# stage 2: selection simulation: regret against an oracle after a known break
p.step("selection simulation", "run_hssr_sim.py", "--reps", 300, "--workers", 8, "--out", f"{OUT}/hssr", *S)

# stage 3: weekly (and daily replication) forecasts for every rule, then the corrected conversion and the policy summary
p.step("weekly forecasts", "run_weekly_windows.py", "forecast")
p.step("corrected conversion of the window forecasts", "make_corrected_windows.py")
p.step("window summary", "run_weekly_windows.py", "summarise", "--out", f"{OUT}/weekly/windows")

# stage 4: registered contrasts P1-P3 and the unregistered checks (labelled as such in the output)
p.step("registered contrasts", "analyse_weekly.py", "--base", f"{OUT}/weekly")
p.step("post-hoc checks", "run_weekly_posthoc.py", "--base", f"{OUT}/weekly")
