"""HSSR Phase 2 baseline on the DEVELOPMENT period only (target dates before 2017-01-01).

The final test period is locked; this script has no option to include it.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np, pandas as pd
from src.forecasting import load_forecasting_data
from src.sample_rules import FINAL_TEST_START, RULES, add_policies, rule_forecasts, sign_agreement, switching_rate
from src.stats import block_bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--validation", type=int, default=250)
ap.add_argument("--out", default="outputs/hssr")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
fc = add_policies(rule_forecasts(load_forecasting_data(), end_date=FINAL_TEST_START - pd.Timedelta(days=1)), validation=args.validation)
fc.to_csv(out / f"dev_forecasts_v{args.validation}.csv", index=False)
print(f"origins {fc.origin_date.min().date()} to {fc.origin_date.max().date()}: {len(fc)}; adaptive available from {fc.dropna(subset=['adaptive']).origin_date.min().date()}")

policies = [*RULES, "adaptive", "combination"]
sel = fc.dropna(subset=["adaptive"])            # common sample: origins where the adaptive selector exists
rows = [{"policy": p, "origins": len(sel), "mean_qlike": sel[f"loss_{p}"].mean()} for p in policies]
tab = pd.DataFrame(rows)
print("\nMean QLIKE (common sample)\n", tab.round(4).to_string(index=False))

pairs = []
for a, b in [("adaptive", "expanding"), ("adaptive", "roll500"), ("adaptive", "combination"), ("roll250", "roll1000"),
             ("roll500", "expanding"), ("combination", "expanding"), ("combination", "roll500")]:
    d = (sel[f"loss_{b}"] - sel[f"loss_{a}"]).to_numpy()            # positive favors a
    m, lo, hi = block_bootstrap_ci(d, draws=2000, seed=0)
    pairs.append({"a_better_than_b": f"{a} vs {b}", "mean_diff": m, "ci_lo": lo, "ci_hi": hi})
pairs = pd.DataFrame(pairs)
print("\nPaired QLIKE differences (positive favors first), stationary-bootstrap 95% CI\n", pairs.round(4).to_string(index=False))

print(f"\nSwitching rate of the adaptive selector: {switching_rate(fc['selected']):.3f}")
print("Selected-rule shares:", fc["selected"].value_counts(normalize=True).round(3).to_dict())

rel = []
for a, b in [("roll250", "roll1000"), ("roll500", "expanding"), ("roll250", "expanding")]:
    diff = (fc[f"loss_{b}"] - fc[f"loss_{a}"]).to_numpy()
    for stride, label in [(args.validation + args.validation, "non-overlapping"), (22, "stride 22 (overlapping, descriptive)")]:
        r = sign_agreement(diff, args.validation, args.validation, stride)
        rel.append({"pair": f"{a} vs {b}", "blocks": label, **r})
rel = pd.DataFrame(rel)
print("\nSign agreement of trailing-validation advantage with next-block advantage\n", rel.round(3).to_string(index=False))
tab.to_csv(out / "dev_policy_losses.csv", index=False); pairs.to_csv(out / "dev_pairwise.csv", index=False); rel.to_csv(out / "dev_reliability.csv", index=False)
