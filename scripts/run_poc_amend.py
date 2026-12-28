"""Corrected-conversion version of the proof-of-concept attributions (POC1, POC2, POC4), HAR and XGBoost.

Superseded early designs, rerun only so that every attribution result has a corrected counterpart
(docs/AMENDMENT_2026-11-29.md, section 3). Settings are those recorded in outputs/run_manifest.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.attribution import block_attribution, compare_models
from src.forecasting import expanding_forecasts, load_forecasting_data, summarize_forecasts
from src.shapley import block_data_shapley

MODELS = ("HAR", "XGBoost")


def main():
    settings = json.loads((ROOT / "outputs/run_manifest.json").read_text())["settings"]
    depth = settings.get("selected_xgboost_depth", 2)
    out = ROOT / "outputs/amend/poc"
    out.mkdir(parents=True, exist_ok=True)
    data = load_forecasting_data()
    forecasts = expanding_forecasts(data, **settings["test"], models=MODELS, max_depth=depth, smear=True)
    summarize_forecasts(forecasts).to_csv(out / "forecast_losses.csv", index=False)
    loo, _ = block_attribution(data, settings["attribution_dates"], models=MODELS, block_size=settings["block_size"],
                               max_depth=depth, smear=True)
    loo.to_csv(out / "block_attribution.csv", index=False)
    compare_models(loo).to_csv(out / "cross_model_comparison.csv", index=False)
    first = data.loc[data["date"].between(pd.Timestamp(settings["test"]["start_date"]),
                                          pd.Timestamp(settings["test"]["end_date"])), "date"].iloc[0]
    shapley, diagnostics, _ = block_data_shapley(data, first, models=MODELS, context_size=252, permutations=100,
                                                 seed=20261030, max_depth=depth, smear=True, progress=False)
    matched, _ = block_attribution(data, [first], models=MODELS, context_size=252, max_depth=depth, smear=True)
    comparison = shapley.merge(matched[["model", "block_id", "attribution_qlike"]], on=["model", "block_id"],
                               how="left", validate="one_to_one")
    comparison.to_csv(out / "shapley_loo_comparison.csv", index=False)
    diagnostics.to_csv(out / "shapley_diagnostics.csv", index=False)
    print(summarize_forecasts(forecasts).to_string(index=False))
    for model, group in comparison.groupby("model"):
        rho = group[["shapley_qlike_improvement", "attribution_qlike"]].corr(method="spearman").iloc[0, 1]
        print(f"{model}: Shapley-LOO rank correlation {rho:.2f}")


if __name__ == "__main__":
    main()
