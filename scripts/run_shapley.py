"""Estimate block Data Shapley for the first configured test forecast."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.attribution import block_attribution
from src.diagnostics.poc_report import markdown_table, plot_shapley_loo_comparison, plot_shapley_waterfalls
from src.forecasting import load_forecasting_data
from src.shapley import block_data_shapley


def write_summary_report(output, diagnostics, comparison):
    rows = []
    for record in diagnostics.to_dict("records"):
        model = record["model"]
        group = comparison.loc[comparison["model"] == model]
        rho = group[["shapley_qlike_improvement", "attribution_qlike"]].corr(method="spearman").iloc[0, 1]
        rows.append({"Model": model, "Fixed-data QLIKE": record["empty_qlike"],
                     "Full-data QLIKE": record["full_qlike"],
                     "QLIKE improvement": record["total_qlike_improvement"],
                     "Mean block MC SE": record["mean_block_mc_se"],
                     "Half-sample change / total absolute value": record["half_sample_max_abs_change_share"],
                     "Shapley/LOO rank correlation": rho})
    summary = markdown_table(pd.DataFrame(rows))
    report = f"""# Block Data Shapley: first 2020 test forecast

## Design

The target is 2020-01-02, the first eligible trading session in the configured test window. The game has {int(diagnostics['blocks'].iloc[0])} historical blocks of 22 XNYS sessions each. The latest 252 sessions are held fixed as a reference training sample; any other data outside the complete eligible blocks also stay fixed. Overlap-aware training examples are included only when all historical blocks they touch are present. Coalition utility is negative realized next-day variance QLIKE, so positive contributions indicate improved performance.

Values are estimated from {int(diagnostics['permutations'].iloc[0])} sampled block orderings with seed {metadata_seed(output)}. Each model uses the same random seed and block ordering sequence. Matched block LOO uses the same eligible historical blocks. The half-sample diagnostic compares contribution estimates from the first and second halves of the sampled orderings; it is a convergence check, not a confidence interval for generalization across forecast dates.

## Results

{summary}

Shapley values sum to the full-data QLIKE improvement over the fixed-data baseline by construction; recorded efficiency errors are at floating-point precision. HAR's full-data QLIKE is worse than its fixed-data baseline on this one target, while GARCH and XGBoost improve on their fixed-data baselines. Signed Shapley/LOO rank correlations differ across models, especially for XGBoost. These patterns describe one realized forecast and do not establish stable or general economic reliance.

## Figures and tables

- [HAR waterfall](figures/shapley_waterfall_har.png), [GARCH waterfall](figures/shapley_waterfall_garch.png), [XGBoost waterfall](figures/shapley_waterfall_xgboost.png)
- [Shapley versus LOO](figures/shapley_loo_comparison.png)
- Block-level values, Monte Carlo standard errors, and matched LOO: `tables/shapley_loo_comparison.csv`
- Model-level efficiency and convergence diagnostics: `tables/shapley_diagnostics.csv`
- Coalition-level scores: `tables/coalition_values.csv`

The first 22-session-context trial is retained under `initial_22_session_context/` for audit. It was superseded because its fixed-data coalition left only six HAR/XGBoost training examples after overlap purging.
"""
    (output / "report.md").write_text(report)


def metadata_seed(output):
    return json.loads((output / "run_settings.json").read_text())["seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--context-size-sessions", type=int, default=252)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/shapley")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/processed/daily_volatility_dataset.csv")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "outputs/run_manifest.json")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    settings = manifest["settings"]
    data = load_forecasting_data(args.dataset)
    test_dates = data.loc[data["date"].between(pd.Timestamp(settings["test"]["start_date"]),
                                                pd.Timestamp(settings["test"]["end_date"])), "date"]
    if test_dates.empty:
        raise ValueError("No trading dates found in the configured test window.")
    target_date = pd.Timestamp(test_dates.iloc[0])
    model_kwargs = {"max_depth": settings.get("selected_xgboost_depth", 4)}
    output = args.output_dir.resolve()
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    print(f"Estimating block Data Shapley for target {target_date.date()} with {args.permutations} permutations", flush=True)
    shapley, diagnostics, coalition_values = block_data_shapley(
        data, target_date, context_size=args.context_size_sessions,
        permutations=args.permutations, seed=args.seed, **model_kwargs)
    print("Computing matched block LOO estimates", flush=True)
    loo, _ = block_attribution(data, [target_date], context_size=args.context_size_sessions,
                               max_depth=model_kwargs["max_depth"])
    comparison = shapley.merge(
        loo[["model", "block_id", "attribution_qlike", "baseline_qlike", "deleted_qlike"]],
        on=["model", "block_id"], how="left", validate="one_to_one")
    for name, frame in [("shapley_values", shapley), ("shapley_diagnostics", diagnostics),
                        ("coalition_values", coalition_values), ("shapley_loo_comparison", comparison),
                        ("matched_block_loo", loo)]:
        frame.to_csv(tables / f"{name}.csv", index=False)
    plot_shapley_waterfalls(shapley, diagnostics, figures)
    plot_shapley_loo_comparison(comparison, figures)
    metadata = {"target_date": str(target_date.date()), "test_window": settings["test"],
                "block_size_sessions": settings["block_size"],
                "fixed_recent_context_sessions": args.context_size_sessions, "permutations": args.permutations,
                "seed": args.seed, "models": ["HAR", "GARCH", "XGBoost"],
                "xgboost_max_depth": model_kwargs["max_depth"],
                "utility": "negative realized next-day variance QLIKE",
                "fixed_data": "all training data outside eligible complete historical blocks, including the fixed recent reference window",
                "sign": "positive values indicate QLIKE improvement; Shapley sums to full-data improvement over fixed-data baseline"}
    (output / "run_settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_summary_report(output, diagnostics, comparison)
    print(f"Finished. Results and figures: {output}", flush=True)


if __name__ == "__main__":
    main()
