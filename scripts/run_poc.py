"""Run the complete experiment: python scripts/run_poc.py [--smoke]."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import platform
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.attribution import block_attribution, compare_models, summarize_attribution
from src.data import build_features, collect_data, read_pipeline_config, resolve_pipeline_paths, validate_data
from src.data.utils import compute_checksum, utc_timestamp, write_json_file
from src.diagnostics.data_summary import run_report as data_report
from src.diagnostics.poc_report import (plot_attribution, plot_forecasts, plot_parameter_changes,
                                        plot_simulation, write_report)
from src.forecasting import expanding_forecasts, load_forecasting_data, summarize_forecasts
from src.models import DEFAULT_XGBOOST_REGRESSOR_KWARGS
from src.simulation import TRUE_PARAMETERS, run_simulation


def run_experiment(data, settings, output, pipeline_seconds=0):
    """The experiment can also be called on an already built dataset."""
    settings = copy.deepcopy(settings)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    timings = {"data_pipeline_and_summary": pipeline_seconds}
    start = perf_counter()
    validation_rows, choices = [], []
    print("Selecting XGBoost depth on chronological validation", flush=True)
    for depth in settings["xgboost_depths"]:
        forecasts = expanding_forecasts(data, **settings["validation"], models=("XGBoost",), max_depth=depth)
        forecasts["max_depth"] = depth
        validation_rows.append(forecasts)
        summary = summarize_forecasts(forecasts).iloc[0].to_dict()
        choices.append({"max_depth": depth, **summary})
    candidates = pd.DataFrame(choices).sort_values(["qlike", "max_depth"])
    depth = int(candidates.iloc[0]["max_depth"])
    settings["selected_xgboost_depth"] = depth
    candidates.to_csv(tables / "validation_selection.csv", index=False)
    pd.concat(validation_rows, ignore_index=True).to_csv(tables / "validation_forecasts.csv", index=False)
    timings["xgboost_validation"] = perf_counter() - start
    print(f"Selected depth {depth}; running provisional test forecasts", flush=True)
    start = perf_counter()
    forecasts = expanding_forecasts(data, **settings["test"], max_depth=depth)
    summary = summarize_forecasts(forecasts)
    forecasts.to_csv(tables / "forecasts.csv", index=False)
    summary.to_csv(tables / "forecast_losses.csv", index=False)
    timings["test_forecasts"] = perf_counter() - start
    print("Running empirical block deletion", flush=True)
    start = perf_counter()
    attribution, changes = block_attribution(
        data, settings["attribution_dates"], block_size=settings["block_size"],
        max_blocks=settings.get("max_blocks"), max_depth=depth,
    )
    diagnostics, regressions = summarize_attribution(attribution)
    comparisons = compare_models(attribution)
    for name, frame in [("block_attribution", attribution), ("parameter_changes", changes),
                        ("attribution_summary", diagnostics), ("state_distance_regressions", regressions),
                        ("cross_model_comparison", comparisons)]:
        frame.to_csv(tables / f"{name}.csv", index=False)
    timings["empirical_attribution"] = perf_counter() - start
    print("Running known-process simulation", flush=True)
    start = perf_counter()
    simulated, check, sim_attribution, sim_changes, sim_parameters = run_simulation(
        **settings["simulation"], max_blocks=settings.get("max_blocks"))
    for name, frame in [("simulation_data", simulated), ("simulation_state_check", check),
                        ("simulation_attribution", sim_attribution), ("simulation_parameter_changes", sim_changes),
                        ("simulation_parameters", sim_parameters)]:
        frame.to_csv(tables / f"{name}.csv", index=False)
    timings["simulation"] = perf_counter() - start
    print("Writing figures and research report", flush=True)
    start = perf_counter()
    plot_forecasts(forecasts, figures)
    plot_attribution(attribution, figures)
    plot_parameter_changes(attribution, changes, figures)
    plot_simulation(check, sim_attribution, figures)
    plot_parameter_changes(sim_attribution, sim_changes, figures, prefix="simulation_")
    timings["figures"] = perf_counter() - start
    timings["total_measured"] = sum(timings.values())
    runtime = attribution.groupby("model", sort=False).agg(
        refits=("refit_seconds", "size"), total_refit_seconds=("refit_seconds", "sum"),
        mean_refit_seconds=("refit_seconds", "mean"), max_refit_seconds=("refit_seconds", "max"),
    ).reset_index()
    runtime.to_csv(tables / "runtime_by_model.csv", index=False)
    write_report(output, data, settings, summary, diagnostics, comparisons, attribution,
                 check, sim_attribution, sim_parameters, timings)
    return settings, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config/poc.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Five forecast days, three blocks, and a smaller simulation.")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    settings["smoke"] = args.smoke
    if args.smoke:
        settings.update(validation={"start_date": "2018-01-02", "end_date": "2018-01-08"},
                        test={"start_date": "2020-01-02", "end_date": "2020-01-08"},
                        attribution_dates=["2020-01-03"], max_blocks=3,
                        simulation={"n": 300, "burn_in": 500, "seed": 42})
    output = args.output_dir or REPO_ROOT / settings["output_dir"] / ("smoke" if args.smoke else "")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_config_path = (args.config.resolve().parent / settings["data_config"]).resolve()
    config = read_pipeline_config(data_config_path)
    paths = resolve_pipeline_paths(config, REPO_ROOT)
    pipeline_start = perf_counter()
    print("Rebuilding and auditing the SPY dataset", flush=True)
    collected = collect_data(config, REPO_ROOT, paths.files["log_file"])
    validated = validate_data(collected, config, REPO_ROOT, paths.files["log_file"])
    build_features(validated, config, REPO_ROOT, paths.files["log_file"])
    data_report(paths.files["processed_dataset"], output / "tables", output / "figures")
    pipeline_seconds = perf_counter() - pipeline_start
    data = load_forecasting_data(paths.files["processed_dataset"])
    settings, timings = run_experiment(data, settings, output, pipeline_seconds)
    packages = [line.split("==")[0] for line in (REPO_ROOT / "requirements.txt").read_text().splitlines() if line.strip()]
    manifest = {
        "generated_at": utc_timestamp(), "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name) for name in packages},
        "settings": settings, "data_config": config, "simulation_true_parameters": TRUE_PARAMETERS,
        "input_checksums_md5": {"raw": compute_checksum(paths.files["intraday_raw"]),
                                "processed": compute_checksum(paths.files["processed_dataset"]),
                                "poc_config": compute_checksum(args.config), "data_config": compute_checksum(data_config_path),
                                "requirements": compute_checksum(REPO_ROOT / "requirements.txt")},
        "timings_seconds": timings, "calendar": validated["report"]["calendar"],
        "source_files": {str(p.relative_to(REPO_ROOT)): compute_checksum(p)
                         for folder in ("src", "scripts") for p in sorted((REPO_ROOT / folder).rglob("*.py"))},
    }
    write_json_file(manifest, output / "run_manifest.json")
    (output / "logs").mkdir(exist_ok=True)
    write_json_file(timings, output / "logs/poc_timings.json")
    print(f"Finished. Report: {output / 'poc_report.md'}", flush=True)


if __name__ == "__main__":
    main()
