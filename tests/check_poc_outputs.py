"""Verify saved experiment artifacts; optionally compare two smoke runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import exchange_calendars as xcals

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attribution import summarize_attribution
from src.data.utils import compute_checksum
from src.forecasting import MODELS, losses


def check_outputs(output):
    tables = output / "tables"
    manifest = json.loads((output / "run_manifest.json").read_text())
    settings = manifest["settings"]
    forecasts = pd.read_csv(tables / "forecasts.csv", parse_dates=["origin_date", "target_date"])
    calendar = xcals.get_calendar("XNYS", start=pd.Timestamp(settings["test"]["start_date"]) - pd.Timedelta(days=7),
                                  end=pd.Timestamp(settings["test"]["end_date"]) + pd.Timedelta(days=7))
    expected_dates = calendar.sessions_in_range(settings["test"]["start_date"], settings["test"]["end_date"])
    for model in MODELS:
        group = forecasts.loc[forecasts.model == model]
        np.testing.assert_array_equal(group.target_date.to_numpy(), expected_dates.to_numpy())
        assert (group.origin_date < group.target_date).all()
    assert not forecasts.duplicated(["model", "target_date"]).any()
    assert set(forecasts.model) == set(MODELS)
    qlike, mse = losses(forecasts.actual_variance, forecasts.predicted_variance)
    np.testing.assert_allclose(forecasts.qlike, qlike, atol=1e-12)
    np.testing.assert_allclose(forecasts.log_variance_squared_error, mse, atol=1e-12)
    summary = pd.read_csv(tables / "forecast_losses.csv").set_index("model")
    means = forecasts.groupby("model")[["qlike", "log_variance_squared_error"]].mean().reindex(summary.index)
    np.testing.assert_allclose(summary.qlike, means.qlike)
    np.testing.assert_allclose(summary.log_variance_mse, means.log_variance_squared_error)
    attribution = pd.read_csv(tables / "block_attribution.csv")
    assert (attribution.groupby(["target_date", "block_id"]).model.nunique() == 3).all()
    assert (attribution.block_end_position - attribution.block_start_position == 21).all()
    assert (attribution.deleted_training_rows > 0).all()
    np.testing.assert_array_equal(attribution.deleted_training_rows,
                                  attribution.baseline_training_rows - attribution.retained_training_rows)
    baseline_q, baseline_mse = losses(attribution.actual_variance, attribution.baseline_variance)
    deleted_q, deleted_mse = losses(attribution.actual_variance, attribution.deleted_variance)
    np.testing.assert_allclose(attribution.attribution_qlike, deleted_q - baseline_q, atol=1e-12)
    np.testing.assert_allclose(attribution.attribution_log_variance_mse, deleted_mse - baseline_mse, atol=1e-12)
    totals = attribution.groupby(["model", "target_date"]).normalized_absolute_attribution.sum()
    np.testing.assert_allclose(totals, 1)
    summaries, _ = summarize_attribution(attribution)
    saved = pd.read_csv(tables / "attribution_summary.csv")
    for column in ("weighted_age_trading_days", "concentration", "total_absolute_attribution"):
        np.testing.assert_allclose(summaries[column], saved[column])
    changes = pd.read_csv(tables / "parameter_changes.csv")
    np.testing.assert_allclose(changes.delta, changes.deleted - changes.baseline, atol=1e-12)
    state_check = pd.read_csv(tables / "simulation_state_check.csv")
    np.testing.assert_allclose(state_check.measured_variance_change, state_check.analytic_variance_change, rtol=1e-6, atol=1e-16)
    simulated = pd.read_csv(tables / "simulation_data.csv")
    sim_attribution = pd.read_csv(tables / "simulation_attribution.csv")
    np.testing.assert_allclose(sim_attribution.actual_variance, simulated.realized_variance.iloc[-1])
    assert len(list((output / "figures").glob("*.png"))) >= 11
    assert (output / "poc_report.md").stat().st_size > 1000
    for relative, checksum in manifest["source_files"].items():
        assert compute_checksum(ROOT / relative) == checksum, f"Source changed after run: {relative}"
    print(f"Verified {len(forecasts)} forecasts and {len(attribution)} empirical refits in {output}.")


def compare_outputs(first, second):
    for path in sorted((first / "tables").glob("*.csv")):
        if path.name == "runtime_by_model.csv":
            continue
        left, right = pd.read_csv(path), pd.read_csv(second / "tables" / path.name)
        columns = [c for c in left.columns if "seconds" not in c]
        pd.testing.assert_frame_equal(left[columns], right[columns], check_exact=True)
    print("Repeated small runs have identical saved results, excluding timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    check_outputs(args.output_dir)
    if args.compare:
        compare_outputs(args.output_dir, args.compare)
