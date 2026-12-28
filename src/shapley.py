"""Monte Carlo block Data Shapley for one next-day volatility forecast."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from src.attribution import historical_blocks
from src.conversion import log_smearing
from src.forecasting import MODELS, losses, prepare_supervised_forecasting_data
from src.models import HAR_RV_COLUMNS, fit_garch11, fit_har_rv, fit_xgboost


def _coalition_forecast(data, supervised, position, model, blocks, included, feature_columns, model_kwargs,
                        smear=False):
    """Forecast with fixed non-block data plus the selected historical blocks."""
    origin = position - 1
    target = data.iloc[position]
    actual = float(target["realized_variance"])
    start = perf_counter()
    if model == "GARCH":
        returns = data["daily_return"].iloc[:position].to_numpy()
        observed = np.isfinite(returns)
        for block, keep in zip(blocks.itertuples(), included):
            if not keep:
                observed[int(block.block_start_position):int(block.block_end_position) + 1] = False
        fit = fit_garch11(returns, observed)
        prediction = float(fit["next_day_variance"])
        training_rows = int(observed.sum())
    else:
        columns = HAR_RV_COLUMNS if feature_columns is None else list(feature_columns)
        training = supervised.loc[supervised["target_position"] <= origin]
        overlap = np.column_stack([
            (training["input_start_position"].to_numpy() <= int(block.block_end_position))
            & (training["target_position"].to_numpy() >= int(block.block_start_position))
            for block in blocks.itertuples()
        ])
        # A training example is available only if all historical blocks it
        # touches are present. Examples touching no attributed block stay fixed.
        keep = ~overlap.any(axis=1) | np.all(~overlap | np.asarray(included, dtype=bool), axis=1)
        training = training.loc[keep]
        prediction_features = data.iloc[[origin]][columns]
        training_rows = len(training)
        if model == "HAR":
            fit = fit_har_rv(training[HAR_RV_COLUMNS], training["next_day_log_realized_variance"], prediction_features)
            log_prediction = fit["next_day_log_realized_variance"]
            if smear:
                beta = fit["params"]
                fitted = beta["const"] + training[HAR_RV_COLUMNS].to_numpy(float) @ beta[HAR_RV_COLUMNS].to_numpy()
                log_prediction += log_smearing(training["next_day_log_realized_variance"], fitted)
            prediction = float(np.exp(log_prediction))
        elif model == "XGBoost":
            fit = fit_xgboost(training, columns, **model_kwargs)
            log_prediction = float(fit["model"].predict(prediction_features)[0])
            if smear:
                log_prediction += log_smearing(training["next_day_log_realized_variance"],
                                               fit["model"].predict(training[columns]))
            prediction = float(np.exp(log_prediction))
        else:
            raise ValueError(f"Unknown model: {model}")
    qlike, log_mse = losses(actual, prediction)
    return {"variance": prediction, "qlike": float(qlike), "log_variance_mse": float(log_mse),
            "utility": -float(qlike), "training_rows": training_rows,
            "fit_seconds": perf_counter() - start}


def block_data_shapley(data, target_date, models=MODELS, block_size=22,
                       context_size=252, permutations=100, seed=20261030, feature_columns=None,
                       progress=True, smear=False, **model_kwargs):
    """Estimate block Shapley values by sampled permutations.

    The game contains the existing full historical blocks as players. Data
    outside those blocks, including the recent forecast context, is fixed in
    every coalition. Coalition utility is negative realized QLIKE.
    """
    if permutations < 2:
        raise ValueError("At least two permutations are required for Monte Carlo uncertainty.")
    positions = np.flatnonzero(data["date"] == pd.Timestamp(target_date))
    if len(positions) != 1:
        raise ValueError(f"Target date {target_date} must occur exactly once in data.")
    position = int(positions[0])
    blocks = historical_blocks(data, position, block_size=block_size, context_size=context_size)
    if blocks.empty:
        raise ValueError("No complete historical blocks are available at this target date.")
    supervised = prepare_supervised_forecasting_data(data, feature_columns)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(blocks)) for _ in range(permutations)]
    value_rows, shapley_rows, diagnostics = [], [], []
    for model in models:
        cache = {}

        def evaluate(mask):
            if mask not in cache:
                included = np.fromiter(((mask >> j) & 1 for j in range(len(blocks))), dtype=bool, count=len(blocks))
                cache[mask] = _coalition_forecast(data, supervised, position, model, blocks,
                                                   included, feature_columns, model_kwargs, smear)
                value_rows.append({"model": model, "coalition_mask": str(mask), "included_blocks": int(mask.bit_count()),
                                   **cache[mask]})
            return cache[mask]["utility"]

        n_blocks = len(blocks)
        full_mask = (1 << n_blocks) - 1
        empty_value, full_value = evaluate(0), evaluate(full_mask)
        samples = np.zeros((permutations, n_blocks), dtype=float)
        for p, order in enumerate(orders):
            mask, previous = 0, empty_value
            for block_index in order:
                mask |= 1 << int(block_index)
                current = evaluate(mask)
                samples[p, block_index] = current - previous
                previous = current
            if progress and (p + 1) % 10 == 0:
                print(f"  {model}: {p + 1}/{permutations} orderings, {len(cache)} unique coalition fits", flush=True)
        means = samples.mean(axis=0)
        standard_errors = samples.std(axis=0, ddof=1) / np.sqrt(permutations)
        block_rows = blocks.copy()
        block_rows["model"] = model
        block_rows["shapley_qlike_improvement"] = means
        block_rows["monte_carlo_se"] = standard_errors
        block_rows["permutation_count"] = permutations
        block_rows["target_date"] = data.iloc[position]["date"]
        shapley_rows.extend(block_rows.to_dict("records"))
        first_half, second_half = samples[:permutations // 2].mean(axis=0), samples[permutations // 2:].mean(axis=0)
        abs_scale = np.abs(means).sum()
        diagnostics.append({
            "model": model, "target_date": data.iloc[position]["date"], "blocks": n_blocks,
            "permutations": permutations, "coalition_fits": len(cache),
            "empty_qlike": cache[0]["qlike"], "full_qlike": cache[full_mask]["qlike"],
            "total_qlike_improvement": full_value - empty_value,
            "sum_shapley": float(means.sum()),
            "efficiency_error": float(means.sum() - (full_value - empty_value)),
            "mean_block_mc_se": float(standard_errors.mean()),
            "max_block_mc_se": float(standard_errors.max()),
            "half_sample_max_abs_change_share": float(np.max(np.abs(first_half - second_half)) / abs_scale) if abs_scale else np.nan,
            "fit_seconds": float(sum(row["fit_seconds"] for row in cache.values())),
        })
    return pd.DataFrame(shapley_rows), pd.DataFrame(diagnostics), pd.DataFrame(value_rows)
