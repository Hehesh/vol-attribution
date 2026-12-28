"""Block leave-one-out: freeze current inputs, delete historical training blocks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting import MODELS, forecast_origin, prepare_supervised_forecasting_data


def historical_blocks(data, target_position, block_size=22, context_size=22):
    """Only full blocks from the original sample grid, outside current context."""
    stop = ((target_position - context_size) // block_size) * block_size
    rows = []
    for start in range(0, stop, block_size):
        end = start + block_size - 1
        rows.append({"block_id": start // block_size, "block_start_position": start,
                     "block_end_position": end, "block_start_date": data.iloc[start]["date"],
                     "block_end_date": data.iloc[end]["date"],
                     "age_trading_days": target_position - 1 - (start + end) / 2})
    return pd.DataFrame(rows)


def volatility_state(data):
    log_volatility = 0.5 * np.log(data["realized_variance"])
    return np.array([log_volatility.mean(), log_volatility.std(ddof=1), data["daily_return"].abs().mean()])


def block_states(data, blocks, target_position):
    """Fit distance scaling on eligible historical blocks at this origin only."""
    states = np.array([volatility_state(data.iloc[int(b.block_start_position):int(b.block_end_position) + 1])
                       for b in blocks.itertuples()])
    current = volatility_state(data.iloc[target_position - 22:target_position])
    scale = states.std(axis=0, ddof=1)
    # Constant state coordinates carry no distinguishing information.
    scale[scale == 0] = 1
    result = blocks.copy()
    result["state_distance"] = np.sqrt(np.sum(((states - current) / scale) ** 2, axis=1))
    for index, name in enumerate(("mean_log_volatility", "std_log_volatility", "mean_absolute_return")):
        result[name] = states[:, index]
        result[f"current_{name}"] = current[index]
        result[f"scale_{name}"] = scale[index]
    return result


def block_attribution(data, target_dates, models=MODELS, block_size=22, context_size=22, max_blocks=None, **model_kwargs):
    """Return deletion results and a long table of interpretable parameter changes.

    max_blocks is for a quick integration run; the default evaluates every
    eligible historical block. Scaling always uses the full eligible history.
    """
    supervised = prepare_supervised_forecasting_data(data)
    rows, changes = [], []
    for target_date in target_dates:
        position = int(np.flatnonzero(data["date"] == pd.Timestamp(target_date))[0])
        blocks = block_states(data, historical_blocks(data, position, block_size, context_size), position)
        if max_blocks is not None and len(blocks) > max_blocks:
            blocks = blocks.iloc[np.linspace(0, len(blocks) - 1, max_blocks, dtype=int)]
        for model in models:
            baseline = forecast_origin(data, supervised, position, model, **model_kwargs)
            print(f"  {model} attribution {target_date}: {len(blocks)} blocks", flush=True)
            for number, block in enumerate(blocks.to_dict("records")):
                deleted = forecast_origin(data, supervised, position, model,
                                          deleted_block=(block["block_start_position"], block["block_end_position"]),
                                          **model_kwargs)
                row = {
                    **block, "model": model, "origin_date": baseline["origin_date"], "target_date": baseline["target_date"],
                    "actual_variance": baseline["actual_variance"],
                    "baseline_variance": baseline["predicted_variance"], "deleted_variance": deleted["predicted_variance"],
                    "baseline_qlike": baseline["qlike"], "deleted_qlike": deleted["qlike"],
                    "attribution_qlike": deleted["qlike"] - baseline["qlike"],
                    "baseline_log_variance_squared_error": baseline["log_variance_squared_error"],
                    "deleted_log_variance_squared_error": deleted["log_variance_squared_error"],
                    "attribution_log_variance_mse": deleted["log_variance_squared_error"] - baseline["log_variance_squared_error"],
                    "baseline_training_rows": baseline["training_rows"], "retained_training_rows": deleted["training_rows"],
                    "deleted_training_rows": baseline["training_rows"] - deleted["training_rows"],
                    "baseline_fit_seconds": baseline["fit_seconds"], "refit_seconds": deleted["fit_seconds"],
                }
                rows.append(row)
                parameter_names = ("const", "beta_log_rv_1", "beta_log_rv_5", "beta_log_rv_22") if model == "HAR" else ("mu", "omega", "alpha", "beta") if model == "GARCH" else ()
                for parameter in parameter_names:
                    changes.append({"model": model, "target_date": baseline["target_date"],
                                    "block_id": block["block_id"], "parameter": parameter,
                                    "baseline": baseline[parameter], "deleted": deleted[parameter],
                                    "delta": deleted[parameter] - baseline[parameter]})
                if (number + 1) % 50 == 0:
                    print(f"    {number + 1}/{len(blocks)} refits", flush=True)
    results = pd.DataFrame(rows)
    absolute = results["attribution_qlike"].abs()
    totals = absolute.groupby([results["model"], results["target_date"]]).transform("sum")
    results["normalized_absolute_attribution"] = absolute / totals.replace(0, np.nan)
    return results, pd.DataFrame(changes)


def summarize_attribution(attribution):
    summaries, regressions = [], []
    for (model, date), group in attribution.groupby(["model", "target_date"], sort=False):
        weight = group["attribution_qlike"].abs().to_numpy()
        total = weight.sum()
        p = weight / total if total > 0 else np.full(len(weight), np.nan)
        summaries.append({"model": model, "target_date": date, "blocks": len(group),
                          "total_absolute_attribution": total,
                          "weighted_age_trading_days": float(np.sum(p * group["age_trading_days"].to_numpy())),
                          "concentration": float(np.sum(p ** 2)),
                          "positive_blocks": int((group["attribution_qlike"] > 0).sum()),
                          "negative_blocks": int((group["attribution_qlike"] < 0).sum()),
                          "refit_seconds": group["refit_seconds"].sum()})
        X = np.column_stack([np.ones(len(group)), group["state_distance"], group["age_trading_days"]])
        coefficients = np.linalg.lstsq(X, weight, rcond=None)[0]
        residuals = weight - X @ coefficients
        denominator = np.sum((weight - weight.mean()) ** 2)
        regressions.append({"model": model, "target_date": date, "intercept": coefficients[0],
                            "state_distance_coefficient": coefficients[1], "age_coefficient": coefficients[2],
                            "r_squared": 1 - np.sum(residuals ** 2) / denominator if denominator > 0 else np.nan})
    return pd.DataFrame(summaries), pd.DataFrame(regressions)


def compare_models(attribution):
    """Spearman correlation of absolute-attribution rankings on shared blocks."""
    rows = []
    for date, group in attribution.groupby("target_date", sort=False):
        values = group.pivot(index="block_id", columns="model", values="attribution_qlike").abs()
        correlation = values.corr(method="spearman")
        for i, model in enumerate(values.columns):
            for other in values.columns[i + 1:]:
                rows.append({"target_date": date, "model_a": model, "model_b": other,
                             "absolute_attribution_rank_correlation": correlation.loc[model, other]})
    return pd.DataFrame(rows)
