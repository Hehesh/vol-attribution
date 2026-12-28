"""Small static figures and a Markdown report."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"HAR": "#2166ac", "GARCH": "#b35806", "XGBoost": "#1b7837"}


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_forecasts(forecasts, figures):
    fig, ax = plt.subplots(figsize=(12, 4))
    actual = forecasts.drop_duplicates("target_date")
    ax.plot(actual["target_date"], actual["actual_log_variance"], color="black", alpha=0.5, label="Observed")
    for model, group in forecasts.groupby("model", sort=False):
        ax.plot(group["target_date"], group["predicted_log_variance"], label=model, color=COLORS[model], linewidth=1)
    ax.set(title="Provisional next-day log-variance forecasts", ylabel="Log variance", xlabel="Target date")
    ax.legend()
    save_figure(fig, figures / "forecast_comparison.png")


def plot_attribution(attribution, figures):
    dates = list(attribution["target_date"].unique())
    for x, y, name, ylabel in [
        ("age_trading_days", "attribution_qlike", "attribution_age", "Deleted QLIKE − baseline QLIKE"),
        ("state_distance", "absolute_attribution", "attribution_distance", "Absolute QLIKE attribution"),
    ]:
        fig, axes = plt.subplots(1, len(dates), figsize=(5 * len(dates), 4), squeeze=False)
        for ax, date in zip(axes[0], dates):
            subset = attribution.loc[attribution["target_date"] == date].copy()
            subset["absolute_attribution"] = subset["attribution_qlike"].abs()
            for model, group in subset.groupby("model", sort=False):
                ax.scatter(group[x], group[y], s=12, alpha=0.65, color=COLORS[model], label=model)
            ax.set(title=str(pd.Timestamp(date).date()), xlabel="Age (trading days)" if x.startswith("age") else "Standardized state distance", ylabel=ylabel)
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.legend()
        save_figure(fig, figures / f"{name}.png")
    fig, axes = plt.subplots(len(dates), 1, figsize=(12, 2.3 * len(dates)), squeeze=False)
    for ax, date in zip(axes[:, 0], dates):
        group = attribution.loc[attribution["target_date"] == date]
        values = group.pivot(index="model", columns="block_id", values="attribution_qlike").abs()
        totals = values.sum(axis=1).replace(0, np.nan)
        image = ax.imshow(values.div(totals, axis=0).to_numpy(), aspect="auto", cmap="magma")
        ax.set_yticks(range(len(values)), values.index)
        ax.set(title=f"Normalized absolute reliance: {pd.Timestamp(date).date()}", xlabel="Historical block (oldest to newest)")
        fig.colorbar(image, ax=ax, label="Share of absolute attribution")
    save_figure(fig, figures / "historical_reliance.png")


def plot_shapley_waterfalls(shapley, diagnostics, figures):
    """Chronological block contribution waterfalls, anchored at zero improvement."""
    figures.mkdir(parents=True, exist_ok=True)
    for model, group in shapley.groupby("model", sort=False):
        group = group.sort_values("block_id").reset_index(drop=True)
        values = group["shapley_qlike_improvement"].to_numpy()
        cumulative = np.r_[0.0, np.cumsum(values)]
        fig, ax = plt.subplots(figsize=(16, 6))
        colors = ["#1b7837" if value >= 0 else "#b2182b" for value in values]
        ax.bar(np.arange(len(values)), values, bottom=cumulative[:-1], color=colors, width=0.86)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.plot(np.arange(len(values) + 1) - 0.5, cumulative, color="#333333", linewidth=0.8, alpha=0.7)
        years = pd.to_datetime(group["block_start_date"]).dt.year
        tick_positions, tick_labels = [], []
        for index, year in enumerate(years):
            if index == 0 or year != years.iloc[index - 1]:
                tick_positions.append(index)
                tick_labels.append(str(year))
        ax.set_xticks(tick_positions, tick_labels)
        ax.set(xlabel="Historical 22-session blocks (year of block start)",
               ylabel="Cumulative QLIKE improvement over fixed-data baseline",
               title=f"{model}: block Data Shapley for {pd.Timestamp(group['target_date'].iloc[0]).date()}")
        total = float(values.sum())
        ax.text(0.99, 0.98, f"Total improvement: {total:.4g}", transform=ax.transAxes,
                ha="right", va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
        save_figure(fig, figures / f"shapley_waterfall_{model.lower()}.png")


def plot_shapley_loo_comparison(comparison, figures):
    fig, axes = plt.subplots(1, comparison["model"].nunique(), figsize=(5 * comparison["model"].nunique(), 4), squeeze=False)
    for ax, (model, group) in zip(axes[0], comparison.groupby("model", sort=False)):
        ax.scatter(group["attribution_qlike"], group["shapley_qlike_improvement"], s=16, alpha=0.65)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.axvline(0, color="gray", linewidth=0.7)
        ax.set(title=model, xlabel="Block LOO: loss increase after deletion", ylabel="Shapley: average QLIKE improvement")
    fig.suptitle("Full-sample deletion versus coalition-average contribution")
    save_figure(fig, figures / "shapley_loo_comparison.png")


def plot_parameter_changes(attribution, changes, figures, prefix=""):
    metadata = attribution[["model", "target_date", "block_id", "age_trading_days", "attribution_qlike"]]
    joined = changes.merge(metadata, on=["model", "target_date", "block_id"], validate="many_to_one")
    for model, group in joined.groupby("model", sort=False):
        parameters = list(group["parameter"].unique())
        fig, axes = plt.subplots(len(parameters), 2, figsize=(10, 2.7 * len(parameters)), squeeze=False)
        for (left, right), parameter in zip(axes, parameters):
            for date, subset in group.loc[group["parameter"] == parameter].groupby("target_date", sort=False):
                label = str(pd.Timestamp(date).date())
                left.scatter(subset["age_trading_days"], subset["delta"], s=10, alpha=0.6, label=label)
                right.scatter(subset["delta"], subset["attribution_qlike"], s=10, alpha=0.6)
            left.set(xlabel="Age (trading days)", ylabel=f"Delta {parameter}")
            right.set(xlabel=f"Delta {parameter}", ylabel="QLIKE attribution")
            left.axhline(0, color="gray", linewidth=0.5)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{prefix}{model} parameter learning", y=1.01)
        save_figure(fig, figures / f"{prefix}{model.lower()}_parameter_changes.png")


def plot_simulation(check, attribution, figures):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].semilogy(check["age_trading_days"], check["analytic_variance_change"], label="Analytic", linewidth=2)
    axes[0].scatter(check["age_trading_days"], check["measured_variance_change"], label="Measured", s=25)
    axes[0].set(title="Fixed-parameter state memory", xlabel="Shock age (trading days)", ylabel="Forecast variance change")
    axes[0].legend()
    axes[1].scatter(attribution["age_trading_days"], attribution["attribution_qlike"], s=15)
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].set(title="Retraining block attribution (oracle target)", xlabel="Block age (trading days)", ylabel="QLIKE attribution")
    save_figure(fig, figures / "simulation_checks.png")


def markdown_table(data):
    """Avoid a tabulate dependency for these small report tables."""
    columns = list(data.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for values in data.itertuples(index=False, name=None):
        cells = [f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v) for v in values]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_report(output, data, settings, losses, summaries, comparisons, attribution,
                 simulation_check, simulation_attribution, simulation_parameters, timings):
    leaders = attribution.loc[attribution.groupby(["model", "target_date"])["attribution_qlike"].apply(lambda s: s.abs().idxmax())]
    leaders = leaders[["model", "target_date", "block_start_date", "block_end_date", "attribution_qlike"]].copy()
    for column in ("target_date", "block_start_date", "block_end_date"):
        leaders[column] = pd.to_datetime(leaders[column]).dt.strftime("%Y-%m-%d")
    best = losses.loc[losses["qlike"].idxmin(), "model"]
    correlation_min = comparisons["absolute_attribution_rank_correlation"].min()
    correlation_max = comparisons["absolute_attribution_rank_correlation"].max()
    sim_positive = int((simulation_attribution["attribution_qlike"] > 0).sum())
    sim_negative = int((simulation_attribution["attribution_qlike"] < 0).sum())
    overview = summaries[["model", "target_date", "weighted_age_trading_days", "concentration"]].copy()
    overview["target_date"] = pd.to_datetime(overview["target_date"]).dt.strftime("%Y-%m-%d")
    peak = attribution.loc[attribution["attribution_qlike"].abs().idxmax()]
    case = attribution.loc[(attribution["target_date"] == peak.target_date) & (attribution["block_id"] == peak.block_id),
                           ["model", "baseline_qlike", "deleted_qlike", "attribution_qlike"]]
    parameters = pd.read_csv(output / "tables/parameter_changes.csv")
    case_parameters = parameters.loc[(parameters["target_date"] == str(pd.Timestamp(peak.target_date).date())) &
                                     (parameters["block_id"] == peak.block_id), ["model", "parameter", "baseline", "delta"]]
    regressions = pd.read_csv(output / "tables/state_distance_regressions.csv")
    runtime = pd.DataFrame([{"stage": k, "seconds": v} for k, v in timings.items()])
    report = f"""# Training-data attribution: proof-of-concept findings

Can training-data attribution supplement financial-model validation by exposing historical dependencies that deserve economic scrutiny? This experiment adds block deletion and retraining to conventional next-day volatility backtesting.

## Design and data

SPY data contain {int(data.realized_variance.notna().sum()):,} observed trading days from {data.date.min().date()} through {data.date.max().date()}, restricted to pitrading bars. The model timeline has {len(data):,} XNYS session slots. Empty sessions are preserved: crossing supervised examples are excluded and GARCH propagates missing states. Daily variance is the sum of squared intraday log returns; daily return is open-to-close. Calendar coverage, missingness, transformations and checksums are in the data metadata and `run_manifest.json`. No forward filling is performed.

The target is next-day **log realized variance**. HAR and XGBoost use log daily variance and log rolling mean variance over 5 and 22 days. GARCH uses open-to-close returns and produces conditional variance. QLIKE is measured on variance; MSE on log variance. HAR/XGBoost exponentiate their log predictions without a fitted bias correction.

Development ends in 2017; validation is {settings['validation']['start_date']}–{settings['validation']['end_date']}. Two XGBoost depths (2 and 4) are compared chronologically; selected depth is {settings['selected_xgboost_depth']}. The provisional evaluation is {settings['test']['start_date']}–{settings['test']['end_date']}. Previous notebooks explored 2020, so this is **not a locked test**. Smoke run: {settings.get('smoke', False)}.

## Conventional forecast validation

{markdown_table(losses[['model', 'forecast_days', 'qlike', 'log_variance_mse']])}

{best} has the lowest average QLIKE in this run. Loss differences are descriptive; no statistical superiority claim is made.

![Forecasts](figures/forecast_comparison.png)

## Historical training reliance

At each prespecified target date, all models share the original 22-day block grid. Only complete blocks preceding the latest 22-day context are eligible. HAR/XGBoost purge every training example whose input or target intersects a deleted block. GARCH omits deleted returns from mean estimation and the fitting loss, and propagates missing states using conditional expected shocks. Current inputs are preserved. Positive attribution means deletion worsens QLIKE.

The largest absolute loss changes arise from these blocks:

{markdown_table(leaders)}

{markdown_table(overview)}

Absolute-attribution rank correlations across model pairs range from {correlation_min:.3f} to {correlation_max:.3f}. These rankings and the influential-block table describe historical dependencies that the aggregate forecast-loss table cannot show. Attribution is conditional on this deletion design and is not a Shapley value or a causal verdict.

For example, on {pd.Timestamp(peak.target_date).date()}, deleting {pd.Timestamp(peak.block_start_date).date()}–{pd.Timestamp(peak.block_end_date).date()} produces these loss changes at the same forecast origin:

{markdown_table(case)}

The signs and magnitudes are specific to the fitted model and realized outcome. Similar annual forecast losses can coexist with different responses to the same historical deletion. For the interpretable benchmarks, that deletion also changes the learned coefficients:

{markdown_table(case_parameters)}

![Historical reliance](figures/historical_reliance.png)

![Attribution and age](figures/attribution_age.png)

![Attribution and state distance](figures/attribution_distance.png)

State distance uses mean log volatility, standard deviation of log volatility, and mean absolute return. Scaling is estimated from eligible historical blocks at each origin. Weighted age and concentration use absolute QLIKE attribution. Zero total attribution leaves these normalized diagnostics undefined. Descriptive regressions are in `tables/state_distance_regressions.csv`; their R-squared values range from {regressions.r_squared.min():.3f} to {regressions.r_squared.max():.3f}. They are not causal tests. Parameter-change figures and `tables/parameter_changes.csv` expose how HAR coefficients and GARCH dynamics change after deletion. Old influential observations need not indicate failure.

![HAR parameter changes](figures/har_parameter_changes.png)

![GARCH parameter changes](figures/garch_parameter_changes.png)

## Known-process simulation

The simulation uses {settings['simulation']['n']} retained observations after {settings['simulation']['burn_in']} burn-in observations, seed {settings['simulation']['seed']}, and a stationary Gaussian GARCH process:

{markdown_table(simulation_parameters)}

The fixed-parameter shock experiment matches the analytic response `alpha * beta**age * delta`; maximum absolute error is {simulation_check.absolute_error.max():.3g}. Later observed shocks are held fixed in this check. It validates state recursion, separately from parameter learning.

Retraining attribution has {sim_positive} positive and {sim_negative} negative blocks. It is scored against the **known latent conditional variance**, rather than the empirical intraday realized-variance measure. Monotonic age decay is not required. GARCH gap propagation uses an expected-state Gaussian quasi-likelihood, not exact integration over the missing-shock distribution. Estimated parameters need not equal their true values in one finite sample.

![Simulation](figures/simulation_checks.png)

## Computation and interpretation

{markdown_table(runtime)}

The empirical deletion runs contain {len(attribution):,} refits, averaging {attribution.refit_seconds.mean():.4f} seconds each. Per-refit timings are saved with attribution; `tables/runtime_by_model.csv` separates models. Results are deterministic given the recorded settings, software versions, and input checksum; timings vary by machine.

This proof of concept supplies a procedural sanity check and initial historical-reliance comparisons. {attribution.target_date.nunique()} origin(s), overlapping lag windows, loss-sensitive rankings, a single market, and one simulation seed limit the evidence. Excluding recent context means these attributions concern older training history. Different model deletion counts reflect their different input structures. The figures do not establish stability across nearby origins or universal economic plausibility.

## Next-stage proposal

Before adding model families, repeat block LOO at five neighboring trading-day origins around each selected date, preserving the same block grid and frozen specification. Compare rank stability and influential periods, then expand to a prespecified set of calm, transition, and crisis origins. Inspect the identified periods against volatility states and parameter shifts. If reliance patterns remain informative and runtime acceptable, assess approximate block Data Shapley for redundancy/interactions. Consider a transformer only after those checks; reassess the diagnostic if they fail.
"""
    (output / "poc_report.md").write_text(report)
