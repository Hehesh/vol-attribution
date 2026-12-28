from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

cache_root = Path(tempfile.gettempdir()) / "thesis-matplotlib-cache"
cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISPLAY_NAMES = {
    "realized_volatility": "SPY Realized Volatility",
    "log_realized_volatility": "log(SPY Realized Volatility)",
    "daily_return": "SPY Return",
    "absolute_daily_return": "|SPY Return|",
}

CORRELATION_DISPLAY_NAMES = {
    "daily_return": "SPY Return",
    "absolute_daily_return": "|SPY Return|",
    "realized_volatility": "SPY Realized Volatility",
}


def available_summary_columns(data: pd.DataFrame) -> list[str]:
    return ["realized_volatility", "log_realized_volatility", "daily_return"]


def available_correlation_columns(data: pd.DataFrame) -> list[str]:
    return ["daily_return", "absolute_daily_return", "realized_volatility"]


def build_summary_table(data: pd.DataFrame) -> pd.DataFrame:
    summary_columns = available_summary_columns(data)
    summary = pd.DataFrame(
        {
            "count": data[summary_columns].count(),
            "mean": data[summary_columns].mean(),
            "std. dev.": data[summary_columns].std(),
            "min": data[summary_columns].min(),
            "25th percentile": data[summary_columns].quantile(0.25),
            "median": data[summary_columns].median(),
            "75th percentile": data[summary_columns].quantile(0.75),
            "max": data[summary_columns].max(),
            "skewness": data[summary_columns].skew(),
            "kurtosis": data[summary_columns].kurt(),
        }
    )
    summary.index = [DISPLAY_NAMES[column] for column in summary.index]
    return summary


def style_summary_table(summary: pd.DataFrame) -> pd.io.formats.style.Styler:
    return (
        summary.style.format(
            {
                "count": "{:,.0f}",
                "mean": "{:.6f}",
                "std. dev.": "{:.6f}",
                "min": "{:.6f}",
                "25th percentile": "{:.6f}",
                "median": "{:.6f}",
                "75th percentile": "{:.6f}",
                "max": "{:.6f}",
                "skewness": "{:.4f}",
                "kurtosis": "{:.4f}",
            }
        )
        .set_caption("Summary Statistics for Daily Time Series")
        .set_table_styles(
            [
                {
                    "selector": "caption",
                    "props": [("font-size", "16px"), ("font-weight", "bold"), ("text-align", "left")],
                },
                {
                    "selector": "th",
                    "props": [("text-align", "center")],
                },
            ]
        )
    )


def plot_realized_volatility_timeseries(data: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        data["date"],
        data["realized_volatility"],
        color="#1f77b4",
        linewidth=1.0,
    )
    ax.set_title("SPY Realized Volatility Through Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("SPY Realized Volatility")
    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(data[x_column], data[y_column], s=8, alpha=0.35, color="#1f77b4", edgecolors="none")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    correlation_columns = available_correlation_columns(data)
    correlation_input = data.assign(absolute_daily_return=data["daily_return"].abs())[correlation_columns]
    correlation = correlation_input.corr()
    correlation.index = [CORRELATION_DISPLAY_NAMES[column] for column in correlation.index]
    correlation.columns = [CORRELATION_DISPLAY_NAMES[column] for column in correlation.columns]
    return correlation


def plot_correlation_matrix(correlation: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(np.arange(len(correlation.columns)))
    ax.set_yticks(np.arange(len(correlation.index)))
    ax.set_xticklabels(correlation.columns, rotation=30, ha="right")
    ax.set_yticklabels(correlation.index)
    ax.set_title("Correlation Matrix")

    for row in range(correlation.shape[0]):
        for column in range(correlation.shape[1]):
            value = correlation.iat[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_data(input_path: Path) -> pd.DataFrame:
    data = pd.read_csv(input_path, parse_dates=["date"])
    if "realized_volatility" not in data.columns:
        if "realized_variance" not in data.columns:
            raise ValueError("Input dataset must include realized_volatility or realized_variance.")
        data["realized_volatility"] = np.sqrt(data["realized_variance"])
    if (data["realized_volatility"] <= 0).any():
        raise ValueError("Input dataset contains nonpositive realized volatility values.")
    if "log_realized_volatility" not in data.columns:
        # The processed dataset now stores realized variance only; rebuild log volatility for reporting.
        data["log_realized_volatility"] = np.log(data["realized_volatility"])

    required_columns = {"date", "realized_volatility", "log_realized_volatility", "daily_return"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Input dataset is missing required columns: {missing}")
    return data.sort_values("date").reset_index(drop=True)


def run_report(input_path: Path, tables_dir: Path, figures_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(input_path)

    summary = build_summary_table(data)
    summary.to_csv(tables_dir / "summary_statistics.csv")
    style_summary_table(summary).to_html(tables_dir / "summary_statistics.html")

    plot_realized_volatility_timeseries(data, figures_dir / "realized_volatility_timeseries.png")
    plot_scatter(
        data,
        x_column="daily_return",
        y_column="realized_volatility",
        x_label="SPY Return",
        y_label="SPY Realized Volatility",
        title="SPY Return and SPY Realized Volatility Scatterplot",
        output_path=figures_dir / "daily_return_rv_scatter.png",
    )
    plot_scatter(
        data.assign(absolute_daily_return=data["daily_return"].abs()),
        x_column="absolute_daily_return",
        y_column="realized_volatility",
        x_label="|SPY Return|",
        y_label="SPY Realized Volatility",
        title="Absolute SPY Return and SPY Realized Volatility Scatterplot",
        output_path=figures_dir / "absolute_return_rv_scatter.png",
    )

    correlation = build_correlation_matrix(data)
    correlation.to_csv(tables_dir / "correlation_matrix.csv")
    plot_correlation_matrix(correlation, figures_dir / "correlation_matrix.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create summary tables and diagnostic plots for the thesis dataset.")
    parser.add_argument(
        "--input",
        default="data/processed/daily_volatility_dataset.csv",
        help="Path to the processed daily feature dataset.",
    )
    parser.add_argument(
        "--tables-dir",
        default="outputs/tables",
        help="Directory for summary tables.",
    )
    parser.add_argument(
        "--figures-dir",
        default="outputs/figures",
        help="Directory for figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_report(Path(args.input), Path(args.tables_dir), Path(args.figures_dir))


if __name__ == "__main__":
    main()
