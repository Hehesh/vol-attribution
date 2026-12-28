from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_RUNNER = REPO_ROOT / "scripts" / "run_data_pipeline.py"
RUNNER = REPO_ROOT / "scripts" / "run_data_summary.py"
CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
RAW_PARQUET = REPO_ROOT / "data" / "raw" / "SPY_clean_5min.parquet"


def main() -> None:
    with TemporaryDirectory(prefix="thesis-data-summary-") as temp_dir:
        temp_path = Path(temp_dir)
        (temp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
        (temp_path / "config").mkdir(parents=True, exist_ok=True)

        shutil.copy2(RAW_PARQUET, temp_path / "data" / "raw" / RAW_PARQUET.name)
        shutil.copy2(CONFIG_PATH, temp_path / "config" / CONFIG_PATH.name)

        pipeline_result = subprocess.run(
            [
                sys.executable,
                str(PIPELINE_RUNNER),
                str(temp_path / "config" / "data.yaml"),
                str(temp_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if pipeline_result.returncode != 0:
            raise RuntimeError(pipeline_result.stderr or pipeline_result.stdout)

        tables_dir = temp_path / "tables"
        figures_dir = temp_path / "figures"
        input_dataset = temp_path / "data" / "processed" / "daily_volatility_dataset.csv"

        result = subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--input",
                str(input_dataset),
                "--tables-dir",
                str(tables_dir),
                "--figures-dir",
                str(figures_dir),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)

        expected_files = [
            tables_dir / "summary_statistics.csv",
            tables_dir / "summary_statistics.html",
            tables_dir / "correlation_matrix.csv",
            figures_dir / "realized_volatility_timeseries.png",
            figures_dir / "daily_return_rv_scatter.png",
            figures_dir / "absolute_return_rv_scatter.png",
            figures_dir / "correlation_matrix.png",
        ]

        for expected_file in expected_files:
            if not expected_file.exists():
                raise FileNotFoundError(f"Missing expected output: {expected_file}")

        summary_csv = (tables_dir / "summary_statistics.csv").read_text()
        if "SPY Realized Volatility" not in summary_csv or "SPY Return" not in summary_csv:
            raise AssertionError("Summary statistics table is missing expected row labels.")

        correlation_csv = (tables_dir / "correlation_matrix.csv").read_text()
        if "|SPY Return|" not in correlation_csv:
            raise AssertionError("Correlation matrix is missing the absolute return series.")

    print("Data summary smoke test passed.")


if __name__ == "__main__":
    main()
