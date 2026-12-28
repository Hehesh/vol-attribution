from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import build_features, collect_data, ensure_pipeline_dirs, read_pipeline_config, resolve_pipeline_paths, validate_data
from src.data.utils import log_message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SPY daily volatility dataset from 5-minute intraday bars.")
    parser.add_argument(
        "config",
        nargs="?",
        default=str(REPO_ROOT / "config" / "data.yaml"),
        help="Path to the pipeline configuration YAML file.",
    )
    parser.add_argument(
        "project_root",
        nargs="?",
        default=str(REPO_ROOT),
        help="Project root that contains the configured data/, outputs/, and config/ directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_pipeline_config(args.config)
    paths = resolve_pipeline_paths(config, args.project_root)
    ensure_pipeline_dirs(paths)

    if paths.files["log_file"].exists():
        paths.files["log_file"].unlink()

    log_message("Starting SPY data pipeline.", paths.files["log_file"])
    log_message(f"Using config: {Path(args.config).resolve()}", paths.files["log_file"])
    log_message(f"Using project root: {Path(args.project_root).resolve()}", paths.files["log_file"])

    try:
        collected_data = collect_data(config, args.project_root, paths.files["log_file"])
        validated_data = validate_data(collected_data, config, args.project_root, paths.files["log_file"])
        build_features(validated_data, config, args.project_root, paths.files["log_file"])
        log_message("SPY data pipeline completed successfully.", paths.files["log_file"])
    except Exception as error:
        log_message(f"SPY data pipeline failed: {error}", paths.files["log_file"])
        raise


if __name__ == "__main__":
    main()
