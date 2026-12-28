from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .utils import (
    compute_checksum,
    ensure_pipeline_dirs,
    log_message,
    resolve_pipeline_paths,
    utc_timestamp,
    write_json_file,
)


def collect_data(
    config: dict[str, Any],
    project_root: str | Path,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    paths = resolve_pipeline_paths(config, project_root)
    ensure_pipeline_dirs(paths)

    log_path = Path(log_path) if log_path is not None else None
    raw_path = paths.files["intraday_raw"]

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Expected HF Data Library parquet at {raw_path}. Place the SPY clean 5-minute file there and rerun."
        )

    log_message(f"Reading intraday parquet from {raw_path}.", log_path)
    intraday = pd.read_parquet(raw_path)

    source_counts = {
        str(source): int(count)
        for source, count in intraday["source"].value_counts(dropna=False).sort_index().items()
    }

    source_metadata = {
        "collected_at": utc_timestamp(),
        "sample_window": {
            "start_date": config["sample"]["start_date"],
            "end_date": config["sample"]["end_date"],
        },
        "sources": {
            "spy_5min_intraday": {
                "source": "HF Data Library clean 5-minute intraday SPY parquet",
                "documentation_url": config["sources"]["documentation_url"],
                "data_dictionary_url": config["sources"]["data_dictionary_url"],
                "ticker": config["sources"]["ticker"],
                "allowed_source": config["sources"]["allowed_source"],
                "output_path": str(raw_path),
                "checksum_md5": compute_checksum(raw_path),
                "row_count": int(len(intraday)),
                "column_names": list(intraday.columns),
                "datetime_start": pd.to_datetime(intraday["datetime"]).min().strftime("%Y-%m-%d %H:%M:%S"),
                "datetime_end": pd.to_datetime(intraday["datetime"]).max().strftime("%Y-%m-%d %H:%M:%S"),
                "source_counts": source_counts,
            }
        },
    }

    write_json_file(source_metadata, paths.files["source_metadata"])
    log_message(f"Wrote source metadata to {paths.files['source_metadata']}.", log_path)

    return {
        "paths": paths,
        "intraday": intraday,
        "metadata": source_metadata,
    }
