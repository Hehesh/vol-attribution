from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REQUIRED_CONFIG_SECTIONS = {"sample", "sources", "paths", "files"}


@dataclass(frozen=True)
class PipelinePaths:
    dirs: dict[str, Path]
    files: dict[str, Path]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_message(message: str, log_path: Path | None = None) -> None:
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    line = f"[{timestamp}] {message}"
    print(line)
    if log_path is not None:
        ensure_dir(log_path.parent)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")


def read_pipeline_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError("Config file must deserialize to a mapping.")

    missing = REQUIRED_CONFIG_SECTIONS.difference(config)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Config file is missing required sections: {missing_text}")

    return config


def resolve_pipeline_paths(config: dict[str, Any], project_root: str | Path) -> PipelinePaths:
    root = Path(project_root).resolve()
    raw_dir = root / config["paths"]["raw_dir"]
    interim_dir = root / config["paths"]["interim_dir"]
    processed_dir = root / config["paths"]["processed_dir"]
    metadata_dir = root / config["paths"]["metadata_dir"]
    logs_dir = root / config["paths"]["logs_dir"]

    return PipelinePaths(
        dirs={
            "raw": raw_dir,
            "interim": interim_dir,
            "processed": processed_dir,
            "metadata": metadata_dir,
            "logs": logs_dir,
        },
        files={
            "intraday_raw": raw_dir / config["files"]["intraday_parquet"],
            "interim_dataset": interim_dir / config["files"]["interim_dataset"],
            "processed_dataset": processed_dir / config["files"]["processed_dataset"],
            "source_metadata": metadata_dir / config["files"]["source_metadata"],
            "validation_report": metadata_dir / config["files"]["validation_report"],
            "exclusions_transformations": metadata_dir / config["files"]["exclusions_transformations"],
            "log_file": logs_dir / config["files"]["collection_log"],
        },
    )


def ensure_pipeline_dirs(paths: PipelinePaths) -> None:
    for directory in paths.dirs.values():
        ensure_dir(directory)


def write_json_file(payload: Any, path: str | Path) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")


def compute_checksum(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.exists():
        return None

    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def top_records(data, value_column: str, *, absolute: bool = False, n: int = 5) -> list[dict[str, float | str]]:
    if data.empty:
        return []

    working = data.loc[:, ["date", value_column]].copy()
    ranking = working[value_column].abs() if absolute else working[value_column]
    working = working.loc[ranking.notna()].copy()
    if working.empty:
        return []

    ranking = ranking.loc[working.index]
    ordered = working.assign(_ranking=ranking).sort_values("_ranking", ascending=False).head(n)
    return [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "value": float(row[value_column]),
        }
        for _, row in ordered.iterrows()
    ]
