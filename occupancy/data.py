"""Read the original occupancy CSV and identify it by SHA-256."""

from hashlib import file_digest
from pathlib import Path

import pandas as pd

from occupancy.config import DEFAULT_CONFIG, load_config

PROJECT_ROOT = DEFAULT_CONFIG.parents[1]


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the CSV in source order and add a timestamp on the CSV clock."""
    config = load_config()
    csv_path = PROJECT_ROOT / (config["paths"]["raw_data"] if path is None else path)
    features = config["features"]
    date_column, time_column = features["timestamp_columns"]
    required = {date_column, time_column, config["target"]["column"]}
    required.update(features["excluded_sensor_columns"])
    for columns in features["sensor_groups"].values():
        required.update(columns)

    try:
        data = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            dtype={date_column: "string", time_column: "string"},
            float_precision="round_trip",
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Occupancy CSV not found: {csv_path}") from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as error:
        raise ValueError(f"Cannot read occupancy CSV {csv_path}: {error}") from error

    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    timestamp = pd.to_datetime(
        data[date_column] + " " + data[time_column],
        format="%Y/%m/%d %H:%M:%S",
        errors="coerce",
    )
    invalid = timestamp.isna()
    if invalid.any():
        record = invalid.idxmax() + 1
        raise ValueError(f"Invalid date or time in CSV data record {record}.")

    return data.assign(timestamp=timestamp)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of a file without changing its bytes."""
    with (PROJECT_ROOT / path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()
