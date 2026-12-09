"""Select sensor columns in the shared feature order."""

from collections.abc import Sequence

import pandas as pd

from occupancy.config import load_config


def feature_columns(
    groups: Sequence[str] | None = None, *, config: dict | None = None
) -> list[str]:
    """Return the named groups' columns in YAML order, or use all groups."""
    if config is None:
        config = load_config()
    features = config["features"]
    sensor_groups = features["sensor_groups"]
    selected = list(sensor_groups) if groups is None else list(groups)
    if not selected:
        raise ValueError("Select at least one sensor group.")
    unknown = sorted(set(selected).difference(sensor_groups))
    if unknown:
        raise ValueError(f"Unknown sensor groups: {', '.join(unknown)}")
    if len(selected) != len(set(selected)):
        raise ValueError("Select each sensor group only once.")

    columns = [
        column
        for name, group_columns in sensor_groups.items()
        if name in selected
        for column in group_columns
    ]
    excluded = {
        *features["timestamp_columns"],
        *features["excluded_sensor_columns"],
        "timestamp",
        config["target"]["column"],
    }
    if excluded.intersection(columns):
        raise ValueError("Sensor groups contain excluded feature columns.")
    return columns


def split_xy(
    data: pd.DataFrame, groups: Sequence[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the selected sensor readings and target with aligned rows."""
    config = load_config()
    columns = feature_columns(groups, config=config)
    return data.loc[:, columns], data[config["target"]["column"]]
