"""Assign rows to the shared chronological split."""

import pandas as pd

from occupancy.config import load_config


def split_data(
    data: pd.DataFrame, config: dict | None = None
) -> dict[str, pd.DataFrame]:
    """Return chronological train, validation, test, and excluded rows."""
    if config is None:
        config = load_config()
    settings = config["split"]
    target = config["target"]["column"]

    timestamps = data["timestamp"]
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError("Split requires valid, unique timestamps.")
    ordered = data.sort_values("timestamp")
    timestamps = ordered["timestamp"]

    masks = {}
    for name in ("train", "validation", "test"):
        start = pd.Timestamp(settings[f"{name}_start"])
        end = pd.Timestamp(settings[f"{name}_end"])
        masks[name] = (timestamps >= start) & (timestamps < end)
    membership = pd.DataFrame(masks).sum(axis=1)
    if membership.gt(1).any():
        raise ValueError("Split boundaries assign some rows more than once.")
    masks["excluded"] = membership.eq(0)
    blocks = {name: ordered.loc[mask].copy() for name, mask in masks.items()}
    counts = {name: len(block) for name, block in blocks.items()}
    expected_counts = settings["expected_rows"]
    if counts != expected_counts:
        raise ValueError(
            f"Unexpected split row counts: {counts}. Expected {expected_counts}."
        )

    evaluation = config["evaluation"]
    expected_labels = {
        "train": config["target"]["labels"],
        "validation": evaluation["validation_labels"],
        "test": evaluation["test"]["metric_labels"],
    }
    for name, labels in expected_labels.items():
        if set(blocks[name][target]) != set(labels):
            raise ValueError(f"Unexpected target classes in {name}. Expected {labels}.")

    minimum_gap = pd.Timedelta(minutes=settings["gap_minutes"])
    for previous, following in (("train", "validation"), ("validation", "test")):
        gap = (
            blocks[following]["timestamp"].iloc[0]
            - blocks[previous]["timestamp"].iloc[-1]
        )
        if gap < minimum_gap:
            raise ValueError(
                f"Observed gap from {previous} to {following} is too short."
            )

    return blocks
