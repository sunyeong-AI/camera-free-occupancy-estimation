"""Load a saved version, check one set of inputs and predict the occupancy."""

import math
import os
import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from occupancy.config import DEFAULT_CONFIG, load_config
from occupancy.registry import load_version

# The repository root; data.py is not needed (and not uploaded) to serve the app.
PROJECT_ROOT = DEFAULT_CONFIG.parents[1]


class InputError(ValueError):
    """An input is missing, not a number, or outside its accepted range."""


class Predictor:
    """Wrap one loaded model version with the app's input checks."""

    def __init__(self, model, metadata: dict, config: dict):
        self.model = model
        self.metadata = metadata
        self.columns = list(metadata["feature_columns"])
        app = config["app"]
        self.max_seconds = app["max_prediction_seconds"]
        # Map every input column to its sensor group's range and unit.
        self.group_of = {
            column: group
            for group, columns in config["features"]["sensor_groups"].items()
            for column in columns
        }
        self.limits = {c: app["input_limits"][self.group_of[c]] for c in self.columns}
        self.units = {c: app["units"][self.group_of[c]] for c in self.columns}
        self.binary = {
            c for c in self.columns if self.group_of[c] in app["binary_groups"]
        }

    def check(self, values: Mapping) -> pd.DataFrame:
        """Return the inputs as a one-row table, or raise InputError."""
        row = {}
        for column in self.columns:
            value = values.get(column)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise InputError(f"Please enter a value for {column}.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise InputError(f"{column} must be a number, got {value!r}.") from None
            if not math.isfinite(number):
                raise InputError(f"{column} must be a finite number.")
            low, high = self.limits[column]
            if not low <= number <= high:
                raise InputError(
                    f"{column} must be between {low} and {high} "
                    f"{self.units[column]}, got {value}."
                )
            if column in self.binary and number not in (0, 1):
                raise InputError(f"{column} is a motion flag and must be 0 or 1.")
            row[column] = number
        return pd.DataFrame([row], columns=self.columns)

    def predict(self, values: Mapping) -> dict:
        """Return the estimated count, class probabilities and time taken."""
        row = self.check(values)
        start = time.perf_counter()
        count = int(self.model.predict(row)[0])
        probabilities = self.model.predict_proba(row)[0]
        seconds = time.perf_counter() - start
        return {
            "count": count,
            "probabilities": {
                int(label): float(p)
                for label, p in zip(self.model.classes_, probabilities, strict=True)
            },
            "seconds": seconds,
            "within_time_limit": seconds < self.max_seconds,
        }


def load_predictor(
    environ: Mapping | None = None, config: dict | None = None
) -> Predictor:
    """Load the version named by MODEL_ROOT and MODEL_VERSION in the environment."""
    environ = os.environ if environ is None else environ
    config = load_config() if config is None else config
    root = environ.get("MODEL_ROOT") or config["paths"]["registry"]
    requested = environ.get("MODEL_VERSION") or config["app"]["model_version"]
    registry = Path(root) if Path(root).is_absolute() else PROJECT_ROOT / root
    model, metadata = load_version(registry, requested)
    return Predictor(model, metadata, config)
