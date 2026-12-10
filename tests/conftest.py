"""Shared fixtures: a small fitted model and its registry metadata."""

import numpy as np
import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.features import feature_columns
from occupancy.logistic_regression import fit_pipeline


@pytest.fixture(scope="module")
def small_model():
    """A pipeline fitted on eight invented rows that use every sensor column."""
    config = load_config()
    columns = feature_columns(config=config)
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((8, len(columns))), columns=columns)
    x["S5_CO2"] = [400, 410, 600, 620, 800, 820, 1000, 1020]
    y = pd.Series([0, 0, 1, 1, 2, 2, 3, 3])
    settings = config["models"]["logistic_regression"]["hyperparameters"]
    return fit_pipeline(x, y, settings), columns, config


@pytest.fixture
def metadata(small_model):
    _, columns, config = small_model
    metrics = {"macro_f1": 0.9, "recall_per_class": {"0": 1.0, "1": 0.8}}
    return {
        "model": "logistic_regression",
        "model_settings": {"C": 1.0},
        "feature_columns": columns,
        "sensor_groups": list(config["features"]["sensor_groups"]),
        "labels": config["target"]["labels"],
        "metrics": metrics,
        "baseline_metrics": {"macro_f1": 0.234, "recall_per_class": {"0": 1.0}},
        "data_sha256": "abc123",
    }
