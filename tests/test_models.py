"""Tests for the Random Forest, the PyTorch network and sensor combinations."""

import numpy as np
import pandas as pd
import pytest

from occupancy.pytorch_mlp import fit_network, load_network, save_network
from occupancy.random_forest import fit_forest
from occupancy.sensors import all_combinations

FOREST_SETTINGS = {
    "n_estimators": 10,
    "max_depth": None,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
}
NETWORK_SETTINGS = {
    "hidden_sizes": [4],
    "learning_rate": 0.01,
    "epochs": 5,
    "batch_size": 16,
    "weight_decay": 0.0,
}
GROUP_NAMES = ["temperature", "light", "sound", "co2", "pir"]


def make_data(rows: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    """Make small fake sensor data with counts 0 to 3 and a weak signal."""
    rng = np.random.default_rng(0)
    y = pd.Series(np.arange(rows) % 4)
    x = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
    x["a"] = x["a"] + y
    return x, y


def test_forest_same_seed_gives_same_predictions():
    x, y = make_data()
    first = fit_forest(x, y, FOREST_SETTINGS, seed=7).predict(x)
    second = fit_forest(x, y, FOREST_SETTINGS, seed=7).predict(x)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("model_name", ["random_forest", "pytorch_mlp"])
def test_model_predicts_one_valid_count_per_row(model_name):
    x, y = make_data()
    if model_name == "random_forest":
        model = fit_forest(x, y, FOREST_SETTINGS, seed=1)
    else:
        model = fit_network(x, y, NETWORK_SETTINGS, 1, 4)
    predicted = model.predict(x)
    assert len(predicted) == len(x)
    assert set(predicted) <= {0, 1, 2, 3}


def test_saved_network_keeps_its_predictions(tmp_path):
    x, y = make_data()
    model = fit_network(x, y, NETWORK_SETTINGS, 3, 4)
    path = save_network(model, 4, tmp_path)
    restored = load_network(path)
    assert np.array_equal(model.predict(x), restored.predict(x))


def test_there_are_31_distinct_sensor_combinations():
    combos = all_combinations(GROUP_NAMES)
    assert len(combos) == 31
    assert all(len(combo) >= 1 for combo in combos)
    assert len({tuple(sorted(combo)) for combo in combos}) == 31
