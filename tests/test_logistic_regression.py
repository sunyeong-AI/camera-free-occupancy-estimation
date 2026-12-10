import joblib
import numpy as np
import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.logistic_regression import fit_pipeline, save_pipeline


@pytest.fixture
def training_example():
    x = pd.DataFrame({"sensor": [0.0, 1.0, 3.0, 4.0, 7.0, 8.0, 11.0, 12.0]})
    y = pd.Series([0, 0, 1, 1, 2, 2, 3, 3])
    settings = load_config()["models"]["logistic_regression"]["hyperparameters"]
    return x, y, settings


def test_fit_pipeline_scales_using_training_rows(training_example):
    x, y, settings = training_example
    pipeline = fit_pipeline(x, y, settings)

    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, x.mean())
    np.testing.assert_array_equal(pipeline.classes_, [0, 1, 2, 3])
    assert pipeline.named_steps["model"].n_iter_.max() < settings["max_iter"]


def test_fit_pipeline_rejects_nonconvergence(training_example):
    x, y, settings = training_example
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_pipeline(x, y, {**settings, "max_iter": 1})


def test_saved_pipeline_preserves_predictions_and_previous_version(
    tmp_path, training_example
):
    x, y, settings = training_example
    pipeline = fit_pipeline(x, y, settings)
    validation = pd.DataFrame({"sensor": [0.5, 3.5, 7.5, 11.5]})
    before = pipeline.predict(validation)

    first = save_pipeline(pipeline, tmp_path)
    original_bytes = first.read_bytes()
    second = save_pipeline(pipeline, tmp_path)

    assert first.parent != second.parent
    assert first.read_bytes() == original_bytes
    np.testing.assert_array_equal(joblib.load(first).predict(validation), before)
