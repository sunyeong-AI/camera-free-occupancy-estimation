import json

import numpy as np
import pytest

from occupancy.baseline import (
    evaluate_predictions,
    predict_always_empty,
    save_run_record,
)


def test_always_empty_predictions_are_deterministic():
    first = predict_always_empty(5, 0)
    second = predict_always_empty(5, 0)
    np.testing.assert_array_equal(first, [0, 0, 0, 0, 0])
    np.testing.assert_array_equal(first, second)


def test_evaluate_predictions_includes_all_four_classes():
    actual = [0, 0, 1, 2, 3]
    labels = [0, 1, 2, 3]
    metrics = evaluate_predictions(actual, predict_always_empty(5, 0), labels)

    assert metrics["labels"] == labels
    assert metrics["accuracy"] == pytest.approx(2 / 5)
    assert metrics["macro_f1"] == pytest.approx((4 / 7) / 4)
    assert metrics["recall_per_class"] == {"0": 1.0, "1": 0.0, "2": 0.0, "3": 0.0}
    assert metrics["confusion_matrix"] == [
        [2, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ]


def test_save_run_record_keeps_previous_results(tmp_path):
    first = save_run_record(tmp_path, {"model": "always_empty", "seed": 42})
    original = first.read_bytes()
    second = save_run_record(tmp_path, {"model": "always_empty", "seed": 42})

    assert first != second
    assert first.read_bytes() == original
    record = json.loads(second.read_text(encoding="utf-8"))
    assert record["run_id"] == second.stem
    assert record["seed"] == 42
    assert record["created_at_utc"]
    assert record["environment"]["packages"]["scikit-learn"]
