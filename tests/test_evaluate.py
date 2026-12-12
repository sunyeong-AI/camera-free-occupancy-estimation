"""Tests for Michael's final evaluation helpers."""

import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.evaluate import calculate_metrics, worst_predictions


@pytest.mark.parametrize(
    "y_true,y_pred,expected_f1",
    [
        ([0, 2, 3], [0, 2, 3], 1.0),
        ([0, 0, 2, 3], [0, 0, 0, 0], 0.2222222222),
    ],
)
def test_calculate_metrics(y_true, y_pred, expected_f1):
    result = calculate_metrics(y_true, y_pred, load_config())

    assert result["macro_f1"] == pytest.approx(expected_f1)
    assert result["recall_by_label"]["1"] == "N/A"
    assert len(result["confusion_matrix"]) == 4


def test_worst_predictions_puts_largest_error_first():
    rows = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2018-01-10 00:00:00", "2018-01-10 00:01:00"]),
            "Room_Occupancy_Count": [0, 3],
        }
    )

    result = worst_predictions(rows, [1, 0], limit=2)

    assert list(result["absolute_error"]) == [3, 1]


def test_worst_predictions_limits_rows():
    rows = pd.DataFrame(
        {
            "timestamp": pd.date_range("2018-01-10", periods=12, freq="min"),
            "Room_Occupancy_Count": [0] * 12,
        }
    )

    result = worst_predictions(rows, [1] * 12)

    assert len(result) == 10
