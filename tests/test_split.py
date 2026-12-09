import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.split import split_data


@pytest.fixture
def split_example():
    config = load_config()
    config["split"]["expected_rows"] = {
        "train": 4,
        "validation": 4,
        "test": 3,
        "excluded": 4,
    }
    rows = [
        ("2017-12-22 00:00:00", 0),
        ("2017-12-22 01:00:00", 1),
        ("2017-12-22 02:00:00", 2),
        ("2017-12-22 23:59:59", 3),
        ("2017-12-23 00:00:00", 0),
        ("2017-12-23 00:14:59", 0),
        ("2017-12-23 00:15:00", 0),
        ("2017-12-23 01:00:00", 1),
        ("2017-12-23 02:00:00", 2),
        ("2017-12-26 23:59:59", 3),
        ("2017-12-27 00:00:00", 0),
        ("2018-01-10 00:00:00", 0),
        ("2018-01-10 01:00:00", 2),
        ("2018-01-11 23:59:59", 3),
        ("2018-01-12 00:00:00", 0),
    ]
    data = pd.DataFrame(rows, columns=["timestamp", config["target"]["column"]])
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    return data.iloc[::-1], config


def test_split_boundaries_and_exclusions(split_example):
    data, config = split_example
    blocks = split_data(data, config)

    assert blocks["train"].index.tolist() == [0, 1, 2, 3]
    assert blocks["validation"].index.tolist() == [6, 7, 8, 9]
    assert blocks["test"].index.tolist() == [11, 12, 13]
    assert blocks["excluded"].index.tolist() == [4, 5, 10, 14]
    assigned = pd.concat(blocks.values())
    assert assigned.index.is_unique
    assert set(assigned.index) == set(data.index)


def test_split_is_chronological_and_independent_of_seed(split_example):
    data, config = split_example
    first = split_data(data, config)
    config["random"]["seed"] = 123
    second = split_data(data.iloc[::-1], config)

    for name, block in first.items():
        assert block["timestamp"].is_monotonic_increasing
        pd.testing.assert_frame_equal(block, second[name])
    assert first["validation"]["timestamp"].iloc[0] - first["train"]["timestamp"].iloc[
        -1
    ] == pd.Timedelta(minutes=15, seconds=1)


def test_split_rejects_duplicate_timestamps(split_example):
    data, config = split_example
    data = pd.concat([data, data.iloc[:1]])
    with pytest.raises(ValueError, match="unique timestamps"):
        split_data(data, config)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("gap_minutes", 16, "Observed gap"),
        ("train_end", "2017-12-23 00:15:01", "more than once"),
        ("expected_rows", {"train": 1}, "Unexpected split row counts"),
    ],
)
def test_split_rejects_invalid_assignments(split_example, key, value, message):
    data, config = split_example
    config["split"][key] = value
    with pytest.raises(ValueError, match=message):
        split_data(data, config)


def test_split_rejects_unexpected_test_classes(split_example):
    data, config = split_example
    data.loc[12, config["target"]["column"]] = 1
    with pytest.raises(ValueError, match="Unexpected target classes in test"):
        split_data(data, config)
