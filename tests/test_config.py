from pathlib import Path

import pytest
import yaml

from occupancy.config import load_config


def test_load_default_config_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()

    assert config["paths"]["raw_data"] == "data/raw/Occupancy_Estimation.csv"
    assert config["evaluation"]["test"]["metric_labels"] == [0, 2, 3]


@pytest.mark.parametrize("contents", ["split: [", "- split", ""])
def test_reject_invalid_yaml(tmp_path, contents):
    path = tmp_path / "invalid.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot read config|YAML mapping"):
        load_config(path)


def test_reject_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Cannot read config"):
        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("keys", "value", "message"),
    [
        (("paths", "raw_data"), "C:/private/data.csv", "project-relative"),
        (("split", "train_end"), "yesterday", "valid timestamp"),
        (("split", "validation_start"), "2017-12-22 00:00:00", "chronological"),
        (("split", "validation_start"), "2017-12-23 00:14:59", "minimum gap"),
        (("split", "gap_minutes"), 0, "at least 15"),
        (("split", "shuffle"), True, "without shuffle"),
        (("evaluation", "validation_labels"), [0, 2, 3], "all target labels"),
        (("evaluation", "test", "metric_labels"), [0, 1, 2, 3], "partition"),
        (("training", "cross_validation"), True, r"training\.cross_validation"),
        (
            ("training", "report_repeat_mean_and_variability"),
            False,
            r"training\.report_repeat_mean_and_variability",
        ),
        (("training", "fit_splits"), ["train", "validation"], r"training\.fit_splits"),
        (
            ("training", "final_refit_splits"),
            ["train"],
            r"training\.final_refit_splits",
        ),
        (("evaluation", "selection_split"), "test", r"evaluation\.selection_split"),
        (("evaluation", "final_test_runs"), 2, r"evaluation\.final_test_runs"),
        (("evaluation", "final_test_runs"), True, r"evaluation\.final_test_runs"),
    ],
)
def test_reject_invalid_settings(tmp_path, keys, value, message):
    config = load_config()
    section = config
    for key in keys[:-1]:
        section = section[key]
    section[keys[-1]] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_reject_missing_boundary(tmp_path: Path):
    config = load_config()
    del config["split"]["test_end"]
    path = tmp_path / "missing-key.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required setting: test_end"):
        load_config(path)
