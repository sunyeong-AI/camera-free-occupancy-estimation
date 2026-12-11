import json

import joblib
import numpy as np
import pandas as pd
import pytest

from occupancy import checkpoint, compare, light_check, refit, train
from occupancy.config import load_config
from occupancy.data import sha256_file
from occupancy.features import feature_columns
from occupancy.sensors import always_empty_macro_f1, mark_qualifying


class StubModel:
    def predict(self, data):
        return np.arange(len(data)) % 4


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    config = load_config()
    columns = feature_columns(config=config)
    x = pd.DataFrame(1, index=range(4), columns=columns)
    y = pd.Series([0, 1, 2, 3], name=config["target"]["column"])
    blocks = {"train": x.assign(**{y.name: y}), "validation": x.assign(**{y.name: y})}
    config["split"]["expected_rows"].update({"train": len(x), "validation": len(x)})
    data = {
        "config": config,
        "x_train": x,
        "y_train": y,
        "x_validation": x,
        "y_validation": y,
        "data_sha256": "example-hash",
    }
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "load_config", lambda: config)
    monkeypatch.setattr(train, "load_data", lambda _: blocks)
    monkeypatch.setattr(train, "split_data", lambda rows, _: rows)
    monkeypatch.setattr(train, "fit_model", lambda *args: StubModel())
    monkeypatch.setattr(
        train,
        "sha256_file",
        lambda path: "example-hash" if isinstance(path, str) else sha256_file(path),
    )
    return config, data, tmp_path


def test_compare_preserves_records_and_summary(fake_run, monkeypatch):
    config, data, root = fake_run
    settings = config["models"]["logistic_regression"]["hyperparameters"]
    monkeypatch.setattr(
        compare, "fit_and_predict", lambda *args: (np.arange(4), settings)
    )

    first = compare.run_one("logistic_regression", ["pir", "light"], 42, data)
    directory = root / "reports" / "model_comparison"
    first_path = directory / f"{first['run_id']}.json"
    original = first_path.read_bytes()
    second = compare.run_one("logistic_regression", ["pir", "light"], 42, data)
    table = pd.DataFrame([first, second])
    prior = root / "reports" / "model_comparison.csv"
    prior.write_text("historical\n")
    summary_one = compare.save_summary(table, config, "model_comparison")
    summary_two = compare.save_summary(table, config, "model_comparison")

    record = json.loads(original)
    assert record["feature_columns"] == feature_columns(["light", "pir"])
    assert record["model_settings"] == settings
    assert record["data_sha256"] == "example-hash"
    assert record["split"]["evaluated_block"] == "validation"
    assert record["metrics"]["macro_f1"] == 1
    assert first["run_id"] != second["run_id"] and first_path.read_bytes() == original
    assert summary_one != summary_two and prior.read_text() == "historical\n"


def test_failed_experiment_is_recorded(fake_run, monkeypatch):
    _, data, root = fake_run

    def fail(*args):
        raise RuntimeError("Did not converge.")

    monkeypatch.setattr(compare, "fit_and_predict", fail)
    with pytest.raises(RuntimeError, match="Did not converge"):
        compare.run_one(
            "logistic_regression", ["light"], 42, data, "sensor_combinations"
        )
    (path,) = (root / "reports" / "sensor_combinations").glob("*.json")
    record = json.loads(path.read_text())
    assert record["error"] == "Did not converge."
    assert record["metrics"] is None
    assert record["feature_columns"] == feature_columns(["light"])


def test_sensor_threshold_requires_strict_improvement(fake_run):
    config, _, _ = fake_run
    data = pd.DataFrame(
        {
            "sensor_groups": ["temperature+light+sound+co2+pir", "light", "pir"],
            "status": ["ok"] * 3,
            "n_sensor_types": [5, 1, 1],
            "macro_f1": [0.90, 0.90, 0.91],
            **{f"recall_{label}": [0.9] * 3 for label in range(4)},
        }
    )
    assert mark_qualifying(data, config, 0.90)["qualifies"].tolist() == [
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="always-empty Macro F1 is required"):
        mark_qualifying(data, config)


def test_baseline_record_must_match_validation_data(fake_run):
    config, _, root = fake_run
    record = {
        "model": "always_empty",
        "model_settings": config["models"]["always_empty"],
        "data_sha256": "example-hash",
        "split": {
            "evaluated_block": "validation",
            "settings": config["split"],
            "rows": 4,
        },
        "metrics": {"labels": [0, 1, 2, 3], "macro_f1": 0.1},
    }
    (root / "baseline.json").write_text(json.dumps(record))
    assert always_empty_macro_f1(root, config, "example-hash") == 0.1
    with pytest.raises(ValueError, match="No always-empty record matches"):
        always_empty_macro_f1(root, config, "other-hash")


def test_train_writes_candidate_metadata_and_card(fake_run):
    _, _, root = fake_run
    _, record_path, model_path = train.run_training("logistic_regression", ["light"])
    metadata = json.loads((model_path.parent / "metadata.json").read_text())

    assert model_path.parent.parent == root / "registry" / "candidates"
    assert metadata["source_run_id"] == record_path.stem
    assert metadata["model_sha256"] == sha256_file(model_path)
    assert metadata["feature_columns"] == feature_columns(["light"])
    assert metadata["test_metrics"] is None
    assert (model_path.parent / "MODEL_CARD.md").is_file()


def test_light_check_links_both_experiments(fake_run, monkeypatch):
    config, data, root = fake_run
    data["validation_dates"] = ["2017-12-23"] * 4
    settings = config["models"]["logistic_regression"]["hyperparameters"]
    monkeypatch.setattr(light_check, "prepare", lambda: data)
    monkeypatch.setattr(
        compare, "fit_and_predict", lambda *args: (np.arange(4), settings)
    )

    table = light_check.per_day_table()

    for name in ("light", "all"):
        run_id = table.loc[0, f"{name}_run_id"]
        path = root / "reports" / "light_check" / f"{run_id}.json"
        assert json.loads(path.read_text())["metrics"]["macro_f1"] == 1


def test_refit_cli_registers_with_matching_validation_record(fake_run, monkeypatch):
    config, _, root = fake_run
    _, validation_path, model_path = train.run_training(
        "logistic_regression", ["light"]
    )
    run = json.loads(validation_path.read_text())
    unrelated_path = validation_path.with_name("unrelated.json")
    unrelated_path.write_text(
        json.dumps({**run, "seed": 123, "created_at_utc": "9999-01-01"})
    )
    refit_path = root / "refit.json"
    refit_path.write_text(
        json.dumps(
            {
                **run,
                "run_id": "refit",
                "metrics": None,
                "split": {"settings": config["split"], "fit_rows": 8},
            }
        )
    )
    assert isinstance(joblib.load(model_path), StubModel)
    (root / "reports" / "always_empty").mkdir()
    (root / "reports" / "always_empty" / "baseline.json").write_text(
        json.dumps({"metrics": {}, "created_at_utc": "2026-12-11"})
    )
    monkeypatch.setattr(checkpoint, "PROJECT_ROOT", root)
    monkeypatch.setattr(checkpoint, "load_config", lambda: config)
    monkeypatch.setattr(refit, "PROJECT_ROOT", root)
    monkeypatch.setattr(refit, "load_config", lambda: config)
    monkeypatch.setattr(refit, "run_refit", lambda *args: (refit_path, model_path))
    monkeypatch.setattr(
        "sys.argv",
        [
            "refit",
            "--model",
            "logistic_regression",
            "--sensors",
            "light",
            "--seed",
            "42",
        ],
    )
    refit.main()

    metadata = json.loads((root / "registry" / "v0001" / "metadata.json").read_text())
    assert metadata["validation_run_id"] == validation_path.stem
    assert metadata["stage"] == "final_refit" and metadata["test_metrics"] is None
    assert metadata["metrics"] == run["metrics"]
    validation_path.unlink()
    with pytest.raises(ValueError, match="No Validation run matches"):
        checkpoint.register_refit(refit_path)
    assert not (root / "registry" / "v0002").exists()
