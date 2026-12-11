"""Register saved training runs as registry versions for the app.

python -m occupancy.checkpoint   (the all-sensor checkpoint, v0001)
python -m occupancy.refit ...    (the locked refit; registered automatically)
"""

import json
from collections.abc import Callable
from pathlib import Path

import joblib

from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT
from occupancy.registry import file_sha256, save_version


def latest_record(
    directory: Path,
    feature_columns: list[str] | None = None,
    *,
    matches: Callable[[dict], bool] | None = None,
) -> dict:
    """Return the newest JSON run record, optionally with these input columns."""
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in Path(directory).glob("*.json")
    ]
    if feature_columns is not None:
        records = [r for r in records if r.get("feature_columns") == feature_columns]
    if matches is not None:
        records = [r for r in records if matches(r)]
    if not records:
        raise FileNotFoundError(f"No matching run records in {Path(directory).name}")
    return max(records, key=lambda record: record["created_at_utc"])


def _load_recorded_model(run: dict):
    """Load the model file a run recorded, after checking its hash."""
    model_path = PROJECT_ROOT / run["model_path"]
    # Only load the file the run recorded; joblib files are pickles.
    if file_sha256(model_path) != run["model_sha256"]:
        raise RuntimeError(f"{run['model_path']} does not match its run record")
    return joblib.load(model_path)


def _metadata(run: dict, metrics: dict, config: dict, reports: Path) -> dict:
    groups = config["features"]["sensor_groups"]
    used = [g for g, cols in groups.items() if set(cols) & set(run["feature_columns"])]
    return {
        "model": run["model"],
        "model_settings": run["model_settings"],
        "feature_columns": run["feature_columns"],
        "sensor_groups": used,
        "labels": config["target"]["labels"],
        "metrics": metrics,
        "baseline_metrics": latest_record(reports / "always_empty")["metrics"],
        "test_metrics": None,
        "data_sha256": run["data_sha256"],
        "split": run["split"],
        "seed": run["seed"],
        "source_run_id": run["run_id"],
    }


def register_checkpoint() -> Path:
    """Register the all-sensor Logistic Regression checkpoint run."""
    config = load_config()
    reports = PROJECT_ROOT / config["paths"]["reports"]
    all_columns = [
        c for cols in config["features"]["sensor_groups"].values() for c in cols
    ]
    run = latest_record(reports / "logistic_regression", all_columns)
    metadata = {
        **_metadata(run, run["metrics"], config, reports),
        "stage": "checkpoint",
        "preprocessing": run.get("preprocessing"),
    }
    model = _load_recorded_model(run)
    return save_version(model, metadata, PROJECT_ROOT / config["paths"]["registry"])


def register_refit(record_path: Path) -> Path:
    """Register a refit run, with the Validation scores of the same settings."""
    config = load_config()
    reports = PROJECT_ROOT / config["paths"]["reports"]
    refit = json.loads(Path(record_path).read_text(encoding="utf-8"))
    if refit["model"] == "pytorch_mlp":
        raise ValueError("The app serves scikit-learn models with predict_proba only.")

    # The refit itself is not scored; use the Train-only run with the same inputs.
    def matches_refit(run: dict) -> bool:
        split = run["split"]
        settings = refit["split"]["settings"]
        return (
            all(
                run[key] == refit[key]
                for key in ("model", "model_settings", "data_sha256", "seed")
            )
            and split["fit_block"] == "train"
            and split["evaluated_block"] == "validation"
            and split["settings"] == settings
            and split["fit_rows"] == settings["expected_rows"]["train"]
            and split["rows"] == settings["expected_rows"]["validation"]
            and run["metrics"]["labels"] == config["evaluation"]["validation_labels"]
        )

    try:
        validation_run = latest_record(
            reports / refit["model"], refit["feature_columns"], matches=matches_refit
        )
    except FileNotFoundError as error:
        raise ValueError(
            "No Validation run matches this refit's inputs, settings, data, and seed."
        ) from error
    metadata = {
        **_metadata(refit, validation_run["metrics"], config, reports),
        "stage": "final_refit",
        "validation_run_id": validation_run["run_id"],
    }
    model = _load_recorded_model(refit)
    return save_version(model, metadata, PROJECT_ROOT / config["paths"]["registry"])


if __name__ == "__main__":
    folder = register_checkpoint()
    print(f"Saved {folder.relative_to(PROJECT_ROOT).as_posix()}")
