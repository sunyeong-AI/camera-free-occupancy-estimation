"""Register the checkpoint Logistic Regression run as a registry version.

python -m occupancy.checkpoint
"""

import json
from pathlib import Path

import joblib

from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT
from occupancy.registry import file_sha256, save_version


def latest_record(directory: Path) -> dict:
    """Return the newest JSON run record in a reports folder."""
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in Path(directory).glob("*.json")
    ]
    if not records:
        raise FileNotFoundError(f"No run records in {directory}")
    return max(records, key=lambda record: record["created_at_utc"])


def register_checkpoint() -> Path:
    config = load_config()
    reports = PROJECT_ROOT / config["paths"]["reports"]
    run = latest_record(reports / "logistic_regression")
    baseline = latest_record(reports / "always_empty")

    model_path = PROJECT_ROOT / run["model_path"]
    # Only load the file the run recorded; joblib files are pickles.
    if file_sha256(model_path) != run["model_sha256"]:
        raise RuntimeError(f"{run['model_path']} does not match its run record")
    model = joblib.load(model_path)

    groups = config["features"]["sensor_groups"]
    used = [g for g, cols in groups.items() if set(cols) & set(run["feature_columns"])]
    metadata = {
        "model": run["model"],
        "model_settings": run["model_settings"],
        "preprocessing": run["preprocessing"],
        "feature_columns": run["feature_columns"],
        "sensor_groups": used,
        "labels": config["target"]["labels"],
        "metrics": run["metrics"],
        "baseline_metrics": baseline["metrics"],
        "test_metrics": None,
        "data_sha256": run["data_sha256"],
        "split": run["split"],
        "seed": run["seed"],
        "source_run_id": run["run_id"],
    }
    return save_version(model, metadata, PROJECT_ROOT / config["paths"]["registry"])


if __name__ == "__main__":
    folder = register_checkpoint()
    print(f"Saved {folder.relative_to(PROJECT_ROOT).as_posix()}")
