"""Run the always-empty baseline and record its validation results."""

import json
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.split import split_data


def predict_always_empty(row_count: int, predicted_label: int) -> np.ndarray:
    """Return the configured constant prediction for every row."""
    return np.full(row_count, predicted_label, dtype=int)


def evaluate_predictions(
    actual: Sequence[int],
    predicted: Sequence[int],
    labels: Sequence[int],
) -> dict:
    """Score validation predictions in the supplied class order."""
    recall = recall_score(
        actual, predicted, labels=labels, average=None, zero_division=0
    )
    return {
        "labels": list(labels),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "recall_per_class": {
            str(label): float(score)
            for label, score in zip(labels, recall, strict=True)
        },
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def save_run_record(directory: Path, record: dict) -> Path:
    """Write a new JSON record without replacing an existing run."""
    run_id = uuid4().hex
    result = {
        **record,
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "packages": {
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "joblib",
                    "torch",
                )
            },
        },
    }
    contents = json.dumps(result, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.json"
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(contents + "\n")
    return path


def run_always_empty() -> tuple[np.ndarray, dict, Path]:
    """Evaluate and record one run on the fixed Validation block."""
    config = load_config()
    data_path = config["paths"]["raw_data"]
    validation = split_data(load_data(data_path), config)["validation"]
    model_settings = config["models"]["always_empty"]
    actual = validation[config["target"]["column"]].to_numpy()
    predicted = predict_always_empty(len(actual), model_settings["predicted_label"])
    metrics = evaluate_predictions(
        actual, predicted, config["evaluation"]["validation_labels"]
    )
    path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / "always_empty",
        {
            "model": "always_empty",
            "model_settings": model_settings,
            "model_version": None,
            "seed": config["random"]["seed"],
            "uses_random_seed": False,
            "data_path": data_path,
            "data_sha256": sha256_file(data_path),
            "split": {
                "evaluated_block": "validation",
                "rows": len(validation),
                "settings": config["split"],
            },
            "metrics": metrics,
        },
    )
    return predicted, metrics, path


if __name__ == "__main__":
    _, metrics, path = run_always_empty()
    print(json.dumps(metrics, indent=2))
    print(f"Run record: {path.relative_to(PROJECT_ROOT)}")
