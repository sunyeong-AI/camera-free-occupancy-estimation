"""Train and record the Random Forest model."""

import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from occupancy.baseline import evaluate_predictions, save_run_record
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import split_xy
from occupancy.split import split_data


def fit_forest(
    x_train: pd.DataFrame, y_train: pd.Series, settings: dict, seed: int
) -> RandomForestClassifier:
    """Fit the Random Forest on Training rows with a fixed seed."""
    model = RandomForestClassifier(**settings, random_state=seed)
    model.fit(x_train, y_train)
    return model


def save_forest(model: RandomForestClassifier, registry: Path) -> Path:
    """Save the fitted model in a new version folder (never overwrites)."""
    version_dir = registry / f"random-forest-{uuid4().hex}"
    version_dir.mkdir(parents=True)
    path = version_dir / "model.joblib"
    with path.open("xb") as output:
        joblib.dump(model, output)
    return path


def run_random_forest(seed: int | None = None) -> tuple[dict, Path, Path]:
    """Train the forest, score Validation, and record the run."""
    config = load_config()
    settings = config["models"]["random_forest"]["hyperparameters"]
    if not isinstance(settings, dict):
        raise ValueError("Configure Random Forest hyperparameters before training.")
    if seed is None:
        seed = config["random"]["seed"]

    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    x_train, y_train = split_xy(blocks["train"])
    x_validation, y_validation = split_xy(blocks["validation"])

    model = fit_forest(x_train, y_train, settings, seed)
    predicted = model.predict(x_validation)
    metrics = evaluate_predictions(
        y_validation.to_numpy(),
        predicted,
        config["evaluation"]["validation_labels"],
    )

    model_path = save_forest(model, PROJECT_ROOT / config["paths"]["registry"])
    restored = joblib.load(model_path)
    if not np.array_equal(predicted, restored.predict(x_validation)):
        raise RuntimeError("Reloaded model changed the Validation predictions.")

    record_path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / "random_forest",
        {
            "model": "random_forest",
            "model_settings": settings,
            "preprocessing": "none",
            "feature_columns": x_train.columns.tolist(),
            "model_version": model_path.parent.name,
            "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_sha256": sha256_file(model_path),
            "reload_predictions_match": True,
            "seed": seed,
            "uses_random_seed": True,
            "data_path": data_path,
            "data_sha256": sha256_file(data_path),
            "split": {
                "fit_block": "train",
                "fit_rows": len(x_train),
                "evaluated_block": "validation",
                "rows": len(x_validation),
                "settings": config["split"],
            },
            "metrics": metrics,
        },
    )
    return metrics, record_path, model_path


if __name__ == "__main__":
    metrics, record, model = run_random_forest()
    print(json.dumps(metrics, indent=2))
    print(f"Run record: {record.relative_to(PROJECT_ROOT)}")
    print(f"Model: {model.relative_to(PROJECT_ROOT)}")
