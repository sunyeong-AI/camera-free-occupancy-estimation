"""Train and record the checkpoint Logistic Regression model."""

import json
import warnings
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from occupancy.baseline import evaluate_predictions, save_run_record
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import split_xy
from occupancy.split import split_data


def fit_pipeline(x_train: pd.DataFrame, y_train: pd.Series, settings: dict) -> Pipeline:
    """Fit the scaler and classifier on Training rows."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**settings)),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            pipeline.fit(x_train, y_train)
        except ConvergenceWarning as error:
            raise RuntimeError("Logistic Regression did not converge.") from error
    return pipeline


def save_pipeline(pipeline: Pipeline, registry: Path) -> Path:
    """Save the fitted pipeline in a new checkpoint version."""
    version_dir = registry / f"logistic-regression-{uuid4().hex}"
    version_dir.mkdir(parents=True)
    path = version_dir / "model.joblib"
    with path.open("xb") as output:
        joblib.dump(pipeline, output)
    return path


def run_logistic_regression() -> tuple[dict, Path, Path]:
    """Train the checkpoint pipeline, score Validation, and record the run."""
    config = load_config()
    settings = config["models"]["logistic_regression"]["hyperparameters"]
    if not isinstance(settings, dict):
        raise ValueError(
            "Configure Logistic Regression hyperparameters before training."
        )

    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    x_train, y_train = split_xy(blocks["train"])
    x_validation, y_validation = split_xy(blocks["validation"])
    pipeline = fit_pipeline(x_train, y_train, settings)
    predicted = pipeline.predict(x_validation)
    metrics = evaluate_predictions(
        y_validation.to_numpy(),
        predicted,
        config["evaluation"]["validation_labels"],
    )

    model_path = save_pipeline(pipeline, PROJECT_ROOT / config["paths"]["registry"])
    restored = joblib.load(model_path)
    if not np.array_equal(predicted, restored.predict(x_validation)):
        raise RuntimeError("Reloaded model changed the Validation predictions.")

    record_path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / "logistic_regression",
        {
            "model": "logistic_regression",
            "model_settings": settings,
            "preprocessing": "StandardScaler",
            "feature_columns": x_train.columns.tolist(),
            "model_version": model_path.parent.name,
            "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_sha256": sha256_file(model_path),
            "reload_predictions_match": True,
            "converged": True,
            "solver_iterations": pipeline.named_steps["model"].n_iter_.tolist(),
            "seed": config["random"]["seed"],
            "uses_random_seed": False,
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
    metrics, record, model = run_logistic_regression()
    print(json.dumps(metrics, indent=2))
    print(f"Run record: {record.relative_to(PROJECT_ROOT)}")
    print(f"Model: {model.relative_to(PROJECT_ROOT)}")
