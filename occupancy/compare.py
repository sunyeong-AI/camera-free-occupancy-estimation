"""Compare models and sensor combinations on the Validation rows."""

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from occupancy.baseline import evaluate_predictions, save_run_record
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import feature_columns, split_xy
from occupancy.logistic_regression import fit_pipeline
from occupancy.pytorch_mlp import fit_network
from occupancy.random_forest import fit_forest
from occupancy.split import split_data

MODELS = ["logistic_regression", "random_forest", "pytorch_mlp"]


def prepare() -> dict:
    """Load the config, the shared split and the data fingerprint."""
    config = load_config()
    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    x_train, y_train = split_xy(blocks["train"])
    x_validation, y_validation = split_xy(blocks["validation"])
    return {
        "config": config,
        "x_train": x_train,
        "y_train": y_train,
        "x_validation": x_validation,
        "y_validation": y_validation,
        "validation_dates": blocks["validation"]["timestamp"].dt.date.to_numpy(),
        "data_sha256": sha256_file(data_path),
    }


def columns_for(groups: list[str], config: dict) -> list[str]:
    """List the sensor columns that belong to the chosen sensor groups."""
    return feature_columns(groups, config=config)


def fit_and_predict(model_name: str, data: dict, columns: list[str], seed: int):
    """Train one model on Training rows and predict the Validation rows."""
    config = data["config"]
    settings = config["models"][model_name]["hyperparameters"]
    x_train = data["x_train"][columns]
    x_validation = data["x_validation"][columns]
    y_train = data["y_train"]
    n_classes = len(config["target"]["labels"])

    if model_name == "logistic_regression":
        model = fit_pipeline(x_train, y_train, settings)
    elif model_name == "random_forest":
        model = fit_forest(x_train, y_train, settings, seed)
    elif model_name == "pytorch_mlp":
        model = fit_network(x_train, y_train, settings, seed, n_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.predict(x_validation), settings


def score_experiment(model_name, groups, seed, data, experiment):
    """Score and record one Validation experiment as it finishes."""
    config = data["config"]
    columns = columns_for(groups, config)
    record = {
        "model": model_name,
        "model_settings": config["models"][model_name]["hyperparameters"],
        "sensor_groups": groups,
        "feature_columns": columns,
        "seed": seed,
        "uses_random_seed": model_name != "logistic_regression",
        "data_sha256": data["data_sha256"],
        "split": {
            "fit_block": "train",
            "fit_rows": len(data["y_train"]),
            "evaluated_block": "validation",
            "rows": len(data["y_validation"]),
            "settings": config["split"],
        },
    }
    directory = PROJECT_ROOT / config["paths"]["reports"] / experiment
    try:
        predicted, _ = fit_and_predict(model_name, data, columns, seed)
    except RuntimeError as error:
        save_run_record(directory, {**record, "metrics": None, "error": str(error)})
        raise
    metrics = evaluate_predictions(
        data["y_validation"].to_numpy(),
        predicted,
        config["evaluation"]["validation_labels"],
    )
    path = save_run_record(directory, {**record, "metrics": metrics})
    return predicted, metrics, path.stem


def save_summary(table: pd.DataFrame, config: dict, name: str) -> Path:
    """Write a new summary beside earlier results."""
    directory = PROJECT_ROOT / config["paths"]["reports"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{uuid4().hex}.csv"
    table.to_csv(path, index=False, mode="x")
    return path


def run_one(
    model_name: str,
    groups: list[str],
    seed: int,
    data: dict,
    experiment: str = "model_comparison",
) -> dict:
    """Run one experiment and return one row of the results table."""
    config = data["config"]
    columns = columns_for(groups, config)
    _, metrics, run_id = score_experiment(model_name, groups, seed, data, experiment)
    settings = config["models"][model_name]["hyperparameters"]
    recalls = {str(k): v for k, v in metrics["recall_per_class"].items()}
    return {
        "run_id": run_id,
        "model": model_name,
        "sensor_groups": "+".join(groups),
        "n_sensor_types": len(groups),
        "n_measurements": len(columns),
        "seed": seed,
        "macro_f1": metrics["macro_f1"],
        "recall_0": recalls["0"],
        "recall_1": recalls["1"],
        "recall_2": recalls["2"],
        "recall_3": recalls["3"],
        "settings": json.dumps(settings),
        "data_sha256": data["data_sha256"],
    }


def compare_models_all_sensors() -> pd.DataFrame:
    """Run every model with every seed using all five sensor groups."""
    data = prepare()
    config = data["config"]
    groups = list(config["features"]["sensor_groups"])
    rows = []
    for model_name in MODELS:
        for seed in config["random"]["repeat_seeds"]:
            row = run_one(model_name, groups, seed, data)
            rows.append(row)
            print(f"{model_name} seed={seed} macro_f1={row['macro_f1']:.3f}")
    table = pd.DataFrame(rows)
    path = save_summary(table, config, "model_comparison")
    print(f"Saved: {path.relative_to(PROJECT_ROOT)}")
    return table


if __name__ == "__main__":
    results = compare_models_all_sensors()
    columns = ["macro_f1", "recall_0", "recall_1", "recall_2", "recall_3"]
    grouped = results.groupby("model")[columns]
    print("\nMean over seeds:")
    print(grouped.mean().round(3))
    print("\nSpread (standard deviation) over seeds:")
    print(grouped.std().round(3))
