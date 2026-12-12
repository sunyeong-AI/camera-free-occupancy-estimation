"""One command to train a model on chosen sensor groups and save a new version."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from occupancy.baseline import evaluate_predictions, save_run_record
from occupancy.card import write_card
from occupancy.compare import columns_for
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import split_xy
from occupancy.logistic_regression import fit_pipeline, save_pipeline
from occupancy.pytorch_mlp import fit_network, load_network, save_network
from occupancy.random_forest import fit_forest, save_forest
from occupancy.registry import METADATA_FILE, library_versions
from occupancy.split import split_data

MODELS = ["logistic_regression", "random_forest", "pytorch_mlp"]


def fit_model(model_name, x_train, y_train, config, seed):
    """Fit the named model with the settings from the config file."""
    settings = config["models"][model_name]["hyperparameters"]
    if not isinstance(settings, dict):
        raise ValueError(f"Configure {model_name} hyperparameters before training.")
    n_classes = len(config["target"]["labels"])
    if model_name == "logistic_regression":
        return fit_pipeline(x_train, y_train, settings)
    if model_name == "random_forest":
        return fit_forest(x_train, y_train, settings, seed)
    if model_name == "pytorch_mlp":
        return fit_network(x_train, y_train, settings, seed, n_classes)
    raise ValueError(f"Unknown model: {model_name}")


def save_model(model_name, model, config, registry: Path) -> Path:
    """Save the model as a new registry version (never overwrites)."""
    if model_name == "logistic_regression":
        return save_pipeline(model, registry)
    if model_name == "random_forest":
        return save_forest(model, registry)
    return save_network(model, len(config["target"]["labels"]), registry)


def load_model(model_name, path: Path):
    """Load a saved model from disk."""
    if model_name == "pytorch_mlp":
        return load_network(path)
    return joblib.load(path)


def run_training(model_name, groups, seed=None):
    """Train on the Train rows, score Validation, save a version, record the run."""
    config = load_config()
    if seed is None:
        seed = config["random"]["seed"]
    unknown = [g for g in groups if g not in config["features"]["sensor_groups"]]
    if unknown:
        raise ValueError(f"Unknown sensor groups: {unknown}")

    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    columns = columns_for(groups, config)
    x_train, y_train = split_xy(blocks["train"])
    x_validation, y_validation = split_xy(blocks["validation"])
    x_train, x_validation = x_train[columns], x_validation[columns]

    model = fit_model(model_name, x_train, y_train, config, seed)
    predicted = model.predict(x_validation)
    metrics = evaluate_predictions(
        y_validation.to_numpy(),
        predicted,
        config["evaluation"]["validation_labels"],
    )

    model_path = save_model(
        model_name,
        model,
        config,
        PROJECT_ROOT / config["paths"]["registry"] / "candidates",
    )
    restored = load_model(model_name, model_path)
    if not np.array_equal(predicted, restored.predict(x_validation)):
        raise RuntimeError("Reloaded model changed the Validation predictions.")

    record_path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / model_name,
        {
            "model": model_name,
            "model_settings": config["models"][model_name]["hyperparameters"],
            "sensor_groups": groups,
            "feature_columns": columns,
            "model_version": model_path.parent.name,
            "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_sha256": sha256_file(model_path),
            "reload_predictions_match": True,
            "seed": seed,
            "uses_random_seed": model_name != "logistic_regression",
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
    run = json.loads(record_path.read_text(encoding="utf-8"))
    metadata = {
        **run,
        "version": run["model_version"],
        "source_run_id": run["run_id"],
        "stage": "validation_candidate",
        "labels": config["target"]["labels"],
        "libraries": library_versions(),
        "test_metrics": None,
    }
    with (model_path.parent / METADATA_FILE).open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)
        output.write("\n")
    write_card(metadata, model_path.parent)
    return metrics, record_path, model_path


def main():
    config = load_config()
    all_groups = list(config["features"]["sensor_groups"])
    parser = argparse.ArgumentParser(description="Train and register a model.")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--sensors",
        default="all",
        help="Comma-separated sensor groups, or 'all'. Groups: "
        + ", ".join(all_groups),
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.sensors == "all":
        groups = all_groups
    else:
        groups = [name.strip() for name in args.sensors.split(",")]
    metrics, record, model = run_training(args.model, groups, args.seed)
    print(json.dumps(metrics, indent=2))
    print(f"Run record: {record.relative_to(PROJECT_ROOT)}")
    print(f"Model: {model.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
