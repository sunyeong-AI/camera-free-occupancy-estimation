"""Refit the locked model on Train + Validation rows. Test rows are never used."""

import argparse
import json

import numpy as np
import pandas as pd

from occupancy.baseline import save_run_record
from occupancy.checkpoint import register_refit
from occupancy.compare import columns_for
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import split_xy
from occupancy.split import split_data
from occupancy.train import MODELS, fit_model, load_model, save_model


def run_refit(model_name, groups, seed=None):
    """Fit on the configured refit blocks, save a new version, record the run."""
    config = load_config()
    if seed is None:
        seed = config["random"]["seed"]
    unknown = [g for g in groups if g not in config["features"]["sensor_groups"]]
    if unknown:
        raise ValueError(f"Unknown sensor groups: {unknown}")

    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    block_names = config["training"]["final_refit_splits"]
    if "test" in block_names:
        raise ValueError("The refit must not use Test rows.")
    columns = columns_for(groups, config)
    x_fit, y_fit = split_xy(pd.concat([blocks[name] for name in block_names]))
    x_fit = x_fit[columns]

    model = fit_model(model_name, x_fit, y_fit, config, seed)
    model_path = save_model(
        model_name, model, config, PROJECT_ROOT / config["paths"]["registry"]
    )
    restored = load_model(model_name, model_path)
    if not np.array_equal(model.predict(x_fit), restored.predict(x_fit)):
        raise RuntimeError("Reloaded model changed its predictions.")

    record_path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / f"{model_name}_refit",
        {
            "model": model_name,
            "stage": "final_refit",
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
                "fit_blocks": block_names,
                "fit_rows": len(x_fit),
                "settings": config["split"],
            },
            "metrics": None,
            "note": "Refit model. Not scored here. Test rows not used.",
        },
    )
    return record_path, model_path


def main():
    config = load_config()
    all_groups = list(config["features"]["sensor_groups"])
    parser = argparse.ArgumentParser(description="Refit the locked model.")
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
    record, model = run_refit(args.model, groups, args.seed)
    print(json.dumps({"sensor_groups": groups}, indent=2))
    print(f"Run record: {record.relative_to(PROJECT_ROOT)}")
    print(f"Model: {model.relative_to(PROJECT_ROOT)}")
    # Also save the refit as a numbered version with metadata and a model card.
    version = register_refit(record)
    print(f"Registry version: {version.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
