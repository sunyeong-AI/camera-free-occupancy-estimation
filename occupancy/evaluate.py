"""Evaluate the locked final model once on the test rows."""

import argparse
import json

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.registry import load_version
from occupancy.split import split_data


def calculate_metrics(y_true, y_pred, config):
    """Return the final test metrics using the labels in the config."""
    labels = config["target"]["labels"]
    metric_labels = config["evaluation"]["test"]["metric_labels"]
    unavailable = config["evaluation"]["test"]["unavailable_recall_labels"]

    recalls = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    recall_by_label = {}
    for label, recall in zip(labels, recalls, strict=True):
        if label in unavailable:
            recall_by_label[str(label)] = "N/A"
        else:
            recall_by_label[str(label)] = float(recall)

    return {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=metric_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_by_label": recall_by_label,
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def worst_predictions(test_rows, y_pred, limit=10):
    """Return the largest count errors first, keeping time order for ties."""
    result = test_rows[["timestamp", "Room_Occupancy_Count"]].copy()
    result["predicted_count"] = list(y_pred)
    result["absolute_error"] = (
        result["Room_Occupancy_Count"] - result["predicted_count"]
    ).abs()
    result = result.sort_values(
        ["absolute_error", "timestamp"], ascending=[False, True]
    )
    return result.head(limit)


def evaluate_locked_model(model_version):
    """Load the locked model and score it once on the test split."""
    config = load_config()
    data = load_data()
    test_rows = split_data(data, config)["test"]

    registry = PROJECT_ROOT / config["paths"]["registry"]
    model, metadata = load_version(registry, model_version)
    columns = metadata["feature_columns"]
    y_true = test_rows[config["target"]["column"]]
    y_pred = model.predict(test_rows[columns])

    result = {
        "model_version": metadata["version"],
        "model": metadata["model"],
        "sensor_groups": metadata["sensor_groups"],
        "feature_columns": columns,
        "data_sha256": sha256_file(config["paths"]["raw_data"]),
        "metrics": calculate_metrics(y_true, y_pred, config),
    }
    errors = worst_predictions(test_rows, y_pred)
    return result, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--confirm-final-test", action="store_true")
    args = parser.parse_args()

    if not args.confirm_final_test:
        parser.error("Use --confirm-final-test only after the final model is locked.")

    config = load_config()
    reports = PROJECT_ROOT / config["paths"]["reports"]
    final_path = reports / "final.json"
    errors_path = reports / "error_analysis.csv"
    if final_path.exists() or errors_path.exists():
        raise FileExistsError(
            "Final evaluation files already exist. Do not rerun the test."
        )

    result, errors = evaluate_locked_model(args.model_version)
    reports.mkdir(parents=True, exist_ok=True)
    final_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    errors.to_csv(errors_path, index=False)
    print(f"Wrote {final_path}")
    print(f"Wrote {errors_path}")


if __name__ == "__main__":
    main()
