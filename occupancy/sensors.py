"""Compare all 31 sensor combinations with the selected model."""

from itertools import combinations

import pandas as pd

from occupancy.compare import columns_for, prepare, run_one
from occupancy.data import PROJECT_ROOT

SELECTED_MODEL = "logistic_regression"


def all_combinations(group_names: list[str]) -> list[list[str]]:
    """List every non-empty combination of the sensor groups."""
    return [
        list(combo)
        for size in range(1, len(group_names) + 1)
        for combo in combinations(group_names, size)
    ]


def run_sensor_combinations(model_name: str = SELECTED_MODEL) -> pd.DataFrame:
    """Score every sensor combination on the Validation rows."""
    data = prepare()
    config = data["config"]
    seed = config["random"]["seed"]
    group_names = list(config["features"]["sensor_groups"])

    rows = []
    for groups in all_combinations(group_names):
        try:
            row = run_one(model_name, groups, seed, data)
            row["status"] = "ok"
        except RuntimeError as error:
            row = {
                "model": model_name,
                "sensor_groups": "+".join(groups),
                "n_sensor_types": len(groups),
                "n_measurements": len(columns_for(groups, config)),
                "seed": seed,
                "status": str(error),
            }
        rows.append(row)
        print(f"{row['sensor_groups']}: {row['status']}")
    return pd.DataFrame(rows)


def mark_qualifying(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add the drop versus all sensors and whether each row meets the criteria."""
    success = config["evaluation"]["success"]
    all_groups = "+".join(config["features"]["sensor_groups"])
    full_f1 = table.loc[table["sensor_groups"] == all_groups, "macro_f1"].iloc[0]

    table = table.copy()
    table["f1_drop_vs_all"] = full_f1 - table["macro_f1"]
    recall_columns = ["recall_0", "recall_1", "recall_2", "recall_3"]
    table["qualifies"] = (
        (table["status"] == "ok")
        & (table["n_sensor_types"] < success["sensor_type_count_below"])
        & (table["macro_f1"] >= success["min_macro_f1"])
        & (table[recall_columns].min(axis=1) >= success["min_recall_per_class"])
        & (table["f1_drop_vs_all"] <= success["max_validation_macro_f1_drop"])
    )
    return table


if __name__ == "__main__":
    config = prepare()["config"]
    results = mark_qualifying(run_sensor_combinations(), config)
    path = PROJECT_ROOT / config["paths"]["reports"] / "sensor_combinations.csv"
    results.to_csv(path, index=False)
    print(f"\nSaved: {path.relative_to(PROJECT_ROOT)}")

    shown = [
        "sensor_groups",
        "n_sensor_types",
        "n_measurements",
        "macro_f1",
        "recall_2",
        "f1_drop_vs_all",
        "qualifies",
    ]
    print("\nAll combinations, best Macro F1 first:")
    ranked = results.sort_values("macro_f1", ascending=False)
    print(ranked[shown].round(3).to_string(index=False))

    winners = results[results["qualifies"]].sort_values(
        ["n_sensor_types", "n_measurements", "macro_f1"],
        ascending=[True, True, False],
    )
    print("\nQualifying combinations, smallest first:")
    print(winners[shown].round(3).to_string(index=False))
