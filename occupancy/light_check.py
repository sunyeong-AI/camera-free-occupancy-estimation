"""Check how the light-only model behaves on each Validation day."""

import pandas as pd

from occupancy.compare import prepare, save_summary, score_experiment
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT

MODEL = "logistic_regression"


def per_day_table() -> pd.DataFrame:
    """Compare light-only and all-sensor predictions for each Validation day."""
    data = prepare()
    config = data["config"]
    days = data["validation_dates"]
    truth = data["y_validation"].to_numpy()
    seed = config["random"]["seed"]
    all_groups = list(config["features"]["sensor_groups"])

    frame = pd.DataFrame({"day": days, "truth": truth})
    frame["empty"] = frame["truth"] == 0
    for name, groups in [("light", ["light"]), ("all", all_groups)]:
        predicted, _, run_id = score_experiment(
            MODEL, groups, seed, data, "light_check"
        )
        frame[f"{name}_run_id"] = run_id
        frame[f"{name}_correct"] = predicted == truth
        frame[f"{name}_false_alarm"] = (truth == 0) & (predicted > 0)

    return (
        frame.groupby("day")
        .agg(
            rows=("truth", "size"),
            empty_rows=("empty", "sum"),
            light_accuracy=("light_correct", "mean"),
            all_accuracy=("all_correct", "mean"),
            light_false_alarms=("light_false_alarm", "sum"),
            all_false_alarms=("all_false_alarm", "sum"),
            light_run_id=("light_run_id", "first"),
            all_run_id=("all_run_id", "first"),
        )
        .reset_index()
    )


if __name__ == "__main__":
    table = per_day_table()
    path = save_summary(table, load_config(), "light_check_by_day")
    print(table.round(3).to_string())
    print(f"\nSaved: {path.relative_to(PROJECT_ROOT)}")
