"""Check how the light-only model behaves on each Validation day."""

import pandas as pd

from occupancy.compare import columns_for, fit_and_predict, prepare
from occupancy.data import PROJECT_ROOT, load_data
from occupancy.split import split_data

MODEL = "logistic_regression"


def per_day_table() -> pd.DataFrame:
    """Compare light-only and all-sensor predictions for each Validation day."""
    data = prepare()
    config = data["config"]
    blocks = split_data(load_data(config["paths"]["raw_data"]), config)
    days = blocks["validation"]["timestamp"].dt.date.to_numpy()
    truth = data["y_validation"].to_numpy()
    seed = config["random"]["seed"]
    all_groups = list(config["features"]["sensor_groups"])

    frame = pd.DataFrame({"day": days, "truth": truth})
    frame["empty"] = frame["truth"] == 0
    for name, groups in [("light", ["light"]), ("all", all_groups)]:
        columns = columns_for(groups, config)
        predicted, _ = fit_and_predict(MODEL, data, columns, seed)
        frame[f"{name}_correct"] = predicted == truth
        frame[f"{name}_false_alarm"] = (truth == 0) & (predicted > 0)

    return frame.groupby("day").agg(
        rows=("truth", "size"),
        empty_rows=("empty", "sum"),
        light_accuracy=("light_correct", "mean"),
        all_accuracy=("all_correct", "mean"),
        light_false_alarms=("light_false_alarm", "sum"),
        all_false_alarms=("all_false_alarm", "sum"),
    )


if __name__ == "__main__":
    table = per_day_table()
    config = prepare()["config"]
    path = PROJECT_ROOT / config["paths"]["reports"] / "light_check_by_day.csv"
    table.to_csv(path)
    print(table.round(3).to_string())
    print(f"\nSaved: {path.relative_to(PROJECT_ROOT)}")
