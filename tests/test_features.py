import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.features import feature_columns, split_xy


def test_split_xy_uses_configured_sensor_order_and_excludes_metadata():
    columns = feature_columns()
    excluded = ["Date", "Time", "timestamp", "S5_CO2_Slope", "Room_Occupancy_Count"]
    data = pd.DataFrame(1, columns=excluded + columns[::-1], index=[7])

    x, y = split_xy(data)

    assert x.columns.tolist() == [
        "S1_Temp",
        "S2_Temp",
        "S3_Temp",
        "S4_Temp",
        "S1_Light",
        "S2_Light",
        "S3_Light",
        "S4_Light",
        "S1_Sound",
        "S2_Sound",
        "S3_Sound",
        "S4_Sound",
        "S5_CO2",
        "S6_PIR",
        "S7_PIR",
    ]
    pd.testing.assert_series_equal(y, data["Room_Occupancy_Count"])
    assert x.index.equals(y.index)


def test_feature_columns_selects_groups_in_yaml_order():
    assert feature_columns(["pir", "co2"]) == ["S5_CO2", "S6_PIR", "S7_PIR"]


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        (["humidity"], "Unknown sensor groups"),
        ([], "at least one sensor group"),
        (["light", "light"], "only once"),
    ],
)
def test_feature_columns_rejects_invalid_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        feature_columns(groups)


@pytest.mark.parametrize(
    "column", ["timestamp", "S5_CO2_Slope", "Room_Occupancy_Count"]
)
def test_feature_columns_rejects_leakage_in_group_definition(column):
    config = load_config()
    config["features"]["sensor_groups"]["co2"] = [column]
    with pytest.raises(ValueError, match="excluded feature columns"):
        feature_columns(["co2"], config=config)
