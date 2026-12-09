import pandas as pd
import pytest

from occupancy.config import load_config
from occupancy.data import load_data, sha256_file


@pytest.fixture
def csv_rows():
    features = load_config()["features"]
    rows = {
        column: [0, 0]
        for columns in features["sensor_groups"].values()
        for column in columns
    }
    rows.update(
        Date=["2017/12/23", "2017/12/22"],
        Time=["00:15:23", "10:49:41"],
        S1_Temp=[24.94, 25.1],
        S5_CO2_Slope=[-0.5, 0.25],
        Room_Occupancy_Count=[2, 1],
    )
    return rows


def test_load_data_from_configured_path(tmp_path, monkeypatch, csv_rows):
    path = tmp_path / load_config()["paths"]["raw_data"]
    path.parent.mkdir(parents=True)
    pd.DataFrame(csv_rows).to_csv(path, index=False)
    monkeypatch.setattr("occupancy.data.PROJECT_ROOT", tmp_path)

    data = load_data()

    assert data.drop(columns="timestamp").to_dict("list") == csv_rows


def test_load_data_adds_naive_timestamps_in_source_order(tmp_path, csv_rows):
    path = tmp_path / "sample.csv"
    pd.DataFrame(csv_rows).to_csv(path, index=False)

    timestamps = load_data(path)["timestamp"]

    assert timestamps.tolist() == [
        pd.Timestamp("2017-12-23 00:15:23"),
        pd.Timestamp("2017-12-22 10:49:41"),
    ]
    assert timestamps.dt.tz is None


def test_load_data_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Occupancy CSV not found"):
        load_data(tmp_path / "missing.csv")


@pytest.mark.parametrize("column", ["Date", "S5_CO2", "Room_Occupancy_Count"])
def test_load_data_rejects_missing_column(tmp_path, csv_rows, column):
    path = tmp_path / "missing-column.csv"
    del csv_rows[column]
    pd.DataFrame(csv_rows).to_csv(path, index=False)

    with pytest.raises(ValueError, match=f"Missing required columns: {column}"):
        load_data(path)


@pytest.mark.parametrize(
    ("column", "value"), [("Date", "2017/02/30"), ("Time", "24:30:00"), ("Time", "")]
)
def test_load_data_rejects_invalid_timestamp(tmp_path, csv_rows, column, value):
    path = tmp_path / "invalid-timestamp.csv"
    csv_rows[column][1] = value
    pd.DataFrame(csv_rows).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid date or time in CSV data record 2"):
        load_data(path)


def test_sha256_file_uses_original_bytes(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
