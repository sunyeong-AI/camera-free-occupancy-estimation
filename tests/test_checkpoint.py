import json

import pytest

from occupancy.checkpoint import latest_record


def _write(folder, name, columns, created):
    record = {"feature_columns": columns, "created_at_utc": created, "run_id": name}
    (folder / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def test_latest_record_matches_the_input_columns(tmp_path):
    _write(tmp_path, "all_old", ["S1_Light", "S5_CO2"], "2026-12-01T00:00:00")
    _write(tmp_path, "light", ["S1_Light"], "2026-12-03T00:00:00")
    _write(tmp_path, "all_new", ["S1_Light", "S5_CO2"], "2026-12-02T00:00:00")
    assert latest_record(tmp_path)["run_id"] == "light"
    assert latest_record(tmp_path, ["S1_Light", "S5_CO2"])["run_id"] == "all_new"


def test_no_matching_record_gives_a_clear_error(tmp_path):
    _write(tmp_path, "light", ["S1_Light"], "2026-12-03T00:00:00")
    with pytest.raises(FileNotFoundError, match="No matching run records"):
        latest_record(tmp_path, ["S5_CO2"])
