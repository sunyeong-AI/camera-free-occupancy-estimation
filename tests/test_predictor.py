import pytest

from occupancy.predictor import InputError, load_predictor
from occupancy.registry import save_version


@pytest.fixture
def predictor(tmp_path, small_model, metadata):
    model, _, config = small_model
    save_version(model, metadata, tmp_path)
    environ = {"MODEL_ROOT": str(tmp_path), "MODEL_VERSION": "v0001"}
    return load_predictor(environ, config), config["app"]["example_input"]


def test_good_input_gives_a_count_and_probabilities(predictor):
    model, example = predictor
    result = model.predict(example)
    assert result["count"] in (0, 1, 2, 3)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["within_time_limit"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"S1_Temp": None}, "Please enter a value for S1_Temp"),
        ({"S1_Temp": ""}, "Please enter a value for S1_Temp"),
        ({"S5_CO2": "high"}, "S5_CO2 must be a number"),
        ({"S1_Temp": 80}, "S1_Temp must be between 0 and 50"),
        ({"S2_Light": -1}, "S2_Light must be between 0 and 2000"),
        ({"S6_PIR": 0.5}, "S6_PIR is a motion flag and must be 0 or 1"),
        ({"S3_Sound": float("nan")}, "S3_Sound must be a finite number"),
    ],
)
def test_bad_input_gives_a_clear_message(predictor, change, message):
    model, example = predictor
    with pytest.raises(InputError, match=message):
        model.predict({**example, **change})


def test_missing_model_version_is_reported(tmp_path, small_model):
    _, _, config = small_model
    environ = {"MODEL_ROOT": str(tmp_path), "MODEL_VERSION": "v0001"}
    with pytest.raises(FileNotFoundError, match="No model versions"):
        load_predictor(environ, config)
