import json

import pytest

from occupancy.card import REQUIRED_HEADINGS, model_card
from occupancy.registry import (
    IntegrityError,
    ModelNotFoundError,
    load_version,
    save_version,
)


@pytest.fixture
def registry(tmp_path, small_model, metadata):
    model, _, _ = small_model
    save_version(model, metadata, tmp_path)
    save_version(model, metadata, tmp_path)
    return tmp_path


def test_saves_never_overwrite_and_load_by_name_or_latest(registry):
    assert sorted(p.name for p in registry.iterdir()) == ["v0001", "v0002"]
    first = json.loads((registry / "v0001" / "metadata.json").read_text())
    assert first["version"] == "v0001"
    for key in ("model_sha256", "libraries", "data_sha256", "metrics"):
        assert key in first
    assert load_version(registry, "v0001")[1]["version"] == "v0001"
    assert load_version(registry, "latest")[1]["version"] == "v0002"
    assert load_version(registry, "")[1]["version"] == "v0002"


def test_damaged_model_file_is_refused(registry):
    load_version(registry, "v0002")  # loads while untouched
    with (registry / "v0002" / "model.joblib").open("ab") as model_file:
        model_file.write(b"x")
    with pytest.raises(IntegrityError, match="does not match"):
        load_version(registry, "v0002")


@pytest.mark.parametrize("requested", ["v9999", "v0003"])
def test_missing_version_names_the_available_ones(registry, requested):
    with pytest.raises(ModelNotFoundError, match=r"not found.*v0001, v0002"):
        load_version(registry, requested)


def test_empty_registry_gives_a_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="No model versions"):
        load_version(tmp_path / "registry")


def test_model_card_has_headings_baseline_and_test_note(registry):
    _, metadata = load_version(registry)
    card = model_card(metadata)
    for heading in REQUIRED_HEADINGS:
        assert f"## {heading}" in card
    assert "Always-empty baseline" in card
    assert "have not been scored" in card  # no Test score yet
