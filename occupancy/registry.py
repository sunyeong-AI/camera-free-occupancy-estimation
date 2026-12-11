"""Store models as numbered versions that are never overwritten."""

import json
import platform
import re
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
CARD_FILE = "MODEL_CARD.md"
VERSION_PATTERN = re.compile(r"v\d{4}")
LIBRARIES = ("numpy", "pandas", "scikit-learn", "joblib", "torch", "gradio")
# Every version must record these facts about how it was made.
REQUIRED_METADATA = (
    "model",
    "model_settings",
    "feature_columns",
    "sensor_groups",
    "labels",
    "metrics",
    "data_sha256",
)


class ModelNotFoundError(FileNotFoundError):
    """The requested model version is not in the registry."""


class IntegrityError(Exception):
    """A model file does not match the hash recorded when it was saved."""


def file_sha256(path: Path) -> str:
    # Read in chunks; hashlib.file_digest needs Python 3.11 and the Space runs 3.10.
    digest = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def list_versions(registry: Path) -> list[str]:
    """Return v0001-style version names in order; other folders are ignored."""
    registry = Path(registry)
    if not registry.is_dir():
        return []
    return sorted(
        path.name
        for path in registry.iterdir()
        if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
    )


def next_version(registry: Path) -> str:
    versions = list_versions(registry)
    return f"v{int(versions[-1][1:]) + 1:04d}" if versions else "v0001"


def save_version(model, metadata: dict, registry: Path) -> Path:
    """Save the model, its metadata and its model card in a new version folder."""
    missing = [key for key in REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError(f"Metadata is missing: {', '.join(missing)}")

    # Imported here so that card.py can import this module's constants.
    from occupancy.card import write_card

    name = next_version(registry)
    folder = Path(registry) / name
    folder.mkdir(parents=True, exist_ok=False)  # never reuse a version folder
    model_path = folder / MODEL_FILE
    with model_path.open("xb") as output:
        joblib.dump(model, output)

    record = {
        "version": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        **metadata,
        "model_sha256": file_sha256(model_path),
        "libraries": library_versions(),
    }
    contents = json.dumps(record, indent=2, allow_nan=False)
    with (folder / METADATA_FILE).open("x", encoding="utf-8", newline="\n") as out:
        out.write(contents + "\n")
    write_card(record, folder)
    return folder


def resolve_version(registry: Path, requested: str | None) -> str:
    """Turn 'latest' or a blank value into the newest version name."""
    versions = list_versions(registry)
    if not versions:
        raise ModelNotFoundError(f"No model versions in {Path(registry).name}")
    if requested is None or not requested.strip() or requested == "latest":
        return versions[-1]
    if requested not in versions:
        raise ModelNotFoundError(
            f"Model version {requested} not found in {Path(registry).name}; "
            f"available: {', '.join(versions)}"
        )
    return requested


def load_version(registry: Path, requested: str | None = "latest"):
    """Return (model, metadata) after checking the model file's hash."""
    name = resolve_version(registry, requested)
    folder = Path(registry) / name
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    model_path = folder / MODEL_FILE
    if not model_path.is_file():
        raise ModelNotFoundError(f"{name} has no {MODEL_FILE}")
    # Check the hash before loading: joblib files are pickles and can run code.
    if file_sha256(model_path) != metadata["model_sha256"]:
        raise IntegrityError(f"{name}/{MODEL_FILE} does not match its recorded hash")
    return joblib.load(model_path), metadata
