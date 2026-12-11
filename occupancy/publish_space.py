"""Upload the app and the shipped model version to the public Hugging Face Space.

Sign in once on your own computer with `hf auth login`. Never put a token in code.

python -m occupancy.publish_space
"""

from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT

# Only what the app needs: no training code, data or reports.
APP_FILES = [
    "app.py",
    "configs/base.yaml",
    "occupancy/__init__.py",
    "occupancy/config.py",
    "occupancy/registry.py",
    "occupancy/card.py",
    "occupancy/predictor.py",
]
# Space-only files: (file in this repository, path in the Space)
SPACE_FILES = [
    ("space/README.md", "README.md"),
    ("space/requirements.txt", "requirements.txt"),
]


def space_files(config: dict) -> list[tuple[Path, str]]:
    """List (local path, path in the Space) for every file to upload."""
    version = config["app"]["space_version"]
    model_folder = Path(config["paths"]["registry"]) / version
    files = [(PROJECT_ROOT / name, name) for name in APP_FILES]
    files += [(PROJECT_ROOT / local, remote) for local, remote in SPACE_FILES]
    for path in sorted((PROJECT_ROOT / model_folder).iterdir()):
        files.append((path, (model_folder / path.name).as_posix()))
    missing = [str(local) for local, _ in files if not local.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files for the Space: {missing}")
    return files


def publish(api: HfApi, config: dict) -> str:
    space_id = config["app"]["space_id"]
    version = config["app"]["space_version"]
    operations = [
        CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local))
        for local, remote in space_files(config)
    ]
    api.create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=operations,
        commit_message=f"Deploy model version {version}",
    )
    # The Space serves the version named here, like MODEL_VERSION on a laptop.
    api.add_space_variable(space_id, "MODEL_VERSION", version)
    return f"https://huggingface.co/spaces/{space_id}"


if __name__ == "__main__":
    print(f"Published {publish(HfApi(), load_config())}")
