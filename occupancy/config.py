"""Load and validate the shared project settings."""

from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read YAML settings and return them with the original value types."""
    path = Path(path)
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read config {path}: {error}") from error

    if not isinstance(config, dict):
        raise ValueError("Config must contain a YAML mapping.")
    try:
        _validate(config)
    except KeyError as error:
        raise ValueError(f"Missing required setting: {error.args[0]}") from error
    return config


def _validate(config: dict) -> None:
    for name in (
        "random",
        "paths",
        "split",
        "target",
        "features",
        "evaluation",
        "training",
        "models",
    ):
        if not isinstance(config[name], dict) or not config[name]:
            raise ValueError(f"{name} must be a non-empty mapping.")

    for name in ("raw_data", "registry", "reports"):
        value = config["paths"][name]
        if (
            not isinstance(value, str)
            or not value.strip()
            or PureWindowsPath(value).anchor
            or ".." in PureWindowsPath(value).parts
        ):
            raise ValueError(f"paths.{name} must be a project-relative path.")

    random = config["random"]
    repeats = random["repeat_seeds"]
    if (
        type(random["seed"]) is not int
        or not isinstance(repeats, list)
        or len(repeats) != 3
        or any(type(seed) is not int for seed in repeats)
        or len(set(repeats)) != 3
    ):
        raise ValueError("Use an integer seed and three distinct integer repeat seeds.")

    _validate_split(config["split"])
    _validate_labels(config["target"]["labels"], config["evaluation"])

    required_settings = (
        ("training", "cross_validation", False),
        ("training", "report_repeat_mean_and_variability", True),
        ("training", "fit_splits", ["train"]),
        ("training", "final_refit_splits", ["train", "validation"]),
        ("evaluation", "selection_split", "validation"),
        ("evaluation", "final_test_runs", 1),
    )
    for section, key, expected in required_settings:
        value = config[section][key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"{section}.{key} must be {expected!r}.")


def _validate_split(split: dict) -> None:
    if split["method"] != "time_ordered_blocked" or split["shuffle"] is not False:
        raise ValueError("Use a time-ordered blocked split without shuffle.")
    gap = split["gap_minutes"]
    if type(gap) is not int or gap < 15:
        raise ValueError("split.gap_minutes must be an integer of at least 15.")

    boundaries = []
    for block in ("train", "validation", "test"):
        for edge in ("start", "end"):
            key = f"{block}_{edge}"
            try:
                stamp = datetime.fromisoformat(split[key])
            except (TypeError, ValueError) as error:
                raise ValueError(f"split.{key} must be a valid timestamp.") from error
            if stamp.tzinfo is not None:
                raise ValueError(f"split.{key} must use the local CSV clock.")
            boundaries.append(stamp)

    if any(
        left >= right
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        raise ValueError("Split boundaries must be in chronological order.")
    for end, start in zip(boundaries[1:-1:2], boundaries[2::2], strict=True):
        if (start - end) // timedelta(minutes=1) < gap:
            raise ValueError("Split boundaries must leave the minimum gap.")


def _validate_labels(labels: list, evaluation: dict) -> None:
    if labels != [0, 1, 2, 3] or any(type(label) is not int for label in labels):
        raise ValueError("target.labels must be [0, 1, 2, 3].")
    test = evaluation["test"]
    if not isinstance(test, dict):
        raise ValueError("evaluation.test must be a mapping.")

    validation = evaluation["validation_labels"]
    matrix = test["confusion_matrix_labels"]
    supported = test["metric_labels"]
    unavailable = test["unavailable_recall_labels"]
    for group in (validation, matrix, supported, unavailable):
        if not isinstance(group, list) or any(
            type(label) is not int for label in group
        ):
            raise ValueError("Evaluation labels must be lists of integers.")
    if validation != labels or matrix != labels:
        raise ValueError("Validation and confusion matrix must use all target labels.")
    if not supported or sorted(supported + unavailable) != labels:
        raise ValueError(
            "Test metric and unavailable recall labels must partition target labels."
        )
