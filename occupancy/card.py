"""Write each version's model card from its saved metadata."""

from pathlib import Path

from occupancy.registry import CARD_FILE

REQUIRED_HEADINGS = ("Intended use", "Model", "Data", "Results", "Limits")

# Judgement a person has to write; the numbers below come from the metadata.
INTENDED_USE = (
    "A feasibility prototype for facility managers. It estimates how many people "
    "(0 to 3) are in the one monitored room from current sensor readings, without "
    "cameras, to support room-use decisions. It is not meant for safety decisions, "
    "access control or monitoring individual people."
)
LIMITS = (
    "Trained and checked on one room during a few days in December 2017 and January "
    "2018; transfer to other rooms or seasons is untested.",
    "Readings are time-dependent. The split leaves 15-minute gaps, but nearby "
    "readings can still look alike.",
    "The Test block has no one-person cases, so one-person recall cannot be "
    "confirmed on Test.",
    "Light may follow a lighting schedule rather than the people in the room.",
    "Readings outside the training data's ranges, or sensors placed differently, "
    "have not been tested.",
)


def _results_table(metadata: dict) -> str:
    labels = [str(label) for label in metadata["labels"]]
    columns = [("Model (Validation)", metadata["metrics"])]
    if metadata.get("baseline_metrics"):
        columns.insert(0, ("Always-empty baseline", metadata["baseline_metrics"]))
    if metadata.get("test_metrics"):
        columns.append(("Model (Test, scored once)", metadata["test_metrics"]))

    def cell(metrics: dict, key: str, label: str | None = None) -> str:
        value = metrics.get(key)
        if label is not None:
            value = (value or {}).get(label)
        return "N/A" if value is None else f"{value:.3f}"

    rows = ["| Measure | " + " | ".join(name for name, _ in columns) + " |"]
    rows.append("|---|" + "---:|" * len(columns))
    rows.append(
        "| Macro F1 | " + " | ".join(cell(m, "macro_f1") for _, m in columns) + " |"
    )
    for label in labels:
        rows.append(
            f"| Recall, count {label} | "
            + " | ".join(cell(m, "recall_per_class", label) for _, m in columns)
            + " |"
        )
    return "\n".join(rows)


def model_card(metadata: dict) -> str:
    settings = ", ".join(
        f"{key}={value}" for key, value in metadata["model_settings"].items()
    )
    libraries = metadata.get("libraries", {})
    if metadata.get("test_metrics"):
        test_note = (
            "The Test rows were scored once, after the model was locked on Validation."
        )
    else:
        test_note = (
            "The Test rows have not been scored for this version. Only the locked "
            "final model is scored on Test, once."
        )
    if metadata.get("stage") == "final_refit":
        test_note += (
            " The Validation scores come from the same settings fitted on the Train "
            "rows only; this version was then refit on Train + Validation."
        )
    limits = "\n".join(f"- {line}" for line in LIMITS)
    return f"""# Model card: {metadata["model"]} {metadata["version"]}

## Intended use

{INTENDED_USE}

## Model

{metadata["model"]} ({settings}). Sensor groups: \
{", ".join(metadata["sensor_groups"])} ({len(metadata["feature_columns"])} input \
columns). Saved {metadata["created_at_utc"]} with Python \
{libraries.get("python", "unknown")} and scikit-learn \
{libraries.get("scikit-learn", "unknown")}.

## Data

UCI Room Occupancy Estimation (CC BY 4.0), one room, labels 0 to 3 occupants. \
Fixed chronological split with 15-minute gaps; see DATA.md. Data fingerprint \
(SHA-256) `{metadata["data_sha256"]}`.

## Results

{test_note}

{_results_table(metadata)}

## Limits

{limits}
"""


def write_card(metadata: dict, folder: Path) -> Path:
    path = Path(folder) / CARD_FILE
    path.write_text(model_card(metadata), encoding="utf-8", newline="\n")
    return path
