# Camera-Free Room Occupancy Estimation

This project studies how facility managers can estimate room occupancy without cameras. The target is a count of 0 to 3 people.

**Research question:** What is the minimum sensor combination for reliable occupancy estimation?

## Team

| Member | Responsibilities |
|---|---|
| Sunyeong Kim (`sunyeong-AI`) | Project setup, data preparation, shared split, and baselines |
| Miora Gaelle Rakotoarivony (`Gaelletheresa`) | Model and sensor comparison, model selection, and final refit |
| Mehmet Ercan (`orcunercan`) | Model registry, Gradio app, and deployment |
| Michael Yen (`n10046793`) | Final test evaluation, report integration, and delivery |

## Demonstration video

[Watch the demonstration video](https://huggingface.co/datasets/ORCUNERCAN/camera-free-occupancy-demo/resolve/main/AIGC5005_Demo.mp4) (10:59, opens without signing in). Every member presents the part they owned, in this order: Sunyeong Kim (problem, data, and baselines), Mehmet Ercan (the app on the public Space and the model registry), Miora Gaelle Rakotoarivony (model and sensor comparison and final model selection), and Michael Yen (final test, error analysis, risks, and capstone plan).

## Setup

From a terminal with Conda available, run:

```sh
git clone https://github.com/sunyeong-AI/camera-free-occupancy-estimation.git
cd camera-free-occupancy-estimation
conda env create --file environment.yml
conda activate camera-free-occupancy-estimation
```

The Conda file installs Python 3.11 and the pinned runtime and development dependencies. To install the dependencies separately in the activated project environment, run `python -m pip install -r requirements-dev.txt`.

## Prepare the data

Download the UCI archive and extract `Occupancy_Estimation.csv`, or use the verified team copy. Place the unchanged file at `data/raw/Occupancy_Estimation.csv` from the repository root. The original CSV is excluded from Git. [UCI Room Occupancy Estimation (CC BY 4.0)](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

Both baseline commands use the same fixed chronological split and sensor definitions. The exact cutoffs are in `configs/base.yaml`. The data card documents the fingerprint, split counts, gaps, and input columns. [Data card](DATA.md)

## Run the baselines

From the repository root with the Conda environment active and the CSV in place, run:

```sh
python -m occupancy.baseline
python -m occupancy.logistic_regression
```

Each command writes a new JSON record under `reports/`. Logistic Regression also saves a new version of the fitted scaler and classifier under `registry/`. Its JSON records the checkpoint path, feature order, and model SHA-256.

| Model | Validation Accuracy | Validation Macro F1 | Recorded run |
|---|---:|---:|---|
| Always-empty | 88.14% | 0.234239 | [28d969a2a0ad435e8d43009747fb5906](reports/always_empty/28d969a2a0ad435e8d43009747fb5906.json) |
| Logistic Regression | 98.91% | 0.921379 | [0d7a21589f1446e186e7b387052a2a3b](reports/logistic_regression/0d7a21589f1446e186e7b387052a2a3b.json) |

Logistic Regression improved Macro F1 on the same 6,593 Validation rows. The saved model is for the checkpoint app. Per-class results and interpretation are in the technical report. [Checkpoint Pipeline](registry/logistic-regression-b99d12e7e67543d2980afba48c2b9242/model.joblib) · [Technical report](REPORT.md#baseline-and-final-results)

## Compare models and sensors

With the CSV in place, run these commands from the repository root:

```sh
python -m occupancy.compare
python -m occupancy.sensors
python -m occupancy.light_check
python -m occupancy.train --model logistic_regression --sensors light --seed 42
```

The first three commands save individual Validation records and a new summary CSV under `reports/`. The sensor comparison uses the matching Always-empty record from the baseline command. The training command saves its run record and a new version with metadata and a model card under `registry/candidates/`.

## Final test

The locked model is `v0002`, Logistic Regression on the four light readings only, refit on Train plus Validation. It was scored once on the January test set of 2,045 rows. The test set has no one-person rows, so recall for 1 person is N/A.

| Model | Test Accuracy | Test Macro F1 | Recall 0 | Recall 1 | Recall 2 | Recall 3 | Record |
|---|---:|---:|---:|---:|---:|---:|---|
| Locked final model (v0002, light only) | 88.26% | 0.547829 | 1.000000 | N/A | 0.408602 | 0.079602 | [Final test run](reports/final.json) |

Verdict: feasible with conditions. Light alone does not meet the study's success bar on new January data. The ten worst errors are listed in [reports/error_analysis.csv](reports/error_analysis.csv). Full results, the confusion matrix, and the error analysis are in the [technical report](REPORT.md#baseline-and-final-results).

The saved result came from this command, with the CSV in place:

```sh
python -m occupancy.evaluate --model-version v0002 --confirm-final-test
```

It refuses to overwrite `reports/final.json`, so the one-time test cannot be re-run by accident.

## Run the app

**Public Space (no installation):** [ORCUNERCAN/camera-free-occupancy](https://huggingface.co/spaces/ORCUNERCAN/camera-free-occupancy)

To run it on a laptop, from the repository root with the Conda environment active:

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python app.py
```

Then open http://127.0.0.1:7860. The CSV is not needed to serve predictions. `v0002` is the shipped model: Logistic Regression on the four light readings, refit on Train + Validation. `v0001` is the all-sensor checkpoint. If `MODEL_VERSION` is not set, the app serves the newest version. Numbered app versions and new candidate versions under `registry/candidates/` include `metadata.json` and `MODEL_CARD.md`.

To reproduce the locked refit in one command, with the CSV and its matching Validation record in place:

```sh
python -m occupancy.refit --model logistic_regression --sensors light --seed 42
```

This saves a new refit record and a new numbered Registry version with metadata and a model card. The local command above pins `v0002`. Publishing is a separate deployment step:

```sh
python -m occupancy.publish_space
```

The publish command uploads the version named in `app.space_version` in `configs/base.yaml`. Publishing needs `hf auth login` on your own computer; never put a token in code. Deployment details, evidence and limits: [Deployment section](reports/member3_section.md) · [App check](reports/app_check.txt)

## Project layout

```text
SCOPE.md                  Research scope and success criteria
DATA.md                   Data source, quality, and fixed split
REPORT.md                 Technical report
configs/base.yaml         Shared paths, seeds, split, features, and metrics
app.py                    Gradio app that serves one registry version
occupancy/                Shared data, configuration, features, models, registry and app logic
reports/                  Validation run records, report sections and app check
registry/                 Saved models; v0001, v0002, ... have metadata and a model card
space/                    README and requirements for the Hugging Face Space
tests/                    Data, configuration, model, registry and app checks
```

## Development checks

Run these commands from the repository root with the Conda environment active. The tests use small fixtures and run without the original CSV.

```sh
python -m ruff format --check .
python -m ruff check .
python -m pytest
```
