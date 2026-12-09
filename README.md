# Camera-Free Room Occupancy Estimation

This project studies how facility managers can estimate room occupancy without cameras. It predicts a count of 0 to 3 people using temperature, light, sound, raw CO₂, and passive infrared (PIR) readings.

**Research question:** What is the minimum sensor combination for reliable occupancy estimation?

## Team

| Member | Responsibilities |
|---|---|
| Sunyeong Kim (`sunyeong-AI`) | Project setup, data preparation, shared split, and baselines |
| Miora Gaelle Rakotoarivony | Model and sensor comparison, model selection, and final refit |
| Mehmet Ercan | Model registry, Gradio app, and deployment |
| Michael Yen | Final test evaluation, report integration, and delivery |

Step 0 provides the project environment, shared configuration loader, and configuration tests.

## Setup

These instructions apply to a checkout that contains the Step 0 files. From a terminal with Conda available, run:

```sh
git clone https://github.com/sunyeong-AI/camera-free-occupancy-estimation.git
cd camera-free-occupancy-estimation
conda env create --file environment.yml
conda activate camera-free-occupancy-estimation
```

The environment uses Python 3.11 and installs the pinned runtime and development packages, including Ruff and pytest. To install the same dependencies separately in the activated project environment, run:

```sh
python -m pip install -r requirements-dev.txt
```

## Prepare the data

Download the Room Occupancy Estimation archive and extract `Occupancy_Estimation.csv`, or use the original CSV shared with the team. From the repository root, create `data/raw/` and place the unchanged file at `data/raw/Occupancy_Estimation.csv`. The source is the [UCI Room Occupancy Estimation dataset (CC BY 4.0)](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation).

The original CSV is excluded from Git and is not uploaded to GitHub. The current configuration tests run without the CSV.

## Project layout

```text
SCOPE.md                  Research scope and success criteria
environment.yml           Conda environment
requirements.txt          Runtime dependencies
requirements-dev.txt      Runtime and development dependencies
pyproject.toml            Ruff and pytest settings
configs/base.yaml         Shared paths, seeds, split, features, and metrics
occupancy/config.py       Loads and validates the shared YAML
tests/test_config.py      Tests configuration loading and validation
```

## Data split and leakage prevention

All models and sensor sets use the same time-ordered blocks. Start times are inclusive and end times are exclusive. Times use the CSV clock.

| Block | Start | End | Rows |
|---|---|---|---:|
| Train | 2017-12-22 00:00 | 2017-12-23 00:00 | 1,462 |
| Validation | 2017-12-23 00:15 | 2017-12-27 00:00 | 6,593 |
| Test | 2018-01-10 00:00 | 2018-01-12 00:00 | 2,045 |

The first 15 minutes of December 23 exclude 29 rows. The January recording break provides the second gap. The cutoffs already include the gaps. Time dependence can remain across boundaries, and the data come from one room.

Use `Date` and `Time` only for splitting and leakage checks. Exclude `S5_CO2_Slope` because its calculation may use future readings. Use no random split, shuffle, or cross-validation. Seeds 42, 123, and 2026 affect model runs while split membership stays fixed.

During model selection, fit preprocessing and models on Train and use Validation for model, hyperparameter, seed, and sensor selection. After selection, refit on Train plus Validation with gap rows excluded. Evaluate the locked model once on Test. Test has actual counts of 0, 2, and 3, so recall for count 1 is N/A. Predictions and the confusion matrix still use all four labels.

## Development checks

Run these commands from the repository root with the Conda environment activated:

```sh
python -m ruff format --check .
python -m ruff check .
python -m pytest
```
