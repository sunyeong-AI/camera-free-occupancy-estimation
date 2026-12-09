# Camera-Free Room Occupancy Estimation

## Team

Sunyeong Kim (`sunyeong-AI`) handles setup, data, and baselines. Miora Gaelle Rakotoarivony compares models and sensor sets. Mehmet Ercan handles the app and deployment. Michael Yen handles final evaluation and delivery. The other GitHub usernames are pending. The team chose its own problem.

## Problem and user

Facility managers use room counts to understand space use. Manual counts take staff time. We will test which sensors can estimate occupancy without cameras.

## Decision it supports

Choose the fewest sensor types that meet performance targets. Undercounts can mislead room-use decisions. Sensor types and measurement counts serve as cost proxies.

## Task and target

Predict the manually recorded room count, `Room_Occupancy_Count` (0–3), from current temperature, light, sound, raw CO₂, and PIR readings. Use date and time only for splitting and leakage checks.

## Data

Manually obtain the public CSV from UCI. It has 10,129 rows, 19 columns, no missing values, and no direct personal identifiers. The first row (2017-12-22 10:49:41) records one occupant, S1 temperature 24.94 °C, and CO₂ 390 ppm. [UCI Room Occupancy Estimation, CC BY 4.0](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Success

Use the same fixed chronological split with gaps for all models and sensor sets. Fit on Train and select on Validation. Repeat stochastic runs with seeds 42, 123, and 2026 without cross-validation.

On Validation, require four-class macro F1 ≥ 0.80 and above the always-empty baseline, plus recall ≥ 0.70 per class. Treat small differences as ties. Choose the smallest qualifying set with fewer than five sensor types and a macro F1 drop ≤ 0.02 against the same model with all eligible sensors. Keep all sensors if needed. If no model meets the reliability targets, conclude “not feasible as stated.”

Refit preprocessing and the locked model on Train + Validation, excluding gap rows. Evaluate it once on Test. Require macro F1 ≥ 0.80 and recall ≥ 0.70 for observed classes 0, 2, and 3. Report 1-person recall as N/A and keep all four labels in predictions and the confusion matrix.

## Deployment

Facility managers use Gradio on a free public Hugging Face Space if available, or a documented local run. Each prediction must take under five seconds on a laptop CPU.

## Risks

- Time dependence can remain after gaps, and repeated seeds measure only model variability. Validate on independent sessions.
- Test has no 1-person cases. Collect independent examples to verify four-class reliability.
- Light may reflect a schedule. Compare sets with and without light on Validation.
- CO₂ slope may leak future readings. Use raw CO₂ only.
- One room limits transfer. Validate in other rooms before wider use.

## Out of scope

Cameras, sponsor data, new time-series features, and estimates of installation savings.

## Capstone link

This self-defined project explores a potential camera-free occupancy project for Speer.
