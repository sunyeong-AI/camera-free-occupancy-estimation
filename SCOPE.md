# Camera-Free Room Occupancy Estimation

## Team

Sunyeong (`sunyeong-AI`) handles setup, data, and baselines. Member 2 compares models and sensor sets. Member 3 handles the app and deployment. Member 4 handles final evaluation and delivery. Remaining names and GitHub usernames are pending. The team chose its own problem.

## Problem and user

Facility managers use room counts to understand space use. Manual counts take staff time. We will test which sensors can estimate occupancy without cameras.

## Decision it supports

Choose the fewest sensor types that meet performance targets. Undercounts can mislead room-use decisions. Sensor types and measurement counts serve as cost proxies.

## Task and target

Predict the manually recorded room count, `Room_Occupancy_Count` (0–3), from current temperature, light, sound, raw CO₂, and PIR readings. Use date and time only for splitting and leakage checks.

## Data

The public CSV has 10,129 rows, 19 columns, no missing values, and no direct personal identifiers. The first row records one occupant on 2017-12-22 at 10:49:41, with S1 temperature 24.94 °C and CO₂ 390 ppm. Obtain the CSV from UCI. [UCI Room Occupancy Estimation, CC BY 4.0](https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation)

## Success

Use one time-ordered split for every model and sensor set. Train before 2017-12-22 15:45 (518 rows), validate from 2017-12-22 16:00 to before 2017-12-23 15:00 (2,653), and test from 2017-12-23 15:15 onward (6,900). Both 15-minute gaps together exclude 58 rows. Each split contains all four classes.

On validation, require macro F1 ≥ 0.80 and above the always-empty baseline, and recall ≥ 0.70 for every class. Treat small score differences as ties. Choose the smallest qualifying set with fewer than five sensor types and a macro F1 drop ≤ 0.02 versus the same model with all eligible sensors. If only the full sensor set qualifies, retain it. If no model meets the reliability targets, conclude “not feasible as stated.” Refit the selected model and sensor set on train plus validation. Member 4 evaluates it once on test.

## Deployment

Facility managers use Gradio on a free public Hugging Face Space if available, or a documented local run. Each prediction must take under five seconds on a laptop CPU.

## Risks

- Initial training uses 518 rows (5.11%), all from part of day one. Document this in README.md and REPORT.md. Collect more labelled sessions before broader use.
- Light may reflect a schedule. Compare sensor sets with and without light on validation.
- CO₂ slope may leak future readings. Exclude it and use raw CO₂ only.
- A single room limits transfer. Validate in other rooms before wider deployment.

## Out of scope

Cameras, sponsor data, new time-series features, and estimates of installation savings.

## Capstone link

This self-defined project explores a potential camera-free occupancy project for Speer.
