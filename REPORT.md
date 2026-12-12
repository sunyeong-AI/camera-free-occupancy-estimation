# Camera-Free Room Occupancy Estimation: technical report

## Summary

Can cheap environmental sensors count the people in a room without cameras, and what is the smallest sensor set that still works? On December validation data, Logistic Regression on light alone met every target (Macro F1 0.999), but scored once on unseen January data it reached Macro F1 0.548 and missed most occupied rows, calling 184 of 201 three-person rows empty. The verdict is feasible with conditions: counting without cameras needs more than light alone, or training across more days and lighting, tested in the rooms where it will run.

## Problem and capstone link

Facility managers need room counts to understand space use. Manual counts take staff time, and cameras raise privacy concerns. This study asks which sensor types can estimate 0 to 3 occupants without cameras. Sensor and measurement counts serve as cost proxies for installation decisions; no purchase or installation cost data was available, so no savings are claimed. The project explores a possible Speer capstone. [Project scope](SCOPE.md)

## Data availability and quality

The data is the public UCI Room Occupancy Estimation dataset: 10,129 rows of temperature, light, sound, CO2, and PIR readings taken every 30 seconds in one 6 m by 4.6 m room, with the occupant count (0 to 3) noted manually. We downloaded the CSV from the UCI Machine Learning Repository (DOI `10.24432/C5P605`) under a Creative Commons Attribution 4.0 International licence (CC BY 4.0), verified our copy against the original by SHA-256, and kept the unchanged file at `data/raw/Occupancy_Estimation.csv`, outside Git. [Data card](DATA.md)

There are no missing values or duplicates. Empty rooms account for 81.23% of rows, so accuracy flatters every model. The source describes four collection days, but the CSV spans seven dates and crosses midnight. Labels were recorded by hand and several sensors needed manual calibration, so label and sensor error are possible. The study covers one controlled room without active HVAC, which limits generalization. There are no direct personal identifiers, but a sound sensor in a real deployment would still need privacy care. We could not get a lighting schedule, switch states, or data from other rooms, so we cannot confirm why light readings change.

## Approach and why

The fixed chronological split keeps an earlier continuous 1-person label run within Train and uses January's recording break to separate Test. Train is 1,462 rows (22 Dec), Validation 6,593 rows (23 to 26 Dec), and Test 2,045 January rows, with gaps that reduce temporal dependence. Nearby observations may still be related. [Split boundaries and counts](DATA.md#fixed-chronological-split)

Inputs are the 15 current sensor readings. Date and time stay out of the inputs and are used only for ordering and splitting. CO2 slope is excluded because the source does not confirm whether its calculation uses only past readings; the project uses raw CO2. Light readings above zero in empty rooms may reflect daylight or schedules, and the dataset cannot identify the source. [Inputs and light analysis](DATA.md#prediction-inputs-and-leakage-controls)

We compared an always-empty baseline, Logistic Regression and Random Forest (scikit-learn), and a small PyTorch network (two hidden layers, 32 and 16 units), because the brief requires a trivial baseline, a simple model, and a framework model. Settings were fixed in `configs/base.yaml` before training. The full-sensor model comparison used three seeds (42, 123, 2026); the sensor-combination comparison used Logistic Regression once per combination with seed 42. Validation guided selection, the locked model was refit on Train plus Validation without gap rows, and Test was reserved for one final evaluation. [Evaluation rules](SCOPE.md#success)

## Baseline and final results

All models below were scored on the same 6,593 Validation rows with all five sensor groups. The value after ± is the standard deviation across the three seeds; Logistic Regression and Always-empty use no randomness, so their runs are identical.

| Model | Macro F1 | Recall, 2 people | Meets validation targets? |
|---|---:|---:|---|
| Always-empty | 0.234 | 0.000 | No |
| Logistic Regression | 0.921 ± 0.000 | 0.822 ± 0.000 | Yes |
| Random Forest | 0.888 ± 0.018 | 0.658 ± 0.004 | No (2-person recall below 0.70) |
| PyTorch network | 0.760 ± 0.036 | 0.624 ± 0.028 | No (Macro F1 and 2-person recall below target) |

Validation targets were Macro F1 at least 0.80 and above the always-empty baseline, recall at least 0.70 for every count, fewer than five sensor types, and a Macro F1 drop of at most 0.02 against the same model with all sensors. Always-empty accuracy was 88.14% despite missing all 782 occupied rows, which is why Macro F1 and per-count recall decide. Recall for 0, 1, and 3 people was at least 0.94 for every model; two-person recall was the hardest class. Only Logistic Regression met every target, so it was used for the sensor comparison. Records: [model comparison](reports/model_comparison.csv), [baseline runs](reports/always_empty/), [validation run](reports/logistic_regression/0d7a21589f1446e186e7b387052a2a3b.json).

All 31 non-empty combinations of the five sensor groups were then scored once each with Logistic Regression, seed 42. Twelve combinations met every validation criterion, and all twelve include light. Light alone reached Macro F1 0.999 with two-person recall 0.997, higher than all five groups together (0.921). Light, light plus CO2, light plus PIR, and light plus sound tied within 0.001, so the smallest qualifying set, light alone, was locked. Sets without light did not qualify; the best, sound plus CO2 plus PIR, reached Macro F1 0.706. December 23 was the only Validation day with people present, and on that day light alone scored 0.999 accuracy against 0.974 for all sensors. The evidence that light separates the counts therefore rests on one day, directly after the single training day, and light may partly reflect time of day or a lighting schedule. [Sensor combinations](reports/sensor_combinations.csv), [light check by day](reports/light_check_by_day.csv)

### Final test result (locked model, one-time test)

The locked model is v0002, Logistic Regression on the four light readings only, refit on Train plus Validation (8,055 rows). It was scored once on the January test set of 2,045 rows, with no retuning after the result. The final test criteria apply to the observed classes (0, 2, and 3): Macro F1 at least 0.80 and recall at least 0.70 for each class. The other sensor selection criteria apply only to validation. The test set has no one-person rows, so recall for 1 person is N/A and four-class reliability remains unverified.

| Model | Accuracy | Macro F1 | Recall 0 | Recall 1 | Recall 2 | Recall 3 | Record |
|---|---:|---:|---:|---:|---:|---:|---|
| Locked final model (v0002, Logistic Regression, light only) | 88.26% | 0.547829 | 1.000000 | N/A | 0.408602 | 0.079602 | [Final test run](reports/final.json) |

Verdict: feasible with conditions. The locked model does not meet the final test criteria. Accuracy looks high only because most test rows are empty rooms (1,751 of 2,045); Macro F1 weighs each count equally, so it shows the real picture.

Confusion matrix, rows are actual counts and columns are predicted counts:

| Actual \ Predicted | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 1751 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 38 | 55 |
| 3 | 184 | 0 | 1 | 16 |

### Error analysis

1. All ten worst errors are one burst: January 10, 2018, 3:25 to 3:30 p.m., three people in the room, predicted 0, error 3 each time. Light was low in that burst, about 108 to 115 in total across the four sensors, while occupied rooms on December 23 had 170 to 594. The pattern suggests the model reads a dim occupied room as empty. A later test across more days and lighting states would check this. [Ten worst errors](reports/error_analysis.csv)
2. The misses go one way for full rooms. The model never called an empty room occupied (0 false alarms in 1,751 empty rows), but it called 184 of 201 three-person rows empty, and 55 of 93 two-person rows were predicted as 3. Predictions on the test set bunch at 0 and 3 and rarely land on 2 (39 times in 2,045 rows). A count system that says "empty" when three people are present is the failure that matters most for real use.

## Deployment

The app is a Gradio page. Anyone can try it on the public Hugging Face Space, with no installation: https://huggingface.co/spaces/ORCUNERCAN/camera-free-occupancy

To run it locally, from the repository root after the README setup steps, with the Conda environment active:

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python app.py
```

Then open http://127.0.0.1:7860. The training CSV is not needed to serve predictions. The app shows one number box for each input the served model was trained on, returns the estimated count with the probability of each count, and times every prediction. A prediction took 0.006 seconds on the Space, well inside the 5 second limit, and each answer states whether it landed within the limit. Unclear input is refused with a short message instead of an error page; for example, a light value of -5 is rejected with the valid range named. Evidence is in `reports/app_check.txt`, with screenshots in `reports/app_screens/`.

Models live in `registry/` as numbered versions that are never overwritten, each with metadata and a model card written by code. Version v0001 is the all-sensor checkpoint, kept for comparison. Version v0002, the locked light-only refit, is the version that ships, on the Space and locally. Changing the served version needs no code change.

A sponsor hosting this would need: a machine with Python 3.10 or newer and the pinned packages in `space/requirements.txt` (CPU only, no PyTorch for the app, model files a few kilobytes); the `registry/` folder with the shipped version and the `MODEL_VERSION` setting; access control, since a public Space and the local page have no login, so it should run behind the sponsor's own network or sign-in, or as a private Space; a live connection to the room's sensors, since today a person types the readings in; and a check against their own rooms first, because the model was trained on one room over a few days.

## Technical risks that remain

| Risk | Evidence | Likelihood | Impact | First three weeks |
|---|---|---|---|---|
| Light tracks a schedule, not people | Light alone fell from Macro F1 0.999 on Validation to 0.548 on the January test; the worst errors are a dim occupied room read as empty | High | High: false "empty" is the costly error | Collect data across varied lighting and times; compare light-only against light plus CO2 or PIR on a later held-out period |
| One room does not transfer | All data come from one 6 m by 4.6 m room with no HVAC running | High | High: counts may fail in real rooms | Instrument at least two more rooms; test the locked model there before any wider claim |
| Thin occupied data | One occupied Validation day; no one-person rows in Test, so that count is unverified | Certain | Medium: four-class reliability unknown | Record sessions with 1, 2, and 3 people on several days; report recall per count |
| Accuracy flatters the model | Always-empty scores 88.14% accuracy with Macro F1 0.234 | Certain | Medium: wrong model chosen on accuracy alone | Keep Macro F1 and per-count recall as the decision metrics in every report |
| Manual labels and calibration | Counts noted by hand; CO2, sound, and PIR sensors needed manual calibration | Medium | Medium: label and sensor error cap performance | Use a second counter for spot checks; log calibration dates with the data |
| Privacy and access | Sound sensor present; public Space and local page have no login | Medium | Medium: sponsor data or room use could leak | Keep sound to loudness only; host behind sponsor sign-in or a private Space |

## Plan for the capstone

Speer Technologies has agreed to be the industry partner, with Keegan Poulton as supervisor contact. On December 8, 2026, Speer proposed an AI-powered project scoping assistant for its Business Development team, flagging that sensitive client information is involved. The team is judging whether that proposal fits its capabilities and the capstone objectives before committing, and the capstone form for the program coordinator still has to be completed once the scope is settled.

Next steps, whichever scope is chosen: confirm the problem and success bar with the sponsor in writing; collect data in the real setting across several days, times, and lighting states, including one-person cases; keep a later period untouched for one final test; and ship a prototype people can try, with the same honest error analysis used here. Data to ask for: room layouts and sensor placement options, several weeks of readings with hand-checked counts, lighting schedules, and the sponsor's rules for hosting and access control.

What would change the verdict: if a model with light plus a backup sensor, or light alone trained across varied lighting, holds Macro F1 at least 0.80 with recall at least 0.70 for each observed count on a later held-out period in real rooms, the verdict becomes feasible. If backup sensors collapse the same way light did, the verdict becomes not feasible as stated, and the project should change the sensing approach rather than tune harder.

## Team and sources

Sunyeong Kim prepared the shared data and split code, baselines, and the data and approach sections. Gaelle Rakotoarivony compared the models and sensor combinations, locked the final choice, and refit the model. Mehmet Orcun Ercan built the model registry, the Gradio app, and the deployment, including the public Space. Michael Yen ran the final test evaluation, wrote the error analysis, and integrated the report.

AI assistance: Sunyeong used ChatGPT (Codex) for drafting, code review, and verification. Gaelle used Claude to assist with checking and debugging her model and sensor-comparison code and tests, and a first draft of her section; she ran the commands personally and checked the results against the files in `reports/`. Orcun used Claude to help write and check the registry, app, deployment code, and tests, and a first draft of his section; he created the files himself, ran every command, and checked the results. Michael used Muse to help with the final evaluation code, the error analysis, and integrating this report; he ran the final test himself on his laptop and checked the results against `reports/final.json`.

Dataset: Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., and Garg, V. "Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes." IEEE Globecom Workshops, 2018. Data via the UCI Machine Learning Repository, Room Occupancy Estimation, CC BY 4.0. [Dataset citation and licence](DATA.md#source-and-licence)
