# Camera-Free Room Occupancy Estimation: technical report

## Summary

Can cheap environmental sensors count the people in a room, without cameras? Using the public UCI Room Occupancy Estimation data (10,129 rows, one room, counts of 0 to 3), we tested every combination of the five sensor types and locked the smallest set that met our success bar on December validation data: Logistic Regression on light alone. Scored once on unseen January data, that locked model reached 88.26% accuracy but a Macro F1 of only 0.548, missing most occupied rows. Our verdict is feasible with conditions: counting without cameras looks workable, but light alone does not carry to a new month. A reliable system needs more than one sensor type, or training across more days and lighting, tested in the rooms where it will run.

## Problem and capstone link

Facility managers need room counts to understand space use. This study asks which sensor types can estimate 0 to 3 occupants without cameras. Sensor and measurement counts serve as cost proxies for installation decisions. The project explores a possible Speer capstone. [Project scope](SCOPE.md)

## Data availability and quality

The public UCI CSV has 10,129 rows with manually recorded counts. We verified the shared copy against the original using SHA-256 and found no missing values or duplicates. Empty rooms account for 81.23% of rows. The source describes four collection days, but the CSV spans seven dates and crosses midnight. The study covers one controlled room without active HVAC, which limits generalization. [Data card](DATA.md)

## Approach and why

The fixed chronological split keeps an earlier continuous 1-person label run within Train and uses January's recording break to separate Test. Gaps reduce temporal dependence, but nearby observations may remain related. [Split boundaries and counts](DATA.md#fixed-chronological-split)

Logistic Regression fits StandardScaler and the classifier on Train using 15 current sensor readings. Time fields stay out of the inputs. CO₂ slope is excluded because the source does not confirm whether its calculation uses only past readings. Light readings above zero in empty rooms may reflect daylight or schedules. The dataset cannot identify the source. [Inputs and light analysis](DATA.md#prediction-inputs-and-leakage-controls)

Validation guides selection and measures relative sensor loss before refitting. Repeated seeds measure model variability on this fixed split, but do not establish generalization to other dates or rooms. The locked model refits on Train plus Validation without gap rows. January Test has no 1-person cases, so 1-person Recall is N/A and four-class reliability remains unverified. [Evaluation rules](SCOPE.md#success)

## Model comparison and sensor selection

Gaelle compared three model families on all-sensor validation data. Logistic Regression reached Macro F1 0.921, Random Forest 0.888 (spread 0.018 across seeds), and a small PyTorch network 0.760 (spread 0.036). Two-person recall separated them further: 0.822 for Logistic Regression, 0.658 for Random Forest, and 0.624 for the PyTorch network. The simplest model was also the best, so Logistic Regression carried forward.

She then tested all 31 non-empty combinations of the five sensor types on validation, three seeds each, reporting the mean and spread. Twelve combinations met every success criterion, and every one of them included light. Light alone reached Macro F1 0.999 with two-person recall 0.997. Light, light plus CO2, light plus PIR, and light plus sound tied within 0.001 of each other, so the minimum-sensor rule selected light alone. December 23, 2017 was the only validation day with people present, and on that day light alone scored 0.999 accuracy against 0.974 for all sensors. That single occupied day is the weakness behind the choice: light may have been tracking the lighting schedule rather than the people, and validation could not tell the difference. The locked choice, Logistic Regression on the four light readings, was refit on Train plus Validation as registry version v0002.

## Baseline and final results

Both models used the same 6,593 Validation rows.

| Model | Accuracy | Macro F1 | Recall 0 | Recall 1 | Recall 2 | Recall 3 | Record |
|---|---:|---:|---:|---:|---:|---:|---|
| Always-empty | 88.14% | 0.234239 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | [Run 1](reports/always_empty/28d969a2a0ad435e8d43009747fb5906.json) |
| Logistic Regression | 98.91% | 0.921379 | 0.999828 | 1.000000 | 0.821608 | 1.000000 | [Validation run](reports/logistic_regression/0d7a21589f1446e186e7b387052a2a3b.json) |

Class imbalance explains the high Always-empty Accuracy. It missed all 782 occupied rows and had low Macro F1. Macro F1 weighs each class equally, and Recall shows which counts the model misses. Both runs produced identical predictions and metrics. [Run 2](reports/always_empty/5bfbcf69b9ff45c69f1c048eed0276b8.json)

Logistic Regression improved Macro F1 by 0.687140 and met the Validation Macro F1 and Recall targets. It predicted 3 people for 71 observations with 2 people. This all-sensor checkpoint converged in 47 iterations and produced identical predictions after reloading. The Validation record links the saved version and SHA-256. [Checkpoint Pipeline](registry/logistic-regression-b99d12e7e67543d2980afba48c2b9242/model.joblib)

The success bar was fixed before the final test and applied unchanged to it: Macro F1 at least 0.80 and better than the always-empty baseline, recall at least 0.70 for each occupant count, fewer than five sensor types, validation Macro F1 within 0.02 of the all-sensor model, and one prediction in under 5 seconds on a laptop CPU. The test rows were used once, at the end, for the locked model only. No retuning followed the result.

### Final test result (locked model, one-time test)

The locked model is v0002, Logistic Regression on the four light readings only, refit on Train plus Validation (8,055 rows). It was scored once on the January test set of 2,045 rows.

Verdict: feasible with conditions. Light alone does not give reliable counts on new January data as it stands. The locked model does not meet the study's own success bar on the test set (Macro F1 at least 0.80 and recall at least 0.70 for each occupant count). A reliable count would need more than light alone, or training data from more days.

The row below is the one-time January test result, not Validation. The test set has no one-person rows, so recall for 1 person is N/A.

| Model | Accuracy | Macro F1 | Recall 0 | Recall 1 | Recall 2 | Recall 3 | Record |
|---|---:|---:|---:|---:|---:|---:|---|
| Locked final model (v0002, Logistic Regression, light only) | 88.26% | 0.547829 | 1.000000 | N/A | 0.408602 | 0.079602 | [Final test run](reports/final.json) |

Accuracy looks high only because most test rows are empty rooms (1,751 of 2,045). Macro F1 weighs each count equally, so it shows the real picture.

Confusion matrix, rows are actual counts and columns are predicted counts:

| Actual \ Predicted | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 1751 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 38 | 55 |
| 3 | 184 | 0 | 1 | 16 |

### Error analysis

1. All ten worst errors are one burst: January 10, 2018, 3:25 to 3:30 p.m., three people in the room, predicted 0, error 3 each time. Light was low in that burst, about 108 to 115 in total across the four sensors, while occupied rooms on December 23 had 170 to 594. The pattern suggests the model reads a dim occupied room as empty. A later test across more days and lighting states would check this.
2. The misses go one way for full rooms. The model never called an empty room occupied (0 false alarms in 1,751 empty rows), but it called 184 of 201 three-person rows empty, and 55 of 93 two-person rows were predicted as 3. Predictions on the test set bunch at 0 and 3 and rarely land on 2 (39 times in 2,045 rows). A count system that says "empty" when three people are present is the failure that matters most for real use.

## Deployment

Orcun built the delivery side. Trained models live in a non-overwriting registry: each version gets its own numbered folder with the model file, metadata, and a model card written by code, so v0001 (the all-sensor checkpoint) and v0002 (the locked light-only refit) both remain available and unchanged. The Gradio app reads the locked model's feature columns, so it asks for exactly the inputs the model needs, validates them with clear error messages, and times every prediction. On the public Hugging Face Space, a sample prediction returned 2 people in 0.006 seconds, well inside the 5 second limit, and an invalid light value of -5 was rejected with a message naming the valid range. Every answer also states whether it landed within the 5 second limit. Screenshots of the app are in `reports/app_screens/`. [Public Space](https://huggingface.co/spaces/ORCUNERCAN/camera-free-occupancy)

## Technical risks

- One room, one lighting setup. Nothing here shows the model works in another room, building, or season.
- Light is a confounded signal. It can track time of day, blinds, or a lighting schedule instead of people, which is the likely story behind the January failure.
- Thin occupied data. December 23 was the only validation day with people, and the January test set has no one-person rows, so one-person counting is unverified.
- Class imbalance. With 81.23% empty rows, accuracy flatters every model, including the always-empty baseline at 88.14%.
- Manual ground truth and calibration. Counts were noted by hand and several sensors needed manual calibration, so label and sensor error are possible.
- Privacy is reduced, not removed. There are no cameras, but a sound sensor in a real deployment would need care even if it only reports loudness.
- Cost is a proxy only. Sensor and measurement counts stand in for installation cost; we did not measure actual savings.

## Capstone plan

This project is the preparation step for the team's capstone. Speer Technologies has agreed to be the industry partner, with Keegan Poulton as supervisor contact. On December 8, 2026, Speer proposed an AI-powered project scoping assistant for its Business Development team, flagging that sensitive client information is involved. The team is judging whether that proposal fits its capabilities and the capstone objectives before committing. The capstone form for the program coordinator still has to be completed once the scope is settled. The habits built here carry over directly: a fixed success bar set in advance, honest held-out testing, error analysis before claims, and a deployed prototype people can actually try.

## Team and sources

Sunyeong Kim prepared the shared data and split code, baselines, and the sections above. Gaelle Rakotoarivony compared the models and sensor combinations, locked the final choice, and refit the model. Mehmet Orcun Ercan built the model registry, the Gradio app, and the deployment, including the public Space. Michael Yen ran the final test evaluation, wrote the error analysis, and integrated the report. ChatGPT (Codex) assisted Sunyeong with drafting, code review, and verification. Dataset: Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., and Garg, V. "Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes." IEEE Globecom Workshops, 2018. Data via the UCI Machine Learning Repository, Room Occupancy Estimation. [Dataset citation and licence](DATA.md#source-and-licence)

