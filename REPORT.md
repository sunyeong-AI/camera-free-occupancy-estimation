# Camera-Free Room Occupancy Estimation: technical report

## Problem and capstone link

Facility managers need room counts to understand space use. This study asks which sensor types can estimate 0 to 3 occupants without cameras. Sensor and measurement counts serve as cost proxies for installation decisions. The project explores a possible Speer capstone. [Project scope](SCOPE.md)

## Data availability and quality

The public UCI CSV has 10,129 rows with manually recorded counts. We verified the shared copy against the original using SHA-256 and found no missing values or duplicates. Empty rooms account for 81.23% of rows. The source describes four collection days, but the CSV spans seven dates and crosses midnight. The study covers one controlled room without active HVAC, which limits generalization. [Data card](DATA.md)

## Approach and why

The fixed chronological split keeps an earlier continuous 1-person label run within Train and uses January's recording break to separate Test. Gaps reduce temporal dependence, but nearby observations may remain related. [Split boundaries and counts](DATA.md#fixed-chronological-split)

Logistic Regression fits StandardScaler and the classifier on Train using 15 current sensor readings. Time fields stay out of the inputs. CO₂ slope is excluded because the source does not confirm whether its calculation uses only past readings. Light readings above zero in empty rooms may reflect daylight or schedules. The dataset cannot identify the source. [Inputs and light analysis](DATA.md#prediction-inputs-and-leakage-controls)

Validation guides selection and measures relative sensor loss before refitting. Repeated seeds measure model variability on this fixed split, but do not establish generalization to other dates or rooms. The locked model refits on Train plus Validation without gap rows. January Test has no 1-person cases, so 1-person Recall is N/A and four-class reliability remains unverified. [Evaluation rules](SCOPE.md#success)

## Baseline and final results

Both models used the same 6,593 Validation rows.

| Model | Accuracy | Macro F1 | Recall 0 | Recall 1 | Recall 2 | Recall 3 | Record |
|---|---:|---:|---:|---:|---:|---:|---|
| Always-empty | 88.14% | 0.234239 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | [Run 1](reports/always_empty/28d969a2a0ad435e8d43009747fb5906.json) |
| Logistic Regression | 98.91% | 0.921379 | 0.999828 | 1.000000 | 0.821608 | 1.000000 | [Validation run](reports/logistic_regression/0d7a21589f1446e186e7b387052a2a3b.json) |

Class imbalance explains the high Always-empty Accuracy. It missed all 782 occupied rows and had low Macro F1. Macro F1 weighs each class equally, and Recall shows which counts the model misses. Both runs produced identical predictions and metrics. [Run 2](reports/always_empty/5bfbcf69b9ff45c69f1c048eed0276b8.json)

Logistic Regression improved Macro F1 by 0.687140 and met the Validation Macro F1 and Recall targets. It predicted 3 people for 71 observations with 2 people. This all-sensor checkpoint converged in 47 iterations and produced identical predictions after reloading. The Validation record links the saved version and SHA-256. [Checkpoint Pipeline](registry/logistic-regression-b99d12e7e67543d2980afba48c2b9242/model.joblib)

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

## Team and sources

Sunyeong Kim prepared the shared data and split code, baselines, and the sections above. Gaelle Rakotoarivony compared the models and sensor combinations, locked the final choice, and refit the model. Mehmet Orcun Ercan built the model registry, the Gradio app, and the deployment, including the public Space. Michael Yen ran the final test evaluation, wrote the error analysis, and integrated the report. ChatGPT (Codex) assisted Sunyeong with drafting, code review, and verification. [Dataset citation and licence](DATA.md#source-and-licence)

