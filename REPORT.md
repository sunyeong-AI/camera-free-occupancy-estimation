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

## Team and sources

Sunyeong Kim prepared the shared data and split code, baselines, and the sections above. ChatGPT (Codex) assisted with drafting, code review, and verification. [Dataset citation and licence](DATA.md#source-and-licence)
