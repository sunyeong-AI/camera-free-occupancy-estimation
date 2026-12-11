# Models, framework and validation results (Member 2)

## Approach

All models were trained on the Train block (1,462 rows, 22 Dec) and scored on the Validation block (6,593 rows, 23 to 26 Dec), using the shared time-ordered split. Test rows were not used for any choice in this section. Settings were fixed in `configs/base.yaml` before training and were not changed after seeing validation scores.

Models compared, all using the same five sensor groups (15 readings):

- **Logistic Regression** (scikit-learn, with a scaler fitted on Train rows). Uses no randomness.
- **Random Forest** (scikit-learn, 200 trees, balanced class weights).
- **Small PyTorch network** (two hidden layers of 32 and 16 units, 200 epochs, no time windows).

The Random Forest and the network were run with three seeds (42, 123, 2026). Every run is logged with its settings, data hash and metrics in `reports/`.

## Results with all sensors

Mean over three seeds; the value after ± is the standard deviation across seeds.

| Model | Macro F1 | Recall, 2 people | Meets all targets? |
|---|---|---|---|
| Logistic Regression | 0.921 ± 0.000 | 0.822 ± 0.000 | Yes |
| Random Forest | 0.888 ± 0.018 | 0.658 ± 0.004 | No (2-person recall below 0.70) |
| PyTorch network | 0.760 ± 0.036 | 0.624 ± 0.028 | No (Macro F1 below 0.80; 2-person recall below 0.70) |

Recall for 0, 1 and 3 people was at least 0.94 for every model. Two-person recall was the hardest class for all three. Only Logistic Regression met every target, so it was used for the sensor comparison. A likely reason the simpler model won is the small, single-day training block, but this was not tested.

## Sensor combinations

All 31 non-empty combinations of the five sensor groups were scored with Logistic Regression on the Validation rows.

| Sensor groups | Types | Readings | Macro F1 | Recall, 2 people |
|---|---|---|---|---|
| All five | 5 | 15 | 0.921 | 0.822 |
| Light only | 1 | 4 | 0.999 | 0.997 |
| Light + CO2 | 2 | 5 | 0.999 | 0.997 |
| Temperature + light | 2 | 8 | 0.965 | 0.927 |
| Temperature only | 1 | 4 | 0.486 | 0.497 |
| Sound only | 1 | 4 | 0.473 | 0.146 |
| CO2 only | 1 | 1 | 0.324 | 0.000 |

Twelve of the 31 combinations meet every criterion, and all twelve include light. Light alone scored higher than all five groups together. Under the plan's tie rule, light, light + CO2, light + PIR and light + sound are tied (within 0.001). Sensor types and readings are used as cost proxies only; no purchase or installation cost data was available, so no cost savings are claimed.

## Limits of this result

A per-day check (`reports/light_check_by_day.csv`) shows that 23 Dec is the only Validation day with people in the room; 24 to 26 Dec are empty. On 23 Dec, light alone scored 0.999 accuracy and all sensors 0.974. The evidence that light can separate 0, 1, 2 and 3 people therefore rests on one day, directly after the single training day. The data has no lighting schedule, so light may partly reflect time of day or the lighting schedule rather than the number of people. This was not tested. The data come from one room, so transfer to other rooms is unproven.

## Locked choice

Following the selection rule in `SCOPE.md`, the locked choice is **Logistic Regression using the light sensor group only** (1 sensor type, 4 readings). On Validation it scored Macro F1 0.999 with recall of at least 0.70 for every count, and its Macro F1 is higher than the same model with all five groups (0.921), so it meets the 0.02 drop limit. Light + CO2, light + PIR and light + sound tie with it (within 0.001) but use more sensor types and readings, so the smallest qualifying set was chosen. Sets without light did not qualify: the best, sound + CO2 + PIR, reached Macro F1 0.706 with 2-person recall of 0.533. The choice was made on Validation data only; the Test rows have not been used.

Because light may reflect a lighting schedule or time of day rather than occupancy, and the evidence for separating 0 to 3 people comes from one Validation day, this result is a research limitation and not proof that light alone is enough in other rooms or lighting conditions.

## AI assistance

I used Claude to assist me with checking and debugging code in `random_forest.py`, `pytorch_mlp.py`, `compare.py`, `sensors.py`, `light_check.py`, `train.py` and `refit.py`, the tests in `tests/test_models.py`, and a first draft of this section. I ran the commands personally and double checked the results against the files in `reports/`. The numbers in this section were obtained from those files. The configuration settings for the model were determined prior to training and the final decision was made as described in `SCOPE.md`. I’ve thoroughly checked this code and section and will be happy to explain further.