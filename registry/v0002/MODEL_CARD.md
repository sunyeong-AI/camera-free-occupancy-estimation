# Model card: logistic_regression v0002

## Intended use

A feasibility prototype for facility managers. It estimates how many people (0 to 3) are in the one monitored room from current sensor readings, without cameras, to support room-use decisions. It is not meant for safety decisions, access control or monitoring individual people.

## Model

logistic_regression (solver=lbfgs, C=1.0, max_iter=1000, class_weight=None). Sensor groups: light (4 input columns). Saved 2026-12-11T17:15:06.026484+00:00 with Python 3.11.18 and scikit-learn 1.6.1.

## Data

UCI Room Occupancy Estimation (CC BY 4.0), one room, labels 0 to 3 occupants. Fixed chronological split with 15-minute gaps; see DATA.md. Data fingerprint (SHA-256) `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.

## Results

The Test rows have not been scored for this version. Only the locked final model is scored on Test, once. The Validation scores come from the same settings fitted on the Train rows only; this version was then refit on Train + Validation.

| Measure | Always-empty baseline | Model (Validation) |
|---|---:|---:|
| Macro F1 | 0.234 | 0.999 |
| Recall, count 0 | 1.000 | 1.000 |
| Recall, count 1 | 0.000 | 1.000 |
| Recall, count 2 | 0.000 | 0.997 |
| Recall, count 3 | 0.000 | 1.000 |

## Limits

- Trained and checked on one room during a few days in December 2017 and January 2018; transfer to other rooms or seasons is untested.
- Readings are time-dependent. The split leaves 15-minute gaps, but nearby readings can still look alike.
- The Test block has no one-person cases, so one-person recall cannot be confirmed on Test.
- Light may follow a lighting schedule rather than the people in the room.
- Readings outside the training data's ranges, or sensors placed differently, have not been tested.
