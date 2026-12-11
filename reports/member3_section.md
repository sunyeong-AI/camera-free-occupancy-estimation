# Deployment (Member 3)

## How a stranger starts the application

From the repository root, after the setup steps in the README (Conda environment and the CSV in `data/raw/`):

    $env:MODEL_ROOT = "registry"
    $env:MODEL_VERSION = "v0002"
    python app.py

Then open http://127.0.0.1:7860 in a browser. The app is a local Gradio page. It shows one number box for each input column the model was trained on, with its unit, filled with an example reading from the Train block. It returns the estimated count (0 to 3), the probability of each count and the time the prediction took.

The app reads which model to serve from the environment, so changing the version needs no code change. If `MODEL_VERSION` is not set, it serves the newest version. Settings such as the accepted input ranges, the port and the 5-second limit are in the `app:` section of `configs/base.yaml`.

The app refuses unclear input with a short message instead of an error page: a missing value, text instead of a number, a value outside a physically plausible range (for example a temperature above 50 °C), or a motion (PIR) reading other than 0 or 1. If the requested version does not exist, or its model file does not match the hash recorded when it was saved, the app does not start and names the versions that do exist. Evidence of a start line, one prediction and both messages is in `reports/app_check.txt`.

## Which version ships

Models are saved in `registry/` as numbered versions (`v0001`, `v0002`, ...) that are never overwritten. Each version folder holds the model file, a `metadata.json` (settings, input columns, sensor groups, metrics, data SHA-256, library versions and the model file's SHA-256) and a `MODEL_CARD.md` written by code from that metadata, with the headings Intended use, Model, Data, Results and Limits.

- `v0001`: the all-sensor Logistic Regression checkpoint (15 readings), kept for comparison.
- `v0002`: the locked choice, Logistic Regression on the light sensor group only (4 readings), refit on Train + Validation. **This is the version that ships.**

Because the app builds its input boxes from the model's metadata, serving the light-only model shows only the four light readings, with no change to the app.

## Speed on a laptop CPU

The plan requires an answer within 5 seconds on a laptop CPU. A prediction took about 0.005 seconds on a Windows laptop CPU, and every prediction checks the time against the limit. No GPU is needed.

## Why it runs locally and not on a public Space

The data is public, so a hosted Hugging Face Space was considered. Creating a Gradio Space returned "402 Payment Required" on our account, so the app runs locally and `reports/app_check.txt` records that it works, as the project plan allows.

## What a sponsor would need to host it

- A machine with Python 3.11 and the pinned packages in `requirements.txt`. CPU only; the model files are a few kilobytes.
- The `registry/` folder with the shipped version, and the two environment variables above. The training CSV is not needed to serve predictions.
- Access control: Gradio has no login by default, so a sponsor would run it behind their own network or sign-in.
- A live connection to the room's sensors. Today a person types the readings in; a real deployment would read them automatically.
- A check against their own rooms first. The model was trained on one room over a few days, and the light-only result may reflect a lighting schedule rather than people (see Limits in the model card).

## AI assistance

I used Claude to help write and check `occupancy/registry.py`, `occupancy/card.py`, `occupancy/predictor.py`, `occupancy/checkpoint.py`, `app.py`, the tests in `tests/test_registry.py` and `tests/test_predictor.py`, and a first draft of this section. I created the files myself, ran every command and checked the results. I can explain the code.