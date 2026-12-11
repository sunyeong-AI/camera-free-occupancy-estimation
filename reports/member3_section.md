# Deployment (Member 3)

## How a stranger starts the application

**Public Space (no installation):** https://huggingface.co/spaces/ORCUNERCAN/camera-free-occupancy

**On a laptop**, from the repository root after the setup steps in the README (Conda environment):

    $env:MODEL_ROOT = "registry"
    $env:MODEL_VERSION = "v0002"
    python app.py

Then open http://127.0.0.1:7860. The app is a Gradio page. It shows one number box for each input column the served model was trained on, with its unit, filled with an example reading from the Train block. It returns the estimated count (0 to 3), the probability of each count and the time the prediction took. The training CSV is not needed to serve predictions.

The app reads which model to serve from the environment, so changing the version needs no code change. If `MODEL_VERSION` is not set, it serves the newest version. Settings such as the accepted input ranges, the port, the 5-second limit and the Space name are in the `app:` section of `configs/base.yaml`.

The app refuses unclear input with a short message instead of an error page: a missing value, text instead of a number, a value outside a physically plausible range (for example light below 0 lux), or a motion (PIR) reading other than 0 or 1. If the requested version does not exist, the app does not start and names the versions that do exist. If a model file does not match the hash recorded when it was saved, the app does not start and says that the file does not match. Evidence of a start line, one prediction and both messages, on the laptop and on the Space, is in `reports/app_check.txt`.

## Which version ships

Models are saved in `registry/` as numbered versions (`v0001`, `v0002`, ...) that are never overwritten. Each version folder holds the model file, a `metadata.json` (settings, input columns, sensor groups, metrics, data SHA-256, library versions and the model file's SHA-256) and a `MODEL_CARD.md` written by code from that metadata, with the headings Intended use, Model, Data, Results and Limits.

- `v0001`: the all-sensor Logistic Regression checkpoint (15 readings), kept for comparison.
- `v0002`: the locked choice, Logistic Regression on the light sensor group only (4 readings), refit on Train + Validation (8,055 rows). **This is the version that ships**, on the Space and on a laptop.

The registry is connected to the training commands: `python -m occupancy.refit --model logistic_regression --sensors light` refits the locked model and saves it as the next version with its metadata and model card. Its model card shows the Validation scores of the same settings fitted on Train only (Macro F1 0.999), next to the always-empty baseline (0.234). The Test rows have not been scored for this version.

Because the app builds its input boxes from the model's metadata, serving the light-only model shows only the four light readings, with no change to the app.

## Speed on a laptop CPU

The plan requires an answer within 5 seconds on a laptop CPU. With v0002, a prediction took about 0.004 seconds on a Windows laptop CPU and 0.006 seconds on the Space (`reports/app_check.txt`, with screenshots in `reports/app_screens/`). The app times every prediction and shows the verdict with the answer, for example "answered in 0.006 s, within the 5 s limit"; a slower answer is marked "over" and raises a warning. `tests/test_app.py` checks the verdict on both sides of the limit. No GPU is needed.

## Publishing the Space

`python -m occupancy.publish_space` uploads only what the app needs (`app.py`, the config, five package modules and the shipped version folder) and sets `MODEL_VERSION` on the Space. Training code, PyTorch, the data and the reports are not uploaded. A test checks that the uploaded code needs nothing else.

Two limits of the free Space shaped the code. A new free Gradio Space runs on ZeroGPU hardware with Python 3.10, and moving it to plain CPU hardware needs a paid plan. The uploaded modules therefore avoid functions added in Python 3.11, and `app.py` declares one placeholder GPU function, which ZeroGPU requires at startup; every prediction still runs on the CPU. An earlier attempt to create a Gradio Space on Orcun's account, during Lab 09, returned "402 Payment Required"; creating this Space on 11 December 2026 worked.

## What a sponsor would need to host it

- A machine with Python 3.10 or newer and the pinned packages in `space/requirements.txt` (no PyTorch for the app). CPU only; the model files are a few kilobytes.
- The `registry/` folder with the shipped version, and the `MODEL_VERSION` setting.
- Access control: a public Space and the local Gradio page have no login, so a sponsor would run it behind their own network or sign-in, or make the Space private.
- A live connection to the room's sensors. Today a person types the readings in; a real deployment would read them automatically.
- A check against their own rooms first. The model was trained on one room over a few days, and the light-only result may reflect a lighting schedule rather than people (see Limits in the model card).

## AI assistance

I used Claude to help write and check `occupancy/registry.py`, `occupancy/card.py`, `occupancy/predictor.py`, `occupancy/checkpoint.py`, `occupancy/publish_space.py`, the registry hook in `occupancy/refit.py`, `app.py`, the files in `space/`, the tests in `tests/test_registry.py`, `tests/test_predictor.py`, `tests/test_checkpoint.py`, `tests/test_publish_space.py` and `tests/test_app.py`, and a first draft of this section. I created the files myself, ran every command and checked the results. I can explain the code.
