"""Gradio page for the camera-free occupancy estimate.

$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python app.py
"""

import os

import gradio as gr

from occupancy.config import load_config
from occupancy.predictor import InputError, Predictor, load_predictor
from occupancy.registry import IntegrityError, ModelNotFoundError

try:  # Only on a Hugging Face ZeroGPU Space; not installed on a laptop.
    import spaces

    gpu_function = spaces.GPU
except ImportError:

    def gpu_function(function):
        return function


@gpu_function
def zero_gpu_check() -> str:
    """ZeroGPU Spaces must declare one GPU function at startup.

    The model needs no GPU: every prediction runs on the CPU in estimate().
    """
    return "ok"


def describe_time(seconds: float, limit: float) -> str:
    """Say how long a prediction took and whether it met the time limit."""
    verdict = "within" if seconds < limit else "over"
    return f"answered in {seconds:.3f} s, {verdict} the {limit} s limit"


def build_app(predictor: Predictor, config: dict) -> gr.Interface:
    example = config["app"]["example_input"]
    columns = predictor.columns
    inputs = [
        gr.Number(
            label=f"{column} ({predictor.units[column]})",
            value=example.get(column),
        )
        for column in columns
    ]

    def estimate(*values):
        try:
            result = predictor.predict(dict(zip(columns, values, strict=True)))
        except InputError as error:
            # A clear message that stays until closed, not a traceback
            raise gr.Error(str(error), duration=None) from None
        people = "person" if result["count"] == 1 else "people"
        timing = describe_time(result["seconds"], predictor.max_seconds)
        if not result["within_time_limit"]:
            gr.Warning(f"Slow prediction: {timing}.")
        summary = f"Estimated occupancy: {result['count']} {people} ({timing})"
        scores = {
            f"{label} {'person' if label == 1 else 'people'}": p
            for label, p in result["probabilities"].items()
        }
        return summary, scores

    meta = predictor.metadata
    return gr.Interface(
        fn=estimate,
        inputs=inputs,
        outputs=[
            gr.Textbox(label="Result"),
            gr.Label(label="Probability of each count"),
        ],
        title="Camera-free room occupancy estimate",
        description=(
            f"Model {meta['model']} {meta['version']} · sensor groups: "
            f"{', '.join(meta['sensor_groups'])}. Enter current sensor readings."
        ),
        flagging_mode="never",
    )


def main() -> None:
    config = load_config()
    try:
        predictor = load_predictor(config=config)
    except (ModelNotFoundError, IntegrityError) as error:
        raise SystemExit(f"Occupancy app cannot start: {error}") from None
    # Hugging Face Spaces sets GRADIO_SERVER_NAME so the app accepts outside visits.
    host = (
        os.environ.get("HOST")
        or os.environ.get("GRADIO_SERVER_NAME")
        or config["app"]["host"]
    )
    port = int(os.environ.get("PORT", config["app"]["port"]))
    print(
        f"Occupancy app: serving {predictor.metadata['version']} "
        f"({predictor.metadata['model']}) on http://{host}:{port}"
    )
    build_app(predictor, config).launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
