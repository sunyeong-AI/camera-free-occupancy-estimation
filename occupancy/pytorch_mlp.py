"""Train and record the small PyTorch neural network."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from occupancy.baseline import evaluate_predictions, save_run_record
from occupancy.config import load_config
from occupancy.data import PROJECT_ROOT, load_data, sha256_file
from occupancy.features import split_xy
from occupancy.split import split_data


def build_network(n_inputs: int, hidden_sizes: list[int], n_classes: int) -> nn.Module:
    """Build a small fully connected network."""
    layers: list[nn.Module] = []
    previous = n_inputs
    for size in hidden_sizes:
        layers.extend([nn.Linear(previous, size), nn.ReLU()])
        previous = size
    layers.append(nn.Linear(previous, n_classes))
    return nn.Sequential(*layers)


class MlpClassifier:
    """A trained network plus the scaling learned from Training rows."""

    def __init__(self, network, mean, scale, hidden_sizes, feature_columns):
        self.network = network
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.hidden_sizes = list(hidden_sizes)
        self.feature_columns = list(feature_columns)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict an occupancy count for each row."""
        values = (x[self.feature_columns].to_numpy() - self.mean) / self.scale
        tensor = torch.tensor(values, dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            return self.network(tensor).argmax(dim=1).numpy()


def fit_network(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    settings: dict,
    seed: int,
    n_classes: int,
) -> MlpClassifier:
    """Fit the scaler and the network on Training rows with a fixed seed."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(x_train)
    x = torch.tensor(scaler.transform(x_train), dtype=torch.float32)
    y = torch.tensor(y_train.to_numpy(), dtype=torch.long)

    network = build_network(x.shape[1], settings["hidden_sizes"], n_classes)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    loss_function = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    batch_size = settings["batch_size"]

    network.train()
    for _ in range(settings["epochs"]):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(network(x[batch]), y[batch])
            loss.backward()
            optimizer.step()

    return MlpClassifier(
        network,
        scaler.mean_,
        scaler.scale_,
        settings["hidden_sizes"],
        x_train.columns.tolist(),
    )


def save_network(model: MlpClassifier, n_classes: int, registry: Path) -> Path:
    """Save the model in a new version folder (never overwrites)."""
    version_dir = registry / f"pytorch-mlp-{uuid4().hex}"
    version_dir.mkdir(parents=True)
    path = version_dir / "model.pt"
    package = {
        "state_dict": model.network.state_dict(),
        "mean": model.mean.tolist(),
        "scale": model.scale.tolist(),
        "hidden_sizes": model.hidden_sizes,
        "feature_columns": model.feature_columns,
        "n_classes": n_classes,
    }
    with path.open("xb") as output:
        torch.save(package, output)
    return path


def load_network(path: Path) -> MlpClassifier:
    """Load a saved model from disk."""
    package = torch.load(path, weights_only=True)
    network = build_network(
        len(package["feature_columns"]),
        package["hidden_sizes"],
        package["n_classes"],
    )
    network.load_state_dict(package["state_dict"])
    return MlpClassifier(
        network,
        package["mean"],
        package["scale"],
        package["hidden_sizes"],
        package["feature_columns"],
    )


def run_pytorch_mlp(seed: int | None = None) -> tuple[dict, Path, Path]:
    """Train the network, score Validation, and record the run."""
    config = load_config()
    settings = config["models"]["pytorch_mlp"]["hyperparameters"]
    if not isinstance(settings, dict):
        raise ValueError("Configure PyTorch MLP hyperparameters before training.")
    if seed is None:
        seed = config["random"]["seed"]
    n_classes = len(config["target"]["labels"])

    data_path = config["paths"]["raw_data"]
    blocks = split_data(load_data(data_path), config)
    x_train, y_train = split_xy(blocks["train"])
    x_validation, y_validation = split_xy(blocks["validation"])

    model = fit_network(x_train, y_train, settings, seed, n_classes)
    predicted = model.predict(x_validation)
    metrics = evaluate_predictions(
        y_validation.to_numpy(),
        predicted,
        config["evaluation"]["validation_labels"],
    )

    model_path = save_network(
        model, n_classes, PROJECT_ROOT / config["paths"]["registry"]
    )
    restored = load_network(model_path)
    if not np.array_equal(predicted, restored.predict(x_validation)):
        raise RuntimeError("Reloaded model changed the Validation predictions.")

    record_path = save_run_record(
        PROJECT_ROOT / config["paths"]["reports"] / "pytorch_mlp",
        {
            "model": "pytorch_mlp",
            "model_settings": settings,
            "preprocessing": "StandardScaler",
            "feature_columns": x_train.columns.tolist(),
            "model_version": model_path.parent.name,
            "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_sha256": sha256_file(model_path),
            "reload_predictions_match": True,
            "seed": seed,
            "uses_random_seed": True,
            "torch_version": torch.__version__,
            "data_path": data_path,
            "data_sha256": sha256_file(data_path),
            "split": {
                "fit_block": "train",
                "fit_rows": len(x_train),
                "evaluated_block": "validation",
                "rows": len(x_validation),
                "settings": config["split"],
            },
            "metrics": metrics,
        },
    )
    return metrics, record_path, model_path


if __name__ == "__main__":
    metrics, record, model = run_pytorch_mlp()
    print(json.dumps(metrics, indent=2))
    print(f"Run record: {record.relative_to(PROJECT_ROOT)}")
    print(f"Model: {model.relative_to(PROJECT_ROOT)}")
