"""Backend configuration and artifact path resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

DEFAULT_MODEL_ARTIFACT_DIR = Path(r"D:\Model\MNIST_ann\outputs")
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


@dataclass(frozen=True)
class ModelConfig:
    """Validated model and preprocessing configuration loaded from config.json."""

    architecture: str
    hidden1: int
    hidden2: int
    num_classes: int
    input_shape: Tuple[int, int, int]
    mean: float
    std: float
    pixel_convention: str
    raw: dict = field(default_factory=dict)

    @property
    def input_channels(self) -> int:
        return self.input_shape[0]

    @property
    def input_height(self) -> int:
        return self.input_shape[1]

    @property
    def input_width(self) -> int:
        return self.input_shape[2]


@dataclass(frozen=True)
class AppSettings:
    """Application settings resolved from environment variables."""

    model_artifact_dir: Path
    cors_origins: List[str]
    max_image_base64_length: int = 262_144  # 256 KB ceiling for 28x28 PNG payloads


def load_settings() -> AppSettings:
    """Resolve runtime settings using pathlib.Path for cross-platform/Windows safety."""
    raw_dir = os.environ.get("MODEL_ARTIFACT_DIR", "").strip()
    artifact_dir = Path(raw_dir) if raw_dir else DEFAULT_MODEL_ARTIFACT_DIR

    raw_origins = os.environ.get("CORS_ORIGINS", "").strip()
    if raw_origins:
        origins = [origin.strip().rstrip("/") for origin in raw_origins.split(",") if origin.strip()]
    else:
        origins = list(DEFAULT_CORS_ORIGINS)

    return AppSettings(
        model_artifact_dir=artifact_dir,
        cors_origins=origins,
    )


def load_model_config(config_path: Path) -> ModelConfig:
    """Load and validate config.json from the model artifact directory."""
    if not config_path.exists():
        raise FileNotFoundError(f"Model configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid config.json structure in {config_path}: expected JSON object.")

    required_keys = ("architecture", "hidden1", "hidden2", "num_classes", "input_shape", "mean", "std")
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"Missing required keys in config.json: {', '.join(missing)}")

    input_shape = data["input_shape"]
    if (
        not isinstance(input_shape, list)
        or len(input_shape) != 3
        or not all(isinstance(dim, int) and dim > 0 for dim in input_shape)
    ):
        raise ValueError(f"Invalid input_shape in config.json: {input_shape!r}")

    mean = float(data["mean"])
    std = float(data["std"])
    if std <= 0:
        raise ValueError(f"Invalid normalization std in config.json: {std}")

    return ModelConfig(
        architecture=str(data["architecture"]),
        hidden1=int(data["hidden1"]),
        hidden2=int(data["hidden2"]),
        num_classes=int(data["num_classes"]),
        input_shape=(int(input_shape[0]), int(input_shape[1]), int(input_shape[2])),
        mean=mean,
        std=std,
        pixel_convention=str(data.get("pixel_convention", "white digit (255) on black background (0)")),
        raw=data,
    )
