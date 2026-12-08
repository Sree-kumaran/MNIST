"""
Verified MNIST ANN architecture from MNIST.ipynb (Cell 3).

Preserves `self.net` and sequential module indices 0..5 so parameter keys match
D:\\Model\\MNIST_ann\\outputs\\saved_model.pth strictly:
  - net.1.weight (hidden1, 784), net.1.bias (hidden1,)
  - net.3.weight (hidden2, hidden1), net.3.bias (hidden2,)
  - net.5.weight (num_classes, hidden2), net.5.bias (num_classes,)
"""

from __future__ import annotations

from typing import Any

from .config import ModelConfig


class ModelArchitectureRuntimeError(RuntimeError):
    """Raised when PyTorch cannot be imported to construct the ANN module."""


def build_ann_model(config: ModelConfig) -> Any:
    """
    Construct the verified MNIST ANN PyTorch nn.Module from ModelConfig.

    Reads hidden1, hidden2, and num_classes from config.json (256, 128, 10).
    """
    try:
        from torch import nn  # type: ignore
    except (ImportError, OSError) as exc:
        raise ModelArchitectureRuntimeError(
            f"PyTorch runtime could not be loaded to construct ANN: {exc}"
        ) from exc

    class ANN(nn.Module):
        """784 -> hidden1 -> hidden2 -> num_classes. Returns raw logits."""

        def __init__(self, hidden1: int = 256, hidden2: int = 128, num_classes: int = 10) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, hidden1),
                nn.ReLU(),
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
                nn.Linear(hidden2, num_classes),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x)

    input_features = config.input_channels * config.input_height * config.input_width
    if input_features != 784:
        raise ValueError(
            f"Unsupported input_shape {config.input_shape}: expected flattened feature size 784, got {input_features}."
        )

    return ANN(
        hidden1=config.hidden1,
        hidden2=config.hidden2,
        num_classes=config.num_classes,
    )
