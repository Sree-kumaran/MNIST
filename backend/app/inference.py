"""Model inference execution and probability post-processing."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .model_loader import LoadedModelBundle
from .schemas import PredictionResponse


class InferenceUnavailableError(RuntimeError):
    """Raised when inference is requested while no trained model is loaded."""


class InferenceExecutionError(RuntimeError):
    """Raised when model forward pass or output validation fails."""


def run_digit_inference(
    bundle: LoadedModelBundle,
    preprocessed_input: np.ndarray,
) -> PredictionResponse:
    """
    Execute forward inference on a preprocessed (1, 1, 28, 28) float32 tensor.

    Applies softmax across the 10 digit logits and validates finite probability bounds.
    """
    if not bundle.inference_ready or bundle.model is None or bundle.config is None:
        raise InferenceUnavailableError(
            bundle.error_detail or "Trained MNIST model is not loaded and inference is unavailable."
        )

    expected_shape = (1, *bundle.config.input_shape)
    if preprocessed_input.shape != expected_shape:
        raise InferenceExecutionError(
            f"Unexpected input tensor shape {preprocessed_input.shape}; expected {expected_shape}."
        )

    try:
        import torch  # type: ignore
    except (ImportError, OSError) as exc:
        raise InferenceUnavailableError(f"PyTorch runtime is unavailable: {exc}") from exc

    device = bundle.device or "cpu"

    ctx_manager = getattr(torch, "inference_mode", torch.no_grad)
    with ctx_manager():
        tensor = torch.from_numpy(preprocessed_input).to(device=device, dtype=torch.float32)
        logits = bundle.model(tensor)

        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != bundle.config.num_classes:
            raise InferenceExecutionError(
                f"Model returned invalid output shape {tuple(logits.shape)}; "
                f"expected (1, {bundle.config.num_classes})."
            )

        probs_tensor = torch.softmax(logits, dim=1)[0].detach().cpu()
        probs_list = probs_tensor.tolist()

    if len(probs_list) != 10 or not all(isinstance(p, (int, float)) and math.isfinite(p) for p in probs_list):
        raise InferenceExecutionError("Model produced non-finite or incomplete class probabilities.")

    probabilities: Dict[str, float] = {
        str(idx): float(min(1.0, max(0.0, prob)))
        for idx, prob in enumerate(probs_list)
    }

    predicted_digit = max(range(10), key=lambda idx: probabilities[str(idx)])
    confidence = probabilities[str(predicted_digit)]

    return PredictionResponse(
        predicted_digit=predicted_digit,
        confidence=confidence,
        probabilities=probabilities,
    )
