"""Pydantic request and response schemas for DigitMind API."""

from __future__ import annotations

from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health and model readiness status payload."""

    status: str = Field(..., description="Overall HTTP service status ('ok').")
    model_loaded: bool = Field(..., description="Whether trained weights are loaded in memory.")
    inference_ready: bool = Field(..., description="Whether POST /api/predict can run real inference.")
    device: Optional[str] = Field(None, description="Active inference device ('cpu' or 'cuda'), if initialized.")
    detail: Optional[str] = Field(None, description="Diagnostic reason when inference is not ready.")


class PredictionRequest(BaseModel):
    """Request body for digit inference."""

    image: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded 28x28 grayscale PNG image (raw base64 or data URL).",
    )


class PredictionResponse(BaseModel):
    """Response body containing the predicted digit and full 10-class probability distribution."""

    predicted_digit: int = Field(..., ge=0, le=9, description="Predicted MNIST digit (0-9).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability of the predicted digit.")
    probabilities: Dict[str, float] = Field(
        ...,
        description="Softmax probabilities keyed by digit strings '0' through '9'.",
    )

    @field_validator("probabilities")
    @classmethod
    def validate_all_classes(cls, value: Dict[str, float]) -> Dict[str, float]:
        expected_keys = {str(i) for i in range(10)}
        if set(value.keys()) != expected_keys:
            raise ValueError("probabilities must contain exact keys '0' through '9'.")
        for key, prob in value.items():
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"Probability for class {key!r} out of [0, 1] range: {prob}")
        return value
