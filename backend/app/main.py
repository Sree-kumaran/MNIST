"""FastAPI application entrypoint for DigitMind real-time digit recognition."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from .config import AppSettings, ModelConfig, load_settings
from .inference import (
    InferenceExecutionError,
    InferenceUnavailableError,
    run_digit_inference,
)
from .model_loader import LoadedModelBundle, load_model_bundle
from .preprocessing import ImagePreprocessingError, preprocess_base64_image
from .schemas import HealthResponse, PredictionRequest, PredictionResponse


def create_app(
    *,
    artifact_dir: Optional[Path] = None,
    model_factory: Optional[Callable[[ModelConfig], Any]] = None,
    settings: Optional[AppSettings] = None,
) -> FastAPI:
    """Create and configure the DigitMind FastAPI application."""
    resolved_settings = settings or load_settings()
    target_artifact_dir = Path(artifact_dir) if artifact_dir is not None else resolved_settings.model_artifact_dir

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        # Load the trained MNIST ANN once at startup; never per request.
        bundle = load_model_bundle(target_artifact_dir, model_factory=model_factory)
        fastapi_app.state.model_bundle = bundle
        fastapi_app.state.settings = resolved_settings
        yield

    fastapi_app = FastAPI(
        title="DigitMind Inference API",
        description="Real-time MNIST handwritten digit recognition backend.",
        version="0.1.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @fastapi_app.get(
        "/api/health",
        response_model=HealthResponse,
        summary="Check backend connectivity and model readiness",
    )
    def get_health(request: Request) -> HealthResponse:
        bundle: LoadedModelBundle = getattr(request.app.state, "model_bundle", LoadedModelBundle())
        return HealthResponse(
            status="ok",
            model_loaded=bundle.model_loaded,
            inference_ready=bundle.inference_ready,
            device=bundle.device,
            detail=bundle.error_detail,
        )

    @fastapi_app.post(
        "/api/predict",
        response_model=PredictionResponse,
        summary="Predict handwritten digit from a 28x28 grayscale PNG image",
    )
    def post_predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        bundle: LoadedModelBundle = getattr(request.app.state, "model_bundle", LoadedModelBundle())
        app_settings: AppSettings = getattr(request.app.state, "settings", resolved_settings)

        if not bundle.inference_ready or bundle.config is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=bundle.error_detail or "Inference model is not loaded and unavailable.",
            )

        try:
            tensor_input = preprocess_base64_image(
                payload.image,
                expected_size=(bundle.config.input_width, bundle.config.input_height),
                mean=bundle.config.mean,
                std=bundle.config.std,
                max_base64_length=app_settings.max_image_base64_length,
            )
            return run_digit_inference(bundle, tensor_input)
        except ImagePreprocessingError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except InferenceUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except InferenceExecutionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    return fastapi_app


app = create_app()
