"""Tests for GET /api/health and CORS configuration."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import AppSettings, ModelConfig
from app.main import create_app
from app.model_loader import LoadedModelBundle


def _torch_runtime_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def test_health_reports_unavailable_when_artifacts_missing(tmp_path):
    app = create_app(artifact_dir=tmp_path / "nonexistent_outputs")

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False
    assert body["inference_ready"] is False
    assert body["device"] is None
    assert body["detail"]


def test_health_reports_ready_when_model_bundle_loaded():
    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))

    with TestClient(app) as client:
        app.state.model_bundle = LoadedModelBundle(
            model=object(),
            config=ModelConfig(
                architecture="ANN",
                hidden1=256,
                hidden2=128,
                num_classes=10,
                input_shape=(1, 28, 28),
                mean=0.1307,
                std=0.3081,
                pixel_convention="white digit (255) on black background (0)",
            ),
            device="cpu",
            model_loaded=True,
            inference_ready=True,
            error_detail=None,
        )
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "inference_ready": True,
        "device": "cpu",
        "detail": None,
    }


def test_health_reports_real_model_readiness():
    if not _torch_runtime_available():
        import pytest
        pytest.skip("PyTorch runtime DLL is blocked or unavailable in this Python environment.")

    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["inference_ready"] is True
    assert body["device"] in ("cpu", "cuda")
    assert body["detail"] is None


def test_cors_allows_vite_origin_and_blocks_unknown_origin():
    settings = AppSettings(
        model_artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"),
        cors_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        allowed = client.options(
            "/api/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

        disallowed = client.options(
            "/api/predict",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert disallowed.headers.get("access-control-allow-origin") is None
