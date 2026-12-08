"""Tests for POST /api/predict, response schema validation, and real model inference."""

import base64
import io
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import ModelConfig
from app.main import create_app
from app.model_loader import LoadedModelBundle


def _torch_runtime_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def _sample_png_base64(with_prefix=False) -> str:
    img = Image.new("L", (28, 28), color=0)
    draw = ImageDraw.Draw(img)
    # Draw a clear vertical stroke resembling digit 1
    draw.line([(14, 5), (14, 22)], fill=255, width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}" if with_prefix else b64


def _make_fake_torch_module(logits_array: np.ndarray):
    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    class _Tensor:
        def __init__(self, arr: np.ndarray):
            self.arr = np.asarray(arr, dtype=np.float32)

        @property
        def ndim(self):
            return self.arr.ndim

        @property
        def shape(self):
            return self.arr.shape

        def to(self, device=None, dtype=None):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def __getitem__(self, idx):
            return _Tensor(self.arr[idx])

        def tolist(self):
            return self.arr.tolist()

    def _softmax(tensor, dim=1):
        x = tensor.arr
        shifted = x - np.max(x, axis=dim, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=dim, keepdims=True)
        return _Tensor(probs)

    return SimpleNamespace(
        float32="float32",
        inference_mode=lambda: _NoGrad(),
        no_grad=lambda: _NoGrad(),
        from_numpy=lambda arr: _Tensor(arr),
        softmax=_softmax,
        _logits=_Tensor(logits_array),
    )


def _mount_ready_bundle(app, model_callable):
    app.state.model_bundle = LoadedModelBundle(
        model=model_callable,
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


def test_predict_returns_503_when_model_not_loaded(tmp_path):
    app = create_app(artifact_dir=tmp_path / "missing_artifacts")
    with TestClient(app) as client:
        resp = client.post("/api/predict", json={"image": _sample_png_base64()})

    assert resp.status_code == 503
    assert "detail" in resp.json()


def test_predict_returns_valid_10_class_distribution_with_loaded_model(monkeypatch):
    logits = np.array([[0.1, 2.5, 0.2, 0.3, 0.0, -0.5, 0.4, 0.9, -0.2, 0.1]], dtype=np.float32)
    fake_torch = _make_fake_torch_module(logits)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))
    with TestClient(app) as client:
        _mount_ready_bundle(app, lambda tensor: fake_torch._logits)
        resp = client.post("/api/predict", json={"image": _sample_png_base64(with_prefix=True)})

    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_digit"] == 1
    probs = body["probabilities"]
    assert set(probs.keys()) == {str(i) for i in range(10)}
    assert math.isclose(body["confidence"], probs["1"], rel_tol=1e-6)
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in probs.values())
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_predict_rejects_invalid_and_oversized_images(monkeypatch):
    logits = np.zeros((1, 10), dtype=np.float32)
    fake_torch = _make_fake_torch_module(logits)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))
    with TestClient(app) as client:
        _mount_ready_bundle(app, lambda tensor: fake_torch._logits)

        bad_b64 = client.post("/api/predict", json={"image": "not_base64!!"})
        assert bad_b64.status_code == 400

        oversized = client.post("/api/predict", json={"image": "A" * 300_000})
        assert oversized.status_code == 413

        wrong_size_img = Image.new("L", (40, 40), color=0)
        buf = io.BytesIO()
        wrong_size_img.save(buf, format="PNG")
        wrong_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        bad_dims = client.post("/api/predict", json={"image": wrong_b64})
        assert bad_dims.status_code == 400


def test_predict_rejects_invalid_model_output_shape(monkeypatch):
    bad_logits = np.zeros((1, 5), dtype=np.float32)
    fake_torch = _make_fake_torch_module(bad_logits)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))
    with TestClient(app) as client:
        _mount_ready_bundle(app, lambda tensor: fake_torch._logits)
        resp = client.post("/api/predict", json={"image": _sample_png_base64()})

    assert resp.status_code == 500
    assert "invalid output shape" in resp.json()["detail"].lower()


@pytest.mark.skipif(
    not _torch_runtime_available(),
    reason="PyTorch native runtime DLL is blocked or unavailable in this Python environment.",
)
def test_real_saved_model_inference():
    app = create_app(artifact_dir=Path(r"D:\Model\MNIST_ann\outputs"))
    with TestClient(app) as client:
        resp = client.post("/api/predict", json={"image": _sample_png_base64()})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert isinstance(body["predicted_digit"], int)
    assert 0 <= body["predicted_digit"] <= 9
    probs = body["probabilities"]
    assert set(probs.keys()) == {str(i) for i in range(10)}
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in probs.values())
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(body["confidence"], probs[str(body["predicted_digit"])], rel_tol=1e-6)
