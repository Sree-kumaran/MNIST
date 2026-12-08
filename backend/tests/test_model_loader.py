"""Tests for model artifact loading, missing files, and strict checkpoint validation."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.model_loader import load_model_bundle


def _torch_runtime_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def test_missing_artifact_directory_fails_cleanly(tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    bundle = load_model_bundle(missing_dir)

    assert bundle.model_loaded is False
    assert bundle.inference_ready is False
    assert bundle.model is None
    assert "not found" in (bundle.error_detail or "").lower()


def test_missing_saved_weights_file_fails_cleanly(tmp_path):
    config_data = {
        "architecture": "ANN",
        "hidden1": 256,
        "hidden2": 128,
        "num_classes": 10,
        "input_shape": [1, 28, 28],
        "mean": 0.1307,
        "std": 0.3081,
    }
    (tmp_path / "config.json").write_text(json.dumps(config_data), encoding="utf-8")

    bundle = load_model_bundle(tmp_path)
    assert bundle.model_loaded is False
    assert bundle.inference_ready is False
    assert "saved_model.pth" in (bundle.error_detail or "")


def test_weight_mismatch_is_never_silently_ignored(tmp_path, monkeypatch):
    config_data = {
        "architecture": "ANN",
        "hidden1": 256,
        "hidden2": 128,
        "num_classes": 10,
        "input_shape": [1, 28, 28],
        "mean": 0.1307,
        "std": 0.3081,
    }
    (tmp_path / "config.json").write_text(json.dumps(config_data), encoding="utf-8")
    (tmp_path / "saved_model.pth").write_bytes(b"stub")

    class FakeModel:
        def load_state_dict(self, state_dict, strict=True):
            assert strict is True
            raise RuntimeError("Missing key(s) in state_dict: 'net.1.weight'")

        def to(self, device):
            return self

        def eval(self):
            return self

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        load=lambda *args, **kwargs: {"wrong.key": 1},
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    bundle = load_model_bundle(tmp_path, model_factory=lambda cfg: FakeModel())
    assert bundle.model_loaded is False
    assert bundle.inference_ready is False
    assert "strictly match" in (bundle.error_detail or "")


@pytest.mark.skipif(
    not _torch_runtime_available(),
    reason="PyTorch native runtime DLL is blocked or unavailable in this Python environment.",
)
def test_real_saved_model_loads_with_strict_matching():
    real_dir = Path(r"D:\Model\MNIST_ann\outputs")
    bundle = load_model_bundle(real_dir)

    assert bundle.model_loaded is True, bundle.error_detail
    assert bundle.inference_ready is True, bundle.error_detail
    assert bundle.error_detail is None
    assert bundle.device in ("cpu", "cuda")
    assert bundle.config is not None
    assert bundle.config.hidden1 == 256
    assert bundle.config.hidden2 == 128
    assert bundle.config.num_classes == 10
    assert bundle.model is not None
    assert bundle.model.training is False
    assert sum(p.numel() for p in bundle.model.parameters()) == 235_146
