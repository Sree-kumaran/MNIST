"""Startup model loading layer for DigitMind."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .config import ModelConfig, load_model_config
from .model_definition import ModelArchitectureRuntimeError, build_ann_model


class ModelLoadError(RuntimeError):
    """Raised when model artifacts, runtime dependencies, or weights fail validation."""


@dataclass
class LoadedModelBundle:
    """Runtime container tracking loaded model state or startup failure diagnostics."""

    model: Optional[Any] = None
    config: Optional[ModelConfig] = None
    device: Optional[str] = None
    model_loaded: bool = False
    inference_ready: bool = False
    error_detail: Optional[str] = None


def _import_torch() -> Any:
    """Import PyTorch lazily so OS/environment DLL failures can be reported cleanly."""
    try:
        import torch  # type: ignore

        return torch
    except (ImportError, OSError) as exc:
        raise ModelLoadError(
            f"PyTorch runtime could not be loaded: {exc}"
        ) from exc


def load_model_bundle(
    artifact_dir: Path,
    *,
    model_factory: Optional[Callable[[ModelConfig], Any]] = None,
) -> LoadedModelBundle:
    """
    Load config.json, validate saved_model.pth, construct the ANN, and load trained weights.

    Strictly avoids falling back to random weights or silently ignoring checkpoint mismatches.
    """
    resolved_dir = Path(artifact_dir)
    config_path = resolved_dir / "config.json"
    weights_path = resolved_dir / "saved_model.pth"

    try:
        config = load_model_config(config_path)

        if not weights_path.exists():
            raise FileNotFoundError(f"Trained weights file not found: {weights_path}")

        factory = model_factory or build_ann_model
        model = factory(config)

        torch = _import_torch()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
        except TypeError:
            # Compatibility fallback for older PyTorch releases lacking weights_only
            checkpoint = torch.load(weights_path, map_location=device)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to deserialize checkpoint {weights_path}: {exc}"
            ) from exc

        # Extract state_dict if wrapped in a dictionary, without assuming full model object
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ModelLoadError(
                f"Unexpected checkpoint object type {type(checkpoint).__name__} in {weights_path}; "
                "expected a PyTorch state_dict dictionary."
            )

        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise ModelLoadError(
                f"Checkpoint weights in {weights_path} do not strictly match the ANN architecture: {exc}"
            ) from exc

        model.to(device)
        model.eval()

        return LoadedModelBundle(
            model=model,
            config=config,
            device=device,
            model_loaded=True,
            inference_ready=True,
            error_detail=None,
        )

    except (FileNotFoundError, ValueError, ModelArchitectureRuntimeError, ModelLoadError) as exc:
        return LoadedModelBundle(
            model=None,
            config=None,
            device=None,
            model_loaded=False,
            inference_ready=False,
            error_detail=str(exc),
        )
    except Exception as exc:
        return LoadedModelBundle(
            model=None,
            config=None,
            device=None,
            model_loaded=False,
            inference_ready=False,
            error_detail=f"Unexpected model initialization error: {exc}",
        )
