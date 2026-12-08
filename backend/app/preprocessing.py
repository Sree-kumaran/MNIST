"""MNIST-compatible image decoding and normalization preprocessing (Cell 0 & Cell 10)."""

from __future__ import annotations

import base64
import binascii
import io
import re
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

DATA_URL_PATTERN = re.compile(r"^data:(?P<mime>[a-zA-Z0-9.+/-]+);base64,(?P<data>.+)$", re.DOTALL)
DEFAULT_MAX_BASE64_LEN = 262_144  # 256 KB upper bound for a 28x28 PNG base64 string
DEFAULT_MAX_RAW_BYTES = 196_608   # 192 KB decoded ceiling


class ImagePreprocessingError(ValueError):
    """Raised when an incoming image payload cannot be decoded or fails validation."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def decode_base64_png(
    image_payload: str,
    *,
    max_base64_length: int = DEFAULT_MAX_BASE64_LEN,
) -> Image.Image:
    """
    Safely decode a raw base64 string or data URL into a verified PIL Image.

    Validates payload size, optional MIME prefix, base64 encoding, and PNG container integrity.
    """
    if not isinstance(image_payload, str):
        raise ImagePreprocessingError("Image payload must be a base64-encoded string.")

    stripped = image_payload.strip()
    if not stripped:
        raise ImagePreprocessingError("Image payload is empty.")

    if len(stripped) > max_base64_length:
        raise ImagePreprocessingError(
            f"Image payload exceeds maximum allowed size ({max_base64_length} characters).",
            status_code=413,
        )

    b64_data = stripped
    match = DATA_URL_PATTERN.match(stripped)
    if match:
        mime = match.group("mime").lower()
        if mime != "image/png":
            raise ImagePreprocessingError(
                f"Unsupported image MIME type '{mime}'. Expected 'image/png'."
            )
        b64_data = match.group("data").strip()
    elif stripped.lower().startswith("data:"):
        raise ImagePreprocessingError("Malformed image data URL. Expected 'data:image/png;base64,...'.")

    try:
        raw_bytes = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImagePreprocessingError("Invalid base64 image encoding.") from exc

    if not raw_bytes:
        raise ImagePreprocessingError("Decoded image payload is empty.")

    if len(raw_bytes) > DEFAULT_MAX_RAW_BYTES:
        raise ImagePreprocessingError(
            "Decoded image exceeds maximum allowed byte size for 28x28 input.",
            status_code=413,
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format != "PNG":
                raise ImagePreprocessingError(
                    f"Unsupported image format '{img_format or 'unknown'}'. Expected PNG."
                )
            img.load()
            return img.copy()
    except ImagePreprocessingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImagePreprocessingError("Could not decode PNG image data.") from exc


def preprocess_pil_image(
    image: Image.Image,
    *,
    expected_size: Tuple[int, int] = (28, 28),
    mean: float = 0.1307,
    std: float = 0.3081,
) -> np.ndarray:
    """
    Convert a verified 28x28 PIL Image into a normalized float32 array (1, 1, 28, 28).

    Matches MNIST.ipynb Cell 0 and Cell 10 preprocessing:
    - Expects white digit on black background; does not invert polarity.
    - Converts image to RGBA, composites onto an opaque black (0, 0, 0, 255) background,
      and converts to single-channel grayscale ('L').
    - Converts uint8 pixels [0, 255] to float32 [0.0, 1.0].
    - Normalizes once using (pixel - mean) / std from config.json.
    - Reshapes to (1, 1, 28, 28).
    """
    if std <= 0:
        raise ValueError("Normalization standard deviation must be positive.")

    expected_width, expected_height = expected_size
    if image.size != (expected_width, expected_height):
        raise ImagePreprocessingError(
            f"Invalid image dimensions {image.size[0]}x{image.size[1]}. "
            f"Expected {expected_width}x{expected_height} pixels."
        )

    rgba = image.convert("RGBA")
    black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    composited_gray = Image.alpha_composite(black_bg, rgba).convert("L")

    pixels = np.asarray(composited_gray, dtype=np.float32) / np.float32(255.0)
    normalized = (pixels - np.float32(mean)) / np.float32(std)

    return normalized.reshape(1, 1, expected_height, expected_width)


def preprocess_base64_image(
    image_payload: str,
    *,
    expected_size: Tuple[int, int] = (28, 28),
    mean: float = 0.1307,
    std: float = 0.3081,
    max_base64_length: int = DEFAULT_MAX_BASE64_LEN,
) -> np.ndarray:
    """Decode and preprocess a base64 PNG image into a (1, 1, 28, 28) float32 array."""
    pil_image = decode_base64_png(image_payload, max_base64_length=max_base64_length)
    return preprocess_pil_image(
        pil_image,
        expected_size=expected_size,
        mean=mean,
        std=std,
    )
