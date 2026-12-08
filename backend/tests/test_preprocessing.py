"""Tests for MNIST-compatible PNG decoding and normalization preprocessing."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.preprocessing import (
    ImagePreprocessingError,
    decode_base64_png,
    preprocess_base64_image,
)


def _make_png_base64(size=(28, 28), mode="L", fill=0, draw_pixel=None, with_prefix=False) -> str:
    img = Image.new(mode, size, color=fill)
    if draw_pixel is not None:
        x, y, val = draw_pixel
        img.putpixel((x, y), val)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}" if with_prefix else b64


def test_raw_base64_and_data_url_produce_identical_normalized_tensors():
    raw_b64 = _make_png_base64(fill=0, draw_pixel=(14, 14, 255), with_prefix=False)
    data_url = f"data:image/png;base64,{raw_b64}"

    arr_raw = preprocess_base64_image(raw_b64)
    arr_url = preprocess_base64_image(data_url)

    assert arr_raw.shape == (1, 1, 28, 28)
    assert arr_raw.dtype == np.float32
    np.testing.assert_allclose(arr_raw, arr_url, rtol=1e-6, atol=1e-6)


def test_normalization_and_polarity_match_mnist_config():
    # White stroke (255) on black background (0), normalized once with mean=0.1307, std=0.3081
    b64 = _make_png_base64(fill=0, draw_pixel=(5, 7, 255))
    tensor = preprocess_base64_image(b64, mean=0.1307, std=0.3081)

    expected_bg = (0.0 - 0.1307) / 0.3081
    expected_fg = (1.0 - 0.1307) / 0.3081

    assert np.isclose(tensor[0, 0, 0, 0], expected_bg, atol=1e-5)
    assert np.isclose(tensor[0, 0, 7, 5], expected_fg, atol=1e-5)


def test_rgba_28x28_png_converts_cleanly_to_grayscale():
    b64 = _make_png_base64(mode="RGBA", fill=(0, 0, 0, 255), draw_pixel=(10, 12, (255, 255, 255, 255)))
    tensor = preprocess_base64_image(b64)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor[0, 0, 12, 10] > tensor[0, 0, 0, 0]


def test_transparent_rgba_pixels_composite_onto_black_background():
    # Cell 10 convention: transparent pixels (even with RGB=255, A=0) composite onto black (0,0,0,255)
    b64 = _make_png_base64(
        mode="RGBA",
        fill=(255, 255, 255, 0),
        draw_pixel=(14, 14, (255, 255, 255, 255)),
    )
    tensor = preprocess_base64_image(b64, mean=0.1307, std=0.3081)

    expected_bg = (0.0 - 0.1307) / 0.3081
    expected_fg = (1.0 - 0.1307) / 0.3081

    assert np.isclose(tensor[0, 0, 0, 0], expected_bg, atol=1e-5)
    assert np.isclose(tensor[0, 0, 14, 14], expected_fg, atol=1e-5)


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "   ",
        "not-valid-base64!!!",
        "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
        "data:image/png;notbase64,abc",
    ],
)
def test_invalid_base64_or_mime_rejected(bad_payload):
    with pytest.raises(ImagePreprocessingError) as exc_info:
        decode_base64_png(bad_payload)
    assert exc_info.value.status_code == 400


def test_non_png_binary_rejected():
    img = Image.new("L", (28, 28), color=0)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpg_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    with pytest.raises(ImagePreprocessingError, match="Expected PNG"):
        decode_base64_png(jpg_b64)


def test_wrong_dimensions_rejected():
    b64 = _make_png_base64(size=(32, 32), fill=0)
    with pytest.raises(ImagePreprocessingError, match="Expected 28x28"):
        preprocess_base64_image(b64)


def test_oversized_payload_rejected_with_413():
    oversized = "A" * 300_000
    with pytest.raises(ImagePreprocessingError) as exc_info:
        decode_base64_png(oversized, max_base64_length=262_144)
    assert exc_info.value.status_code == 413
