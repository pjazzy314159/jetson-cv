"""Frozen B2 32x32 signal tests (synthetic BGR crops only)."""

import numpy as np
import pytest

from jetson_cv.runtime.b2 import (
    B2_SIGNAL_SIZE,
    B2InputError,
    compute_b2_signal,
)


def constant_bgr(value, size=B2_SIGNAL_SIZE):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR crop."""
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_signal_shape_dtype_and_scale_are_pinned():
    signal = compute_b2_signal(constant_bgr(255))
    assert signal.shape == (32, 32)
    assert signal.dtype == np.float32
    assert float(signal.min()) == 255.0
    assert float(signal.max()) == 255.0


def test_signal_uses_opencv_bgr2gray_not_plain_average():
    # Pure blue in BGR -> OpenCV luma contribution 0.114 * 255 = 29.07 -> 29.
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    crop[:, :, 0] = 255
    signal = compute_b2_signal(crop)
    assert float(signal[0, 0]) == pytest.approx(29.0)


def test_signal_is_not_normalized():
    signal = compute_b2_signal(constant_bgr(200))
    assert float(signal.mean()) == pytest.approx(200.0)


def test_explicit_inter_linear_matches_opencv_default_resize():
    """Pin the explicit filter to the verified Nano 4.1.1 default behavior."""
    import cv2

    # High-frequency gradient so interpolation choice is observable.
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            crop[y, x, :] = (x * 4) % 256
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    default_signal = cv2.resize(gray, (32, 32)).astype(np.float32)
    explicit_signal = compute_b2_signal(crop)
    np.testing.assert_array_equal(explicit_signal, default_signal)


def test_interpolation_choice_is_observable_on_checkerboard():
    import cv2

    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    crop[::2, ::2, :] = 255
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    nearest = cv2.resize(
        gray, (32, 32), interpolation=cv2.INTER_NEAREST
    ).astype(np.float32)
    linear = compute_b2_signal(crop)
    assert not np.array_equal(linear, nearest)


def test_signal_is_deterministic_and_does_not_mutate_crop():
    crop = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    original = crop.copy()
    first = compute_b2_signal(crop)
    second = compute_b2_signal(crop)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(crop, original)


@pytest.mark.parametrize(
    "crop",
    [
        None,
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 4), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
        np.zeros((0, 32, 3), dtype=np.uint8),
        np.zeros((32, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_crops_are_rejected(crop):
    with pytest.raises(B2InputError):
        compute_b2_signal(crop)
