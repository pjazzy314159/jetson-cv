"""ROI-to-crop geometry tests (Phase 4.6B).

Synthetic fixtures only: no CNR-EXT images, no camera, no CUDA, no torch
model weights. Images are labelled SYNTHETIC_TEST_FIXTURE arrays.
"""

import numpy as np
import pytest

from jetson_cv.runtime.cropping import (
    MAX_CROP_SIDE,
    CropGeometryError,
    crop_bounds,
    crop_slot,
    check_reference_frame,
    normalized_polygon_to_pixel_bounds,
    resize_max_side,
    roi_to_classifier_crop,
    slot_pixel_bounds,
)
from jetson_cv.runtime.roi import parse_roi_config

FRAME_W = 1280
FRAME_H = 720


def frame(value=64, height=FRAME_H, width=FRAME_W):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def patterned_frame(height=FRAME_H, width=FRAME_W):
    """SYNTHETIC_TEST_FIXTURE: deterministic non-uniform BGR frame."""
    rows = np.arange(height, dtype=np.uint16).reshape(height, 1, 1)
    cols = np.arange(width, dtype=np.uint16).reshape(1, width, 1)
    base = ((rows * 7 + cols * 3) % 251).astype(np.uint8)
    return np.dstack([base, np.flipud(base), np.fliplr(base)])


def config_for(polygon, width=FRAME_W, height=FRAME_H, slot_id="A1"):
    return parse_roi_config({
        "schema_version": 1,
        "camera_id": "camera-test",
        "reference_frame": {"width": width, "height": height},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [{"slot_id": slot_id, "polygon": polygon}],
    })


def px_polygon(x, y, width, height):
    """SYNTHETIC_TEST_FIXTURE: normalized polygon for an exact pixel rectangle."""
    return [
        [x / float(FRAME_W), y / float(FRAME_H)],
        [(x + width) / float(FRAME_W), y / float(FRAME_H)],
        [(x + width) / float(FRAME_W), (y + height) / float(FRAME_H)],
        [x / float(FRAME_W), (y + height) / float(FRAME_H)],
    ]


def square_polygon():
    """Pixel-square ROI: 320x320 at (320, 180)."""
    return px_polygon(320, 180, 320, 320)


def wide_polygon():
    """Wide ROI: 800x200 at (128, 260)."""
    return px_polygon(128, 260, 800, 200)


def tall_polygon():
    """Tall ROI: 200x500 at (540, 60)."""
    return px_polygon(540, 60, 200, 500)


def test_square_roi_produces_150x150_crop():
    cfg = config_for(square_polygon())
    out = roi_to_classifier_crop(frame(), cfg.slot("A1"), cfg)
    assert out.shape == (150, 150, 3)


def test_wide_roi_produces_150_by_n_crop():
    cfg = config_for(wide_polygon())
    out = roi_to_classifier_crop(frame(), cfg.slot("A1"), cfg)
    assert out.shape[1] == 150
    assert out.shape[0] < 150


def test_tall_roi_produces_n_by_150_crop():
    cfg = config_for(tall_polygon())
    out = roi_to_classifier_crop(frame(), cfg.slot("A1"), cfg)
    assert out.shape[0] == 150
    assert out.shape[1] < 150


@pytest.mark.parametrize("builder", [square_polygon, wide_polygon, tall_polygon])
def test_aspect_ratio_is_preserved(builder):
    polygon = builder()
    cfg = config_for(polygon)
    x0, y0, x1, y1 = slot_pixel_bounds(cfg.slot("A1"), cfg)
    out = roi_to_classifier_crop(frame(), cfg.slot("A1"), cfg)
    source_aspect = (x1 - x0) / float(y1 - y0)
    crop_aspect = out.shape[1] / float(out.shape[0])
    assert crop_aspect == pytest.approx(source_aspect, rel=0.02)


def test_bounds_conversion_is_deterministic():
    cfg_a = config_for(square_polygon())
    cfg_b = config_for(square_polygon())
    first = slot_pixel_bounds(cfg_a.slot("A1"), cfg_a)
    second = slot_pixel_bounds(cfg_b.slot("A1"), cfg_b)
    assert first == second
    assert first == (320, 180, 640, 500)


def test_integer_aligned_edges_do_not_expand_by_one_pixel():
    # 0.1 * 1280 == 128.00000000000001 and 0.3 * 1280 == 384.00000000000006
    bounds = normalized_polygon_to_pixel_bounds(
        [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]], 1280, 720
    )
    assert bounds == (128, 72, 384, 216)
    assert bounds[2] - bounds[0] == 256
    assert bounds[3] - bounds[1] == 144


def test_roi_touching_all_frame_edges_covers_frame():
    cfg = config_for([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    bounds = slot_pixel_bounds(cfg.slot("A1"), cfg)
    assert bounds == (0, 0, FRAME_W, FRAME_H)
    out = crop_slot(frame(), cfg.slot("A1"), cfg)
    assert out.shape == (FRAME_H, FRAME_W, 3)


@pytest.mark.parametrize("polygon", [
    [[0.0, 0.2], [0.2, 0.2], [0.2, 0.4], [0.0, 0.4]],   # left edge
    [[0.8, 0.2], [1.0, 0.2], [1.0, 0.4], [0.8, 0.4]],   # right edge
    [[0.2, 0.0], [0.4, 0.0], [0.4, 0.2], [0.2, 0.2]],   # top edge
    [[0.2, 0.8], [0.4, 0.8], [0.4, 1.0], [0.2, 1.0]],   # bottom edge
])
def test_roi_touching_single_edge_is_not_out_of_frame(polygon):
    cfg = config_for(polygon)
    bounds = slot_pixel_bounds(cfg.slot("A1"), cfg)
    assert 0 <= bounds[0] < bounds[2] <= FRAME_W
    assert 0 <= bounds[1] < bounds[3] <= FRAME_H
    assert crop_slot(frame(), cfg.slot("A1"), cfg).shape[2] == 3


def test_reference_frame_mismatch_is_rejected():
    cfg = config_for(square_polygon(), width=640, height=360)
    with pytest.raises(CropGeometryError) as exc_info:
        check_reference_frame(frame(), cfg)
    assert "does not match ROI reference" in str(exc_info.value)
    with pytest.raises(CropGeometryError):
        crop_slot(frame(), cfg.slot("A1"), cfg)


def test_degenerate_bounding_box_is_rejected():
    # A zero-width polygon collapses to no pixels at 1280 px.
    thin = [[0.5000, 0.2], [0.5001, 0.2], [0.5001, 0.4], [0.5000, 0.4]]
    with pytest.raises(CropGeometryError) as exc_info:
        normalized_polygon_to_pixel_bounds(thin, 1280, 720)
    assert "degenerate crop rectangle" in str(exc_info.value)


def test_empty_or_short_polygon_is_rejected():
    for bad in ([], [[0.1, 0.1]], [[0.1, 0.1], [0.2, 0.2]]):
        with pytest.raises(CropGeometryError):
            normalized_polygon_to_pixel_bounds(bad, 1280, 720)


def test_out_of_range_polygon_is_rejected():
    with pytest.raises(CropGeometryError):
        normalized_polygon_to_pixel_bounds(
            [[-0.1, 0.1], [0.2, 0.1], [0.2, 0.2]], 1280, 720
        )
    with pytest.raises(CropGeometryError):
        normalized_polygon_to_pixel_bounds(
            [[0.1, 0.1], [1.2, 0.1], [0.2, 0.2]], 1280, 720
        )


@pytest.mark.parametrize("bad", [
    None,
    np.zeros((10, 10), dtype=np.uint8),                # 2-D
    np.zeros((10, 10, 4), dtype=np.uint8),             # 4 channels
    np.zeros((10, 10, 3), dtype=np.float32),           # wrong dtype
    np.zeros((0, 10, 3), dtype=np.uint8),              # empty
])
def test_invalid_image_input_is_rejected(bad):
    with pytest.raises(CropGeometryError):
        crop_bounds(bad, (0, 0, 2, 2))


@pytest.mark.parametrize("dims", [(0, 720), (-1280, 720), (1280, 0),
                                  ("1280", 720), (1280, 720.0), (True, 720)])
def test_invalid_frame_dimensions_are_rejected(dims):
    with pytest.raises(CropGeometryError):
        normalized_polygon_to_pixel_bounds(square_polygon(), dims[0], dims[1])


def test_source_frame_is_not_mutated():
    source = patterned_frame()
    before = source.copy()
    cfg = config_for(square_polygon())
    crop = roi_to_classifier_crop(source, cfg.slot("A1"), cfg)
    crop[:] = 0  # writing into the crop must not reach the frame
    assert np.array_equal(source, before)


def test_output_is_bgr_uint8_and_contiguous():
    cfg = config_for(wide_polygon())
    source = patterned_frame()
    out = roi_to_classifier_crop(source, cfg.slot("A1"), cfg)
    assert out.dtype == np.uint8
    assert out.ndim == 3 and out.shape[2] == 3
    assert out.flags["C_CONTIGUOUS"]
    # Resizing must not permute channels: per-channel means stay in the same
    # order as the source rectangle.
    x0, y0, x1, y1 = slot_pixel_bounds(cfg.slot("A1"), cfg)
    raw = source[y0:y1, x0:x1]
    assert out.reshape(-1, 3).mean(axis=0) == pytest.approx(
        raw.reshape(-1, 3).mean(axis=0), rel=0.02
    )


def test_crop_preserves_channel_order_of_source():
    source = np.zeros((720, 1280, 3), dtype=np.uint8)
    source[:, :, 0] = 10   # blue
    source[:, :, 1] = 120  # green
    source[:, :, 2] = 250  # red
    cfg = config_for(square_polygon())
    out = roi_to_classifier_crop(source, cfg.slot("A1"), cfg)
    means = out.reshape(-1, 3).mean(axis=0)
    assert means[0] == pytest.approx(10, abs=1e-6)
    assert means[1] == pytest.approx(120, abs=1e-6)
    assert means[2] == pytest.approx(250, abs=1e-6)


def test_already_150_long_side_is_not_resampled():
    cfg = config_for([[0.0, 0.0], [150.0 / 1280, 0.0],
                      [150.0 / 1280, 150.0 / 720], [0.0, 150.0 / 720]])
    source = patterned_frame()
    crop = crop_slot(source, cfg.slot("A1"), cfg)
    assert max(crop.shape[:2]) == 150
    resized = resize_max_side(crop)
    assert resized.shape[:2] == crop.shape[:2]
    assert np.array_equal(resized, np.ascontiguousarray(crop))


def test_no_resize_path_returns_independent_contiguous_copy():
    # Regression: np.ascontiguousarray() returned the same buffer for an
    # already-contiguous input, violating the independent-copy contract.
    source = np.zeros((40, 150, 3), dtype=np.uint8)
    source[:, :, 0] = 7
    source[:, :, 1] = 9
    source[:, :, 2] = 11
    out = resize_max_side(source)
    assert out.shape == source.shape
    assert np.array_equal(out, source)
    assert out.dtype == source.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(out, source)


def test_mutating_no_resize_output_does_not_touch_source():
    source = patterned_frame(height=150, width=150)
    before = source.copy()
    out = resize_max_side(source)
    out[:] = 0
    assert np.array_equal(source, before)
    assert int(out.sum()) == 0


def test_roi_chain_output_is_independent_of_frame():
    cfg = config_for([[0.0, 0.0], [150.0 / 1280, 0.0],
                      [150.0 / 1280, 150.0 / 720], [0.0, 150.0 / 720]])
    source = patterned_frame()
    before = source.copy()
    out = roi_to_classifier_crop(source, cfg.slot("A1"), cfg)
    assert out.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(out, source)
    out[:] = 0
    assert np.array_equal(source, before)


def test_resize_never_produces_zero_dimension():
    tiny = np.zeros((1, 400, 3), dtype=np.uint8)
    out = resize_max_side(tiny)
    assert out.shape[1] == MAX_CROP_SIDE
    assert out.shape[0] >= 1


def test_crop_chain_feeds_smallcnn_preprocessing():
    from jetson_cv.runtime.smallcnn import preprocess_crop

    for polygon in (square_polygon(), wide_polygon(), tall_polygon()):
        cfg = config_for(polygon)
        crop = roi_to_classifier_crop(patterned_frame(), cfg.slot("A1"), cfg)
        tensor = preprocess_crop(crop)
        assert tensor.shape == (1, 3, 128, 128)
        assert tensor.dtype == np.float32
        assert tensor.flags["C_CONTIGUOUS"]
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0


def test_max_crop_side_constant_matches_evidence():
    assert MAX_CROP_SIDE == 150


def test_bounds_must_be_four_values():
    with pytest.raises(CropGeometryError):
        crop_bounds(frame(), (0, 0, 10))
    with pytest.raises(CropGeometryError):
        crop_bounds(frame(), (0, 0, FRAME_W + 1, 10))


@pytest.mark.parametrize("bad", [
    (1.0, 0, 5, 5),          # float x0
    (0, 0, 5, 5.5),          # float y1
    (True, 0, 5, 5),         # bool x0
    (0, 0, False, 5),        # bool x1
    ("0", 0, 5, 5),          # string
    (float("nan"), 0, 5, 5),
    (float("inf"), 0, 5, 5),
    (None, 0, 5, 5),
    (0, 0, 5),               # too short
    (0, 0, 5, 5, 6),         # too long
    "abcd",                  # not a sequence of numbers
    None,                    # not iterable
    42,                      # not iterable
])
def test_invalid_bounds_types_raise_crop_geometry_error(bad):
    with pytest.raises(CropGeometryError):
        crop_bounds(frame(), bad)


def test_numpy_integer_bounds_are_accepted():
    source = patterned_frame()
    bounds = (np.int64(10), np.int32(20), np.int64(60), np.int32(80))
    crop = crop_bounds(source, bounds)
    assert crop.shape == (60, 50, 3)
    assert np.array_equal(crop, source[20:80, 10:60])
    assert isinstance(crop, np.ndarray)


@pytest.mark.parametrize("bad", [
    (-1, 0, 5, 5),
    (0, -5, 5, 5),
    (5, 0, 5, 5),            # empty width
    (0, 5, 5, 5),            # empty height
    (10, 0, 5, 5),           # reversed width
    (0, 10, 5, 5),           # reversed height
    (0, 0, FRAME_W + 1, 5),  # beyond right edge
    (0, 0, 5, FRAME_H + 1),  # beyond bottom edge
])
def test_out_of_frame_or_degenerate_bounds_are_rejected(bad):
    with pytest.raises(CropGeometryError):
        crop_bounds(frame(), bad)


def test_full_frame_bounds_are_valid():
    source = frame()
    crop = crop_bounds(source, (0, 0, FRAME_W, FRAME_H))
    assert crop.shape == (FRAME_H, FRAME_W, 3)


def test_roi_slot_and_raw_polygon_agree():
    cfg = config_for(square_polygon())
    slot_bounds = slot_pixel_bounds(cfg.slot("A1"), cfg)
    raw_bounds = normalized_polygon_to_pixel_bounds(
        square_polygon(), FRAME_W, FRAME_H
    )
    assert slot_bounds == raw_bounds


def test_crop_pixels_match_numpy_slice_exactly():
    source = patterned_frame()
    cfg = config_for(square_polygon())
    crop = crop_slot(source, cfg.slot("A1"), cfg)
    x0, y0, x1, y1 = slot_pixel_bounds(cfg.slot("A1"), cfg)
    assert crop.shape == (y1 - y0, x1 - x0, 3)
    assert np.array_equal(crop, source[y0:y1, x0:x1])


def test_crop_is_independent_of_source_buffer():
    source = patterned_frame()
    cfg = config_for(square_polygon())
    crop = crop_slot(source, cfg.slot("A1"), cfg)
    assert not np.shares_memory(crop, source)
