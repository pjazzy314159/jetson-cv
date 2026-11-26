"""ROI polygon to classifier-crop geometry (Phase 4.6B, Python 3.6 compatible).

Camera-independent transformation implementing the CNR-EXT training geometry
reconstructed in Phase 4.6A.1:

    validated ROI polygon (normalized)  ->  axis-aligned pixel rectangle
    ->  BGR crop  ->  aspect-preserving resize, longer side 150 px
    ->  ``jetson_cv.runtime.smallcnn.preprocess_crop`` (unchanged)

Evidence for this rule (Phase 4.6A.1, read-only audit):

- All 18,982 evaluated CNR-EXT patches had dimensions exactly equal to
  ``round(side * 150 / max(W, H))`` for their annotation box, with zero
  mismatches, i.e. crops are the axis-aligned annotation box resized so the
  longer side is 150 px, preserving aspect ratio.
- Nine full-frame-to-patch comparisons across four cameras and three days put
  the unconstrained global template-match optimum within 0.51 px of the
  predicted rectangle, and a box-scale sweep from 0.8x to 1.2x peaked at
  exactly 1.0x, i.e. no extra margin is applied.
- No masking, rotation, or perspective rectification was present.

Deliberate limits of that evidence, restated so no caller over-reads it:

- The original authors' extraction source code is **not available**; this
  module is a verified *geometric reconstruction*, not a reproduction of the
  original implementation.
- The original interpolation kernel is **NOT VERIFIED**. ``INTER_LINEAR`` is
  an explicit, documented choice (the same family as the reference Nano
  pipeline), not proven parity.
- ``cls_full.pt`` training provenance is only partially verified, and no
  accuracy claim for a new camera viewpoint follows from this geometry.

Coordinate mapping (deterministic, documented rounding)
------------------------------------------------------
Normalized coordinates follow the ROI schema convention
(``normalized_topleft_xy``): origin top-left, x rightwards, y downwards, and
0.0/1.0 are the frame boundaries. A polygon vertex ``v`` maps to the pixel
coordinate ``floor(v * dim + 0.5)`` — round-half-up, applied identically to
both rectangle edges. This choice is deliberate:

- a decimal-normalized value such as ``0.1 * 1280 = 128.00000000000001`` must
  not become 129, so round-half-up rather than truncation-after-scaling is
  used;
- ``1.0`` maps to ``dim``, which is correct as the *exclusive* end of a
  half-open interval;
- the same rule for both edges keeps the rectangle from silently growing by a
  pixel at one side.

The crop rectangle is the half-open pixel rectangle ``[x0, x1) x [y0, y1)``:
``x1 - x0`` columns are sampled, and a polygon touching the frame edge yields
exactly the frame edge, never an out-of-frame index.

No camera-specific coordinates, masking, rectification, or model code lives
here. ``cv2`` and ``torch`` are imported lazily (never at module import).
"""

import math
import numbers

import numpy as np

from .frame_source import FrameValidationError, validate_frame_image
from .roi import ROISlot

#: Longer-side target for the intermediate classifier crop (CNR-EXT geometry).
MAX_CROP_SIDE = 150

#: Explicit interpolation choice; the original CNR-EXT kernel is not recovered.
CROP_INTERPOLATION_NAME = "INTER_LINEAR"


class CropGeometryError(ValueError):
    """Raised when a ROI cannot produce a valid crop (never silently clipped)."""


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_polygon(polygon):
    """Return the polygon as a list of ``(x, y)`` float tuples.

    Accepts a :class:`~jetson_cv.runtime.roi.ROISlot` or a sequence of
    normalized ``[x, y]`` vertices. Rejects empty/short polygons and any
    coordinate outside ``[0, 1]`` (the schema guarantee), so an out-of-frame
    rectangle can never be produced by accident.
    """
    if isinstance(polygon, ROISlot):
        vertices = polygon.polygon
    else:
        vertices = polygon
    if isinstance(vertices, (str, bytes)) or vertices is None:
        raise CropGeometryError("polygon must be a sequence of [x, y] vertices")
    try:
        points = list(vertices)
    except TypeError:
        raise CropGeometryError(
            "polygon must be a sequence of [x, y] vertices"
        )
    if len(points) < 3:
        raise CropGeometryError(
            "polygon needs at least 3 vertices, got %d" % (len(points),)
        )
    parsed = []
    for index, vertex in enumerate(points):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            raise CropGeometryError(
                "polygon[%d] must be an [x, y] pair, got %r" % (index, vertex)
            )
        x_value, y_value = vertex
        if not _is_finite_number(x_value) or not _is_finite_number(y_value):
            raise CropGeometryError(
                "polygon[%d] must be finite numbers, got %r" % (index, vertex)
            )
        x_value = float(x_value)
        y_value = float(y_value)
        if not (0.0 <= x_value <= 1.0 and 0.0 <= y_value <= 1.0):
            raise CropGeometryError(
                "polygon[%d] must be within [0, 1], got %r" % (index, vertex)
            )
        parsed.append((x_value, y_value))
    return parsed


def _to_pixel(value, dimension, axis_name):
    """Map one normalized coordinate to a pixel edge (round-half-up)."""
    return int(math.floor(value * dimension + 0.5))


def normalized_polygon_to_pixel_bounds(polygon, frame_width, frame_height):
    """Return the axis-aligned pixel bounds ``(x0, y0, x1, y1)``.

    ``x1``/``y1`` are exclusive, giving the half-open rectangle
    ``[x0, x1) x [y0, y1)``. ``polygon`` is a
    :class:`~jetson_cv.runtime.roi.ROISlot` or a sequence of normalized
    ``[x, y]`` vertices. Raises :class:`CropGeometryError` for invalid
    dimensions, invalid polygons, degenerate rectangles, or a rectangle
    outside the frame. Nothing is clipped silently.
    """
    for name, value in (("frame_width", frame_width),
                        ("frame_height", frame_height)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CropGeometryError(
                "%s must be a positive integer, got %r" % (name, value)
            )
    points = _validate_polygon(polygon)
    x_min = min(point[0] for point in points)
    x_max = max(point[0] for point in points)
    y_min = min(point[1] for point in points)
    y_max = max(point[1] for point in points)
    x0 = _to_pixel(x_min, frame_width, "x")
    x1 = _to_pixel(x_max, frame_width, "x")
    y0 = _to_pixel(y_min, frame_height, "y")
    y1 = _to_pixel(y_max, frame_height, "y")
    if x1 <= x0 or y1 <= y0:
        raise CropGeometryError(
            "degenerate crop rectangle x=[%d, %d) y=[%d, %d) for frame %dx%d"
            % (x0, x1, y0, y1, frame_width, frame_height)
        )
    if x0 < 0 or y0 < 0 or x1 > frame_width or y1 > frame_height:
        raise CropGeometryError(
            "crop rectangle x=[%d, %d) y=[%d, %d) lies outside frame %dx%d"
            % (x0, x1, y0, y1, frame_width, frame_height)
        )
    return x0, y0, x1, y1


def slot_pixel_bounds(slot, roi_config):
    """Return pixel bounds for ``slot`` using the config's reference frame.

    Raises :class:`CropGeometryError` when the slot is not a validated
    :class:`~jetson_cv.runtime.roi.ROISlot` or the config lacks a usable
    reference size.
    """
    if not isinstance(slot, ROISlot):
        raise CropGeometryError(
            "slot must be a validated ROISlot, got %r" % (type(slot).__name__,)
        )
    width = getattr(roi_config, "width", None)
    height = getattr(roi_config, "height", None)
    if width is None or height is None:
        raise CropGeometryError("roi_config has no reference frame size")
    return normalized_polygon_to_pixel_bounds(slot, width, height)


def _require_frame(frame):
    try:
        return validate_frame_image(frame)
    except FrameValidationError as exc:
        raise CropGeometryError("invalid BGR frame: %s" % (exc,))


def check_reference_frame(frame, roi_config):
    """Reject a frame whose size differs from the ROI config reference size.

    Normalized coordinates are resolution independent, but the schema records
    the reference frame explicitly; cropping against a differently sized frame
    would silently reinterpret every polygon, so it is an error instead.
    """
    source = _require_frame(frame)
    width = getattr(roi_config, "width", None)
    height = getattr(roi_config, "height", None)
    if width is None or height is None:
        raise CropGeometryError("roi_config has no reference frame size")
    actual = (int(source.shape[1]), int(source.shape[0]))
    if actual != (width, height):
        raise CropGeometryError(
            "frame size %dx%d does not match ROI reference %dx%d"
            % (actual[0], actual[1], width, height)
        )
    return actual


def _as_pixel_index(value, name):
    """Return ``value`` as a built-in ``int`` pixel coordinate, or raise.

    Accepts plain integers and :class:`numbers.Integral` scalars (e.g. NumPy
    integer types), converted to ``int`` so NumPy slicing cannot see an exotic
    index type. Booleans, floats (including NaN/inf), strings, and arbitrary
    objects are rejected here rather than leaking a NumPy ``TypeError``.
    """
    if isinstance(value, bool):
        raise CropGeometryError(
            "%s must be an integer pixel coordinate, got bool %r"
            % (name, value)
        )
    if isinstance(value, numbers.Integral):
        return int(value)
    raise CropGeometryError(
        "%s must be an integer pixel coordinate, got %r"
        % (name, value)
    )


def crop_bounds(frame, bounds):
    """Return the BGR crop for validated ``bounds`` as an independent copy.

    ``bounds`` must be exactly four integer pixel coordinates
    ``(x0, y0, x1, y1)`` describing the half-open rectangle
    ``[x0, x1) x [y0, y1)``. Integral values (including NumPy integers) are
    accepted and converted to ``int``; booleans, floats, strings, wrong-length
    sequences, and non-iterables raise :class:`CropGeometryError`. Negative,
    empty, reversed, or out-of-frame rectangles are rejected the same way.

    The source frame is never mutated and never returned as a view, so callers
    cannot corrupt later frames by writing into a crop.
    """
    source = _require_frame(frame)
    if isinstance(bounds, (str, bytes)):
        raise CropGeometryError(
            "bounds must be (x0, y0, x1, y1), got %r" % (bounds,)
        )
    try:
        values = list(bounds)
    except TypeError:
        raise CropGeometryError(
            "bounds must be (x0, y0, x1, y1), got %r" % (bounds,)
        )
    if len(values) != 4:
        raise CropGeometryError(
            "bounds must be (x0, y0, x1, y1), got %d value(s): %r"
            % (len(values), values)
        )
    x0, y0, x1, y1 = [
        _as_pixel_index(value, name)
        for value, name in zip(values, ("x0", "y0", "x1", "y1"))
    ]
    height, width = source.shape[0], source.shape[1]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise CropGeometryError(
            "crop rectangle %r lies outside frame %dx%d"
            % ((x0, y0, x1, y1), width, height)
        )
    return np.array(source[y0:y1, x0:x1], copy=True)


def resize_max_side(image, max_side=MAX_CROP_SIDE):
    """Resize preserving aspect ratio so the longer side is ``max_side``.

    Both resized dimensions are computed with round-half-up and clamped to at
    least one pixel; the longer side is exactly ``max_side``. An image already
    that size is returned as an independent contiguous copy without an
    unnecessary resampling pass. ``INTER_LINEAR`` is used explicitly (the
    original CNR-EXT kernel is not recovered).
    """
    source = _require_frame(image)
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side <= 0:
        raise CropGeometryError(
            "max_side must be a positive integer, got %r" % (max_side,)
        )
    height, width = int(source.shape[0]), int(source.shape[1])
    longer = max(height, width)
    if longer == max_side:
        # No resampling, but the documented independent-copy contract still
        # holds: ``np.array(..., copy=True)`` always allocates.
        return np.array(source, copy=True, order="C")
    scale = float(max_side) / float(longer)
    new_width = int(math.floor(width * scale + 0.5))
    new_height = int(math.floor(height * scale + 0.5))
    new_width = max(1, min(new_width, max_side))
    new_height = max(1, min(new_height, max_side))
    if width >= height:
        new_width = max_side
    else:
        new_height = max_side
    try:
        import cv2
    except ImportError as exc:
        raise CropGeometryError("OpenCV is required to crop ROIs: %s" % (exc,))
    interpolation = getattr(cv2, CROP_INTERPOLATION_NAME)
    resized = cv2.resize(
        source, (new_width, new_height), interpolation=interpolation
    )
    return np.ascontiguousarray(resized)


def crop_slot(frame, slot, roi_config):
    """Crop ``slot`` from ``frame`` at reference resolution (no resize)."""
    check_reference_frame(frame, roi_config)
    return crop_bounds(frame, slot_pixel_bounds(slot, roi_config))


def roi_to_classifier_crop(frame, slot, roi_config, max_side=MAX_CROP_SIDE):
    """Full ROI -> classifier-crop chain: bbox crop, max-side resize.

    Returns a BGR ``uint8`` array whose longer side is exactly ``max_side``
    (150 by default), preserving aspect ratio, ready for
    :func:`jetson_cv.runtime.smallcnn.preprocess_crop`. The source frame is
    never mutated.
    """
    return resize_max_side(crop_slot(frame, slot, roi_config), max_side)
