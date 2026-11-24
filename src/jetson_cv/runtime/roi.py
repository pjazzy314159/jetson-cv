"""Versioned ROI configuration schema and validator (v1).

Coordinate convention (v1): ``normalized_topleft_xy``.

- x grows to the right, y grows downward (top-left frame origin),
- every coordinate is normalized to the reference frame: 0.0 is the left/top
  edge and 1.0 is the right/bottom edge,
- coordinates outside ``[0, 1]`` are rejected.

The config records the reference frame size so normalized coordinates remain
unambiguous, but this module does not crop, mask, or resample anything. The
classifier crop geometry is intentionally untouched in this phase.

Layout (strict keys; unknown keys are rejected so typos are visible)::

    {
      "schema_version": 1,
      "camera_id": "camera-0",
      "reference_frame": {"width": 1280, "height": 720},
      "coordinate_convention": "normalized_topleft_xy",
      "slots": [
        {
          "slot_id": "A1",
          "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5], [0.1, 0.5]]
        }
      ]
    }

No real parking-slot coordinates are supplied by this module. Polygons in
tests are synthetic fixtures.

Python 3.6 compatible on purpose; keep this module free of camera, torch, and
other optional imports.
"""

import io
import json
import math

ROI_SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (ROI_SCHEMA_VERSION,)
COORDINATE_CONVENTION = "normalized_topleft_xy"
SUPPORTED_COORDINATE_CONVENTIONS = (COORDINATE_CONVENTION,)

_AREA_EPSILON = 1e-12
_TOP_LEVEL_KEYS = frozenset(
    (
        "schema_version",
        "camera_id",
        "reference_frame",
        "coordinate_convention",
        "slots",
    )
)
_REFERENCE_FRAME_KEYS = frozenset(("width", "height"))
_SLOT_KEYS = frozenset(("slot_id", "polygon"))


class ROIConfigError(ValueError):
    """Raised when an ROI config is invalid; carries every problem found."""

    def __init__(self, problems):
        self.problems = tuple(problems)
        ValueError.__init__(
            self, "invalid ROI config: " + "; ".join(self.problems)
        )


class ROISlot(object):
    """One validated slot: a unique ID plus normalized polygon vertices."""

    __slots__ = ("slot_id", "polygon", "area")

    def __init__(self, slot_id, polygon, area):
        self.slot_id = slot_id
        self.polygon = tuple(polygon)
        self.area = area

    def __repr__(self):
        return "ROISlot(slot_id=%r, vertices=%d, area=%r)" % (
            self.slot_id,
            len(self.polygon),
            self.area,
        )


class ROIConfig(object):
    """Validated, immutable-by-convention ROI configuration."""

    __slots__ = (
        "schema_version",
        "camera_id",
        "width",
        "height",
        "coordinate_convention",
        "slots",
    )

    def __init__(
        self,
        schema_version,
        camera_id,
        width,
        height,
        coordinate_convention,
        slots,
    ):
        self.schema_version = schema_version
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.coordinate_convention = coordinate_convention
        self.slots = tuple(slots)

    @property
    def slot_ids(self):
        return tuple(slot.slot_id for slot in self.slots)

    def slot(self, slot_id):
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        raise KeyError("unknown slot_id %r" % (slot_id,))

    def __repr__(self):
        return (
            "ROIConfig(schema_version=%r, camera_id=%r, reference=%dx%d, "
            "slots=%d)"
            % (
                self.schema_version,
                self.camera_id,
                self.width,
                self.height,
                len(self.slots),
            )
        )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def _check_unknown_keys(mapping, allowed, where, problems):
    for key in sorted(set(mapping) - set(allowed)):
        problems.append("%s: unknown key %r" % (where, key))


def _parse_reference_size(data, problems):
    raw = data.get("reference_frame")
    if not isinstance(raw, dict):
        problems.append("reference_frame must be an object with width/height")
        return None, None
    _check_unknown_keys(raw, _REFERENCE_FRAME_KEYS, "reference_frame", problems)
    width = raw.get("width")
    height = raw.get("height")
    if not _is_int(width) or width <= 0:
        problems.append(
            "reference_frame.width must be a positive integer, got %r"
            % (width,)
        )
        width = None
    if not _is_int(height) or height <= 0:
        problems.append(
            "reference_frame.height must be a positive integer, got %r"
            % (height,)
        )
        height = None
    return width, height


def _parse_vertex(raw, where, problems):
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        problems.append("%s must be a [x, y] pair, got %r" % (where, raw))
        return None
    point = []
    for axis, value in zip(("x", "y"), raw):
        if not _is_number(value) or not math.isfinite(float(value)):
            problems.append(
                "%s.%s must be a finite number, got %r" % (where, axis, value)
            )
            return None
        number = float(value)
        if number < 0.0 or number > 1.0:
            problems.append(
                "%s.%s must be within [0, 1], got %r"
                % (where, axis, value)
            )
            return None
        point.append(number)
    return (point[0], point[1])


def _signed_area(points):
    total = 0.0
    count = len(points)
    for i in range(count):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % count]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def _cross(origin, a, b):
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (
        a[1] - origin[1]
    ) * (b[0] - origin[0])


def _on_segment(start, point, end):
    return (
        min(start[0], end[0]) - _AREA_EPSILON
        <= point[0]
        <= max(start[0], end[0]) + _AREA_EPSILON
        and min(start[1], end[1]) - _AREA_EPSILON
        <= point[1]
        <= max(start[1], end[1]) + _AREA_EPSILON
    )


def _segments_intersect(p1, p2, p3, p4):
    """True for proper crossings, endpoint touches, and collinear overlap."""
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)
    if ((d1 > _AREA_EPSILON and d2 < -_AREA_EPSILON) or (
        d1 < -_AREA_EPSILON and d2 > _AREA_EPSILON
    )) and (
        (d3 > _AREA_EPSILON and d4 < -_AREA_EPSILON)
        or (d3 < -_AREA_EPSILON and d4 > _AREA_EPSILON)
    ):
        return True
    if abs(d1) <= _AREA_EPSILON and _on_segment(p3, p1, p4):
        return True
    if abs(d2) <= _AREA_EPSILON and _on_segment(p3, p2, p4):
        return True
    if abs(d3) <= _AREA_EPSILON and _on_segment(p1, p3, p2):
        return True
    if abs(d4) <= _AREA_EPSILON and _on_segment(p1, p4, p2):
        return True
    return False


def _has_self_intersection(points):
    count = len(points)
    for i in range(count):
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue  # adjacent edges share an endpoint
            if _segments_intersect(
                points[i],
                points[(i + 1) % count],
                points[j],
                points[(j + 1) % count],
            ):
                return True
    return False


def _parse_slot(raw, index, problems, seen_ids):
    where = "slots[%d]" % (index,)
    if not isinstance(raw, dict):
        problems.append("%s must be an object" % (where,))
        return None
    _check_unknown_keys(raw, _SLOT_KEYS, where, problems)

    slot_id = raw.get("slot_id")
    valid_slot_id = False
    if not isinstance(slot_id, str) or not slot_id.strip():
        problems.append("%s.slot_id must be a non-empty string" % (where,))
    else:
        slot_id = slot_id.strip()
        valid_slot_id = True
        if slot_id in seen_ids:
            problems.append("%s.slot_id %r is duplicated" % (where, slot_id))
        else:
            seen_ids.add(slot_id)

    raw_polygon = raw.get("polygon")
    points = []
    polygon_ok = True
    if not isinstance(raw_polygon, (list, tuple)):
        problems.append("%s.polygon must be an array of [x, y] vertices" % (where,))
        polygon_ok = False
    elif len(raw_polygon) < 3:
        problems.append(
            "%s.polygon needs at least 3 vertices, got %d"
            % (where, len(raw_polygon))
        )
        polygon_ok = False
    else:
        for vertex_index, vertex in enumerate(raw_polygon):
            point = _parse_vertex(
                vertex, "%s.polygon[%d]" % (where, vertex_index), problems
            )
            if point is None:
                polygon_ok = False
            else:
                points.append(point)

    if polygon_ok and len(points) >= 3:
        for i in range(len(points)):
            if points[i] == points[(i + 1) % len(points)]:
                problems.append(
                    "%s.polygon has a repeated vertex at index %d" % (where, i)
                )
                polygon_ok = False
                break
    if polygon_ok and len(points) >= 3:
        if _has_self_intersection(points):
            problems.append("%s.polygon self-intersects" % (where,))
            polygon_ok = False
    if polygon_ok and len(points) >= 3:
        area = abs(_signed_area(points))
        if area <= _AREA_EPSILON:
            problems.append(
                "%s.polygon is degenerate (zero area)" % (where,)
            )
            polygon_ok = False

    if not polygon_ok or not valid_slot_id:
        return None
    return ROISlot(slot_id, points, abs(_signed_area(points)))


def _parse(data):
    problems = []
    if not isinstance(data, dict):
        return ["config must be a JSON object"], None

    _check_unknown_keys(data, _TOP_LEVEL_KEYS, "config", problems)

    version = data.get("schema_version")
    if not _is_int(version):
        problems.append(
            "schema_version must be an integer, got %r" % (version,)
        )
    elif version not in SUPPORTED_SCHEMA_VERSIONS:
        problems.append(
            "unsupported schema_version %r (supported: %s)"
            % (version, ", ".join(str(v) for v in SUPPORTED_SCHEMA_VERSIONS))
        )

    camera_id = data.get("camera_id")
    if not isinstance(camera_id, str) or not camera_id.strip():
        problems.append("camera_id must be a non-empty string")
        camera_id = None

    convention = data.get("coordinate_convention")
    if convention not in SUPPORTED_COORDINATE_CONVENTIONS:
        problems.append(
            "unsupported coordinate_convention %r (supported: %s)"
            % (
                convention,
                ", ".join(SUPPORTED_COORDINATE_CONVENTIONS),
            )
        )

    width, height = _parse_reference_size(data, problems)

    raw_slots = data.get("slots")
    slots = []
    seen_ids = set()
    if not isinstance(raw_slots, (list, tuple)):
        problems.append("slots must be an array of slot objects")
    elif not raw_slots:
        problems.append("slots must contain at least one slot")
    else:
        for index, raw_slot in enumerate(raw_slots):
            slot = _parse_slot(raw_slot, index, problems, seen_ids)
            if slot is not None:
                slots.append(slot)

    if problems:
        return problems, None
    return [], ROIConfig(
        version,
        camera_id,
        width,
        height,
        convention,
        slots,
    )


def validate_roi_config(data):
    """Return ``(ok, problems)`` for decoded JSON data; never raises."""
    try:
        problems, _config = _parse(data)
    except Exception as exc:  # defensive: validation must report, not crash
        problems = ["unexpected validation failure: %s" % (exc,)]
    return (not problems), list(problems)


def parse_roi_config(data):
    """Return a :class:`ROIConfig` or raise :class:`ROIConfigError`."""
    problems, config = _parse(data)
    if problems:
        raise ROIConfigError(problems)
    return config


def load_roi_config(path):
    """Read a UTF-8 JSON ROI file and return a :class:`ROIConfig`."""
    try:
        with io.open(str(path), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (IOError, OSError) as exc:
        raise ROIConfigError(
            ["cannot read ROI config %r: %s" % (str(path), exc)]
        )
    except ValueError as exc:
        raise ROIConfigError(
            ["invalid JSON in %r: %s" % (str(path), exc)]
        )
    return parse_roi_config(data)
