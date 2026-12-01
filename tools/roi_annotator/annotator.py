"""Local ROI annotation backend (Phase 4.6C).

A small, localhost-only Flask service for drawing parking-space ROI polygons on
a *reference image* and inspecting the classifier crop that the existing
runtime crop engine would produce. It is an annotation/geometry-inspection
tool, not a live camera application:

- it never opens a camera or the CSI stack;
- it never writes files (no ROI config, no image, no temporary artifacts);
- it accepts exactly one reference image path, given at startup on the command
  line (never through HTTP);
- validation is delegated to ``jetson_cv.runtime.roi``;
- the crop preview is produced by ``jetson_cv.runtime.cropping`` — the same
  code path intended for later runtime inference, never a second
  implementation;
- no SmallCNN inference, masking, rectification, or B2 logic is involved.

Coordinate semantics are the schema's: ``normalized_topleft_xy`` in ``[0, 1]``
against the reference image's *original* pixel dimensions. Canvas, zoom, pan,
CSS and device-pixel-ratio values never leave the browser.

The target camera is not mounted in its deployment position; nothing here
constitutes a calibrated deployment camera or a production ROI configuration.
"""

import base64
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
_SRC = os.path.join(REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from flask import Flask, jsonify, render_template, request  # noqa: E402

from jetson_cv.runtime.cropping import (  # noqa: E402
    CropGeometryError,
    MAX_CROP_SIDE,
    roi_to_classifier_crop,
    slot_pixel_bounds,
)
from jetson_cv.runtime.frame_source import (  # noqa: E402
    FrameValidationError,
    validate_frame_image,
)
from jetson_cv.runtime.roi import (  # noqa: E402
    COORDINATE_CONVENTION,
    ROI_SCHEMA_VERSION,
    ROIConfigError,
    parse_roi_config,
    validate_roi_config,
)

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

#: The annotator binds to loopback only; exposing it on a LAN is unsupported.
LOOPBACK_HOST = "127.0.0.1"

#: Exact top-level keys of a schema v1 ROI configuration (strict validation).
CONFIG_KEYS = (
    "schema_version",
    "camera_id",
    "reference_frame",
    "coordinate_convention",
    "slots",
)


class ReferenceImageError(ValueError):
    """Raised when the reference image cannot be loaded or decoded."""


class ApiError(Exception):
    """A structured request failure returned to the browser as JSON."""

    def __init__(self, message, status=400, problems=None):
        Exception.__init__(self, message)
        self.message = message
        self.status = status
        self.problems = list(problems or [])

    def payload(self):
        return {
            "error": self.message,
            "problems": list(self.problems),
        }


def load_reference_image(path):
    """Decode ``path`` once as a validated BGR ``uint8`` image.

    Returns a read-only array so the reference source cannot be mutated by
    accident. Raises :class:`ReferenceImageError` for a missing, unreadable, or
    invalid image.
    """
    if not isinstance(path, str) or not path.strip():
        raise ReferenceImageError("a reference image path is required")
    if not os.path.isfile(path):
        raise ReferenceImageError("reference image not found: %r" % (path,))
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - OpenCV is a tool dependency
        raise ReferenceImageError(
            "OpenCV is required to load the reference image: %s" % (exc,)
        )
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ReferenceImageError(
            "could not decode reference image: %r" % (path,)
        )
    try:
        image = validate_frame_image(image)
    except FrameValidationError as exc:
        raise ReferenceImageError("invalid reference image: %s" % (exc,))
    image = image.copy()
    image.setflags(write=False)
    return image


def frame_metadata(frame, filename):
    """Return the MIME-independent metadata for the loaded reference frame."""
    return {
        "filename": os.path.basename(filename),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "schema_version": ROI_SCHEMA_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "max_crop_side": MAX_CROP_SIDE,
    }


def serialize_config(config):
    """Return the strict schema v1 dict for a parsed :class:`ROIConfig`.

    Only schema keys are emitted: no UI state, no bounding boxes, no preview
    data, and no extra properties.
    """
    return {
        "schema_version": config.schema_version,
        "camera_id": config.camera_id,
        "reference_frame": {
            "width": config.width,
            "height": config.height,
        },
        "coordinate_convention": config.coordinate_convention,
        "slots": [
            {
                "slot_id": slot.slot_id,
                "polygon": [[float(x), float(y)] for x, y in slot.polygon],
            }
            for slot in config.slots
        ],
    }


def _require_json_object():
    if not request.is_json:
        raise ApiError("request body must be JSON with Content-Type application/json")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ApiError("request body must be a JSON object")
    return payload


def _parse_config(data, frame):
    """Validate ``data`` with the shared schema and check the frame size."""
    ok, problems = validate_roi_config(data)
    if not ok:
        raise ApiError("ROI configuration is invalid", problems=problems)
    try:
        config = parse_roi_config(data)
    except ROIConfigError as exc:  # defensive: validator and parser agree
        raise ApiError("ROI configuration is invalid", problems=list(exc.problems))
    width = int(frame.shape[1])
    height = int(frame.shape[0])
    if (config.width, config.height) != (width, height):
        raise ApiError(
            "reference_frame %dx%d does not match the loaded image %dx%d"
            % (config.width, config.height, width, height)
        )
    return config


def _encode_png_bgr(image):
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ApiError("OpenCV is required to encode images: %s" % (exc,), 500)
    import numpy as np

    ok, buffer = cv2.imencode(".png", np.ascontiguousarray(image))
    if not ok:
        raise ApiError("could not encode image", 500)
    return base64.b64encode(bytes(buffer)).decode("ascii")


def _config_payload():
    payload = _require_json_object()
    data = payload.get("config")
    if not isinstance(data, dict):
        raise ApiError("'config' must be a JSON object")
    return data


def create_app(image_path, camera_id_hint=None):
    """Build the annotation application for one reference image.

    ``image_path`` is read exactly once here; HTTP requests can never supply a
    filesystem path. Debug mode and the reloader stay off.
    """
    frame = load_reference_image(image_path)
    metadata = frame_metadata(frame, image_path)

    app = Flask(
        __name__,
        template_folder=os.path.join(_MODULE_DIR, "templates"),
        static_folder=os.path.join(_MODULE_DIR, "static"),
    )
    app.config["TESTING"] = False
    app.config["DEBUG"] = False
    app.config["ROI_FRAME"] = frame
    app.config["ROI_METADATA"] = metadata
    app.config["ROI_CAMERA_HINT"] = camera_id_hint or ""

    @app.errorhandler(ApiError)
    def _handle_api_error(exc):
        return jsonify(exc.payload()), exc.status

    @app.errorhandler(404)
    def _handle_404(exc):
        return jsonify({"error": "unknown endpoint"}), 404

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            metadata=metadata,
            camera_hint=app.config["ROI_CAMERA_HINT"],
        )

    @app.route("/api/metadata")
    def api_metadata():
        return jsonify(dict(metadata, camera_id_hint=app.config["ROI_CAMERA_HINT"]))

    @app.route("/api/frame")
    def api_frame():
        return jsonify({
            "filename": metadata["filename"],
            "width": metadata["width"],
            "height": metadata["height"],
            "image": "data:image/png;base64," + _encode_png_bgr(frame),
        })

    @app.route("/api/validate", methods=["POST"])
    def api_validate():
        config = _parse_config(_config_payload(), frame)
        return jsonify({
            "valid": True,
            "slot_count": len(config.slots),
            "slot_ids": list(config.slot_ids),
        })

    @app.route("/api/export", methods=["POST"])
    def api_export():
        config = _parse_config(_config_payload(), frame)
        return jsonify({"valid": True, "config": serialize_config(config)})

    @app.route("/api/import", methods=["POST"])
    def api_import():
        payload = _require_json_object()
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApiError("'text' must contain the ROI JSON file contents")
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ApiError("invalid JSON: %s" % (exc,))
        if not isinstance(data, dict):
            raise ApiError("ROI JSON must be an object")
        config = _parse_config(data, frame)
        return jsonify({
            "valid": True,
            "config": serialize_config(config),
            "slot_count": len(config.slots),
        })

    @app.route("/api/crop-preview", methods=["POST"])
    def api_crop_preview():
        payload = _require_json_object()
        slot_id = payload.get("slot_id")
        if not isinstance(slot_id, str) or not slot_id.strip():
            raise ApiError("'slot_id' must be a non-empty string")
        config = _parse_config(_config_payload(), frame)
        try:
            slot = config.slot(slot_id)
        except KeyError:
            raise ApiError(
                "unknown slot_id %r" % (slot_id,),
                problems=list(config.slot_ids),
            )
        try:
            bounds = slot_pixel_bounds(slot, config)
            crop = roi_to_classifier_crop(frame, slot, config)
        except CropGeometryError as exc:
            # Never fall back to a stale preview: the caller gets an error.
            raise ApiError("cannot crop slot %r: %s" % (slot_id, exc))
        x0, y0, x1, y1 = bounds
        crop_height, crop_width = int(crop.shape[0]), int(crop.shape[1])
        return jsonify({
            "slot_id": slot.slot_id,
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "bbox_size": [int(x1 - x0), int(y1 - y0)],
            "crop_size": [crop_width, crop_height],
            "crop_aspect": round(crop_width / float(crop_height), 6),
            "max_crop_side": MAX_CROP_SIDE,
            "pipeline": "jetson_cv.runtime.cropping.roi_to_classifier_crop",
            "image": "data:image/png;base64," + _encode_png_bgr(crop),
        })

    return app
