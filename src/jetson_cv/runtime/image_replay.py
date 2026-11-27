"""Deterministic image-sequence replay for the live runtime (Phase 4.7B).

Flow (host only, no camera)::

    ordered image manifest -> ImageSequenceFrameSource
                           -> ROI validation (shared schema)
                           -> ROI crop (cropping.roi_to_classifier_crop)
                           -> observation cadence (explicit frame_stride)
                           -> one B2SlotController per slot
                           -> injected classifier or real SmallCNN
                           -> structured, deterministic results

Design rules
------------
- Ordering comes **only** from the explicit manifest; nothing is inferred from
  directory listing.
- Every image is validated as BGR ``uint8`` through ``validate_frame_image``
  and all frames must share one size, which must equal the ROI
  ``reference_frame`` exactly.
- Cropping is delegated to :mod:`jetson_cv.runtime.cropping`; no crop or
  bounding-box maths lives here.
- Cadence is ``frame_stride`` so replay is deterministic. Frame timestamps come
  from the injected clock and are used for telemetry only — they are **not**
  presented as real camera capture times, and no FPS is derived from them.
- The frozen B2 policy (32x32 signal, ``d > 12.0``, first observation, audit
  every 8 observations) and the SmallCNN preprocessing are unchanged.
- The classifier is either the real SmallCNN (only when its weights load and
  the SHA-256 matches) or an explicitly labelled deterministic test double.
  Test-double predictions are never presented as recognition accuracy.

Python 3.6 compatible. ``cv2`` and ``torch`` are imported lazily.
"""

import os

import numpy as np

from .cadence import (
    MODE_FRAME_STRIDE,
    ObservationCadence,
    ObservationCadenceSampler,
)
from .cropping import CropGeometryError, roi_to_classifier_crop, slot_pixel_bounds
from .frame_source import (
    Frame,
    FrameReadError,
    FrameSource,
    FrameSourceError,
    FrameValidationError,
    validate_frame_image,
)
from .roi import ROIConfig, parse_roi_config

CLASSIFIER_ACTUAL = "actual_smallcnn"
CLASSIFIER_TEST_DOUBLE = "injected_test_double"


class ImageSequenceError(FrameSourceError):
    """Raised for an invalid ordered image manifest."""


class ImageReadError(FrameReadError, ImageSequenceError):
    """Raised when one image in the manifest cannot be decoded or is invalid."""


class ImageSequenceFrameSource(FrameSource):
    """Serve images from an explicit ordered manifest, one frame per read.

    ``paths`` is the authoritative order; duplicate paths are allowed and mean
    "this image again". Each image is decoded lazily (OpenCV import inside
    :meth:`open`), validated as BGR ``uint8``, and must match the first frame's
    dimensions. Frame indices are owned by the source (0, 1, 2, ...) and
    ``capture_timestamp`` comes from the injected clock; ``source_timestamp``
    is ``None`` because a still image carries no capture instant.
    """

    def __init__(self, paths, clock=None):
        FrameSource.__init__(self, clock=clock)
        if isinstance(paths, (str, bytes)) or paths is None:
            raise ImageSequenceError(
                "an ordered list of image paths is required "
                "(a bare string has no defined ordering)"
            )
        try:
            manifest = list(paths)
        except TypeError:
            raise ImageSequenceError("image manifest must be a sequence of paths")
        if not manifest:
            raise ImageSequenceError("image manifest is empty")
        cleaned = []
        for index, path in enumerate(manifest):
            if not isinstance(path, str) or not path.strip():
                raise ImageSequenceError(
                    "manifest entry %d must be a non-empty path string, got %r"
                    % (index, path)
                )
            cleaned.append(path)
        self._paths = tuple(cleaned)
        self._position = 0
        self._frame_size = None
        self._cv2 = None

    @property
    def manifest(self):
        return self._paths

    def __len__(self):
        return len(self._paths)

    def open(self):
        self._ensure_open()
        missing = [p for p in self._paths if not os.path.isfile(p)]
        if missing:
            raise ImageSequenceError(
                "manifest image(s) not found: %s"
                % (", ".join(repr(p) for p in missing[:3]),)
            )
        try:
            import cv2
        except ImportError as exc:
            raise ImageSequenceError(
                "OpenCV is required to replay image sequences: %s" % (exc,)
            )
        self._cv2 = cv2
        self._position = 0
        self._frame_size = None

    def read(self):
        self._ensure_open()
        if self._cv2 is None:
            raise ImageSequenceError("image sequence is not open; call open()")
        if self._position >= len(self._paths):
            return None
        path = self._paths[self._position]
        image = self._cv2.imread(path, self._cv2.IMREAD_COLOR)
        if image is None:
            raise ImageReadError(
                "could not decode image %r at sequence position %d"
                % (path, self._position)
            )
        try:
            image = validate_frame_image(image)
        except FrameValidationError as exc:
            raise ImageReadError(
                "image %r is not a valid BGR frame: %s" % (path, exc)
            )
        size = (int(image.shape[1]), int(image.shape[0]))
        if self._frame_size is None:
            self._frame_size = size
        elif size != self._frame_size:
            raise ImageReadError(
                "image %r is %dx%d but the sequence started at %dx%d"
                % (path, size[0], size[1], self._frame_size[0], self._frame_size[1])
            )
        frame = Frame(self._position, image, self._capture_time(), None)
        self._position += 1
        return frame


class MeanIntensityTestClassifier(object):
    """Deterministic test double: class 1 when the crop mean is >= threshold.

    This is **not** a model. It exists so integration tests and dry runs are
    reproducible without weights; any prediction it produces must be labelled
    ``injected_test_double`` and never reported as recognition accuracy.
    """

    def __init__(self, threshold=127.5):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be a number")
        self.threshold = float(threshold)
        self.calls = 0

    def __call__(self, crop):
        self.calls += 1
        return 1 if float(np.asarray(crop, dtype=np.float64).mean()) >= (
            self.threshold) else 0


def _require_roi_config(roi_config):
    if isinstance(roi_config, ROIConfig):
        return roi_config
    if isinstance(roi_config, dict):
        return parse_roi_config(roi_config)
    raise ImageSequenceError(
        "roi_config must be a parsed ROIConfig or a schema v1 dict"
    )


def run_image_replay(
    paths,
    roi_config,
    classifier,
    stride=1,
    classifier_kind=CLASSIFIER_TEST_DOUBLE,
    clock=None,
    preview_writer=None,
):
    """Replay an ordered image manifest through ROI -> B2 -> classifier.

    Returns a structured, JSON-serialisable dict:

    ``configuration`` (stride, classifier kind, frame/slot counts),
    ``frames`` (per-frame ``frame_index``, ``path``, ``observations``),
    ``summary`` (counts, per-slot state, cadence stats, errors).

    No accuracy or ground-truth claim is made: the report contains only what
    the pipeline actually did.
    """
    if classifier_kind not in (CLASSIFIER_ACTUAL, CLASSIFIER_TEST_DOUBLE):
        raise ImageSequenceError(
            "classifier_kind must be %r or %r"
            % (CLASSIFIER_ACTUAL, CLASSIFIER_TEST_DOUBLE)
        )
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ImageSequenceError("stride must be a positive integer, got %r" % (stride,))
    if not callable(classifier):
        raise ImageSequenceError("classifier must be callable")

    from .b2 import B2SlotController  # local import keeps module import cheap

    config = _require_roi_config(roi_config)
    source = ImageSequenceFrameSource(paths, clock=clock)
    cadence = ObservationCadence(MODE_FRAME_STRIDE, stride=stride)
    sampler = ObservationCadenceSampler(cadence, list(config.slot_ids))
    controllers = {
        slot.slot_id: B2SlotController(slot.slot_id, classifier)
        for slot in config.slots
    }

    frames_out = []
    errors = []
    total_observations = 0
    seen_size = None
    source.open()
    try:
        while True:
            try:
                frame = source.read()
            except FrameReadError as exc:
                sampler.note_failed_read()
                errors.append({"frame_index": sampler.stats()["frames_read"],
                               "error": "frame_read: %s" % (exc,)})
                break
            if frame is None:
                break
            size = (frame.width, frame.height)
            if seen_size is None:
                seen_size = size
                if size != (config.width, config.height):
                    raise ImageSequenceError(
                        "image size %dx%d does not match ROI reference %dx%d"
                        % (size[0], size[1], config.width, config.height)
                    )
            due = sampler.observations_for(frame)
            observations = []
            for slot_id in due:
                slot = config.slot(slot_id)
                observation = {
                    "slot_id": slot_id,
                    "observation_index": controllers[slot_id].observation_count,
                }
                try:
                    bounds = slot_pixel_bounds(slot, config)
                    crop = roi_to_classifier_crop(frame.image, slot, config)
                    result = controllers[slot_id].observe(crop)
                except CropGeometryError as exc:
                    observation["error"] = "crop_geometry: %s" % (exc,)
                    errors.append({"frame_index": frame.index, "slot_id": slot_id,
                                   "error": observation["error"]})
                    observations.append(observation)
                    continue
                except Exception as exc:
                    observation["error"] = "classifier: %s: %s" % (
                        type(exc).__name__, exc)
                    errors.append({"frame_index": frame.index, "slot_id": slot_id,
                                   "error": observation["error"]})
                    observations.append(observation)
                    continue
                observation.update({
                    "roi_bounds": [int(v) for v in bounds],
                    "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
                    "change_score": result.change_score,
                    "invoked": bool(result.invoked),
                    "reason": result.reason,
                    "prediction": result.prediction,
                    "state": result.state,
                    "observations_since_classification": (
                        result.observations_since_classification),
                    "invocation_count": result.invocation_count,
                    "observation_count": result.observation_count,
                })
                observations.append(observation)
                total_observations += 1
            frames_out.append({
                "frame_index": int(frame.index),
                "path": source.manifest[frame.index],
                "observations": observations,
            })
            if preview_writer is not None:
                preview_writer(frame, config, observations)
    finally:
        source.close()

    cadence_stats = sampler.stats()
    return {
        "configuration": {
            "classifier_kind": classifier_kind,
            "stride": stride,
            "cadence_mode": cadence.mode,
            "frames_in_manifest": len(source.manifest),
            "slots": list(config.slot_ids),
            "frame_size": None if seen_size is None else list(seen_size),
        },
        "frames": frames_out,
        "summary": {
            "frames_processed": len(frames_out),
            "observations": total_observations,
            "errors": errors,
            "cadence": cadence_stats,
            "slot_states": {
                slot_id: {
                    "state": controllers[slot_id].state,
                    "observation_count": controllers[slot_id].observation_count,
                    "invocation_count": controllers[slot_id].invocation_count,
                }
                for slot_id in config.slot_ids
            },
            "deterministic_replay": True,
            "timestamps_are_synthetic": True,
        },
    }
