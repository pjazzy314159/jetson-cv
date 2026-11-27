"""Deterministic image-sequence replay for the live runtime (Phase 4.7B/4.7C).

Flow (host only, no camera)::

    ordered image manifest -> ImageSequenceFrameSource
                           -> ROI validation (shared schema)
                           -> ROI crop (cropping.roi_to_classifier_crop)
                           -> observation cadence (explicit frame_stride)
                           -> one B2SlotController per slot
                           -> injected classifier or real SmallCNN
                           -> per-slot state manager -> structured events
                           -> deterministic, status-tagged JSON report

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
- Slot state comes from :mod:`jetson_cv.runtime.state` and is fed only by
  successful classifier outcomes; events come from
  :mod:`jetson_cv.runtime.events`.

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
from .events import (
    ERROR_B2_PROCESSING,
    ERROR_CLASSIFIER,
    ERROR_CROP_GEOMETRY,
    ERROR_FRAME_READ,
    ERROR_PREVIEW,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    build_classifier_descriptor,
    compute_run_identity,
    descriptor_is_reproducible,
    event_counts,
    file_sha256,
    image_id as make_image_id,
    make_event,
    portable_image_ref,
    sanitize_image_ref,
    validate_classifier_descriptor,
)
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

    def __init__(self, paths, clock=None, labels=None):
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
                # Never echo the value: it may be an absolute local path.
                raise ImageSequenceError(
                    "manifest entry %d must be a non-empty path string" % (index,)
                )
            cleaned.append(path)
        if labels is not None:
            labels = list(labels)
            if len(labels) != len(cleaned):
                raise ImageSequenceError(
                    "labels length %d does not match manifest length %d"
                    % (len(labels), len(cleaned))
                )
            portable = []
            for index, label in enumerate(labels):
                normalized = sanitize_image_ref(label)
                if normalized is None:
                    # The rejected value is deliberately not echoed: it may be
                    # an absolute path containing drive letters or usernames.
                    raise ImageSequenceError(
                        "image label %d is not a portable relative reference "
                        "(absolute, drive-qualified, UNC, parent-traversal or "
                        "control-character labels are rejected)" % (index,)
                    )
                portable.append(normalized)
            labels = portable
        else:
            # Derive portable labels: a relative entry is kept as authored,
            # anything absolute becomes ordinal + sanitized basename.
            labels = [portable_image_ref(entry, index)
                      for index, entry in enumerate(cleaned)]
        self._paths = tuple(cleaned)
        self._labels = tuple(labels)
        self._position = 0
        self._frame_size = None
        self._cv2 = None

    @property
    def manifest(self):
        return self._paths

    def label(self, index):
        """Return the portable manifest-relative reference for ``index``.

        This is a *label only* (usually the manifest entry as authored). Frame
        identity in reports is ``image_id`` (ordinal + content hash), so two
        files sharing a basename in different directories stay distinct.
        """
        if 0 <= index < len(self._paths):
            return self._labels[index]
        return "frame_%04d" % (index,)

    def __len__(self):
        return len(self._paths)

    def open(self):
        self._ensure_open()
        missing = [index for index, path in enumerate(self._paths)
                   if not os.path.isfile(path)]
        if missing:
            # Report portable references only: raw paths may contain drive
            # letters, usernames, home directories or UNC shares.
            listed = ", ".join(
                "frame %d (%s)" % (index, self._labels[index])
                for index in missing[:3]
            )
            if len(missing) > 3:
                listed += ", ..."
            raise ImageSequenceError(
                "manifest image(s) not found: %s" % (listed,)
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
            # The message must not embed a machine-specific path: reports and
            # events refer to frames by ordinal and content-hash identity.
            raise ImageReadError(
                "could not decode image %r at sequence position %d"
                % (self.label(self._position), self._position)
            )
        try:
            image = validate_frame_image(image)
        except FrameValidationError as exc:
            raise ImageReadError(
                "image %r is not a valid BGR frame: %s"
                % (self.label(self._position), exc)
            )
        size = (int(image.shape[1]), int(image.shape[0]))
        if self._frame_size is None:
            self._frame_size = size
        elif size != self._frame_size:
            raise ImageReadError(
                "image %r is %dx%d but the sequence started at %dx%d"
                % (self.label(self._position), size[0], size[1],
                   self._frame_size[0], self._frame_size[1])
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


class CountingClassifierWrapper(object):
    """Count *actual* classifier-callable entries and delegate.

    ``calls`` increments immediately before the wrapped callable runs, so a
    callable that raises after entry is still counted, while B2 signal or
    preprocessing failures (which never reach the callable) are not.
    """

    def __init__(self, classifier):
        if not callable(classifier):
            raise ValueError("classifier must be callable")
        self._classifier = classifier
        self.calls = 0

    def __call__(self, crop):
        self.calls += 1
        return self._classifier(crop)


def _smallcnn_classifier_type():
    """Return the concrete ``SmallCNNClassifier`` type (lazy import)."""
    from .smallcnn import SmallCNNClassifier

    return SmallCNNClassifier


def derive_classifier_descriptor(classifier, classifier_kind):
    """Derive a descriptor strictly from the runtime classifier object.

    Only the explicitly supported implementations can yield a reproducible
    descriptor; anything else is opaque. Caller-supplied parameters are never
    used here, so metadata cannot be asserted by the caller.
    """
    if classifier_kind == CLASSIFIER_TEST_DOUBLE:
        if type(classifier) is MeanIntensityTestClassifier:
            return {
                "kind": CLASSIFIER_TEST_DOUBLE,
                "threshold": float(classifier.threshold),
            }
        return {"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}
    if classifier_kind == CLASSIFIER_ACTUAL:
        smallcnn_type = _smallcnn_classifier_type()
        if type(classifier) is smallcnn_type:
            verified_sha256 = getattr(classifier, "weight_sha256", None)
            device = getattr(classifier, "device", None)
            if verified_sha256 and device in ("cpu", "cuda"):
                return {
                    "kind": CLASSIFIER_ACTUAL,
                    "weight_sha256": verified_sha256,
                    "device": device,
                }
        return {"kind": CLASSIFIER_ACTUAL, "opaque": True}
    raise ImageSequenceError("unknown classifier kind %r" % (classifier_kind,))


def bind_classifier_descriptor(classifier, descriptor, classifier_kind):
    """Prove that ``descriptor`` describes the runtime ``classifier``.

    :func:`jetson_cv.runtime.events.validate_classifier_descriptor` validates a
    descriptor's *structure*; it cannot prove anything about a runtime object.
    This function performs the binding check and returns the descriptor that may
    be used for a reproducibility claim:

    - ``injected_test_double`` → the object must be exactly
      :class:`MeanIntensityTestClassifier` (an exact type check, not a duck-typed
      attribute probe) and its threshold must equal the descriptor's;
    - ``actual_smallcnn`` → the object must be exactly
      :class:`~jetson_cv.runtime.smallcnn.SmallCNNClassifier` with a verified
      ``weight_sha256`` and explicit ``device``; both must match the descriptor;
    - an opaque descriptor is accepted for any callable but yields an opaque,
      non-reproducible descriptor — it is never upgraded.

    Unknown callables are allowed to run as test doubles **only** through the
    opaque path; a caller-supplied reproducible descriptor for an unknown
    callable raises :class:`ImageSequenceError` rather than being trusted.
    """
    if not isinstance(descriptor, dict):
        raise ImageSequenceError("classifier descriptor must be an object")
    opaque = bool(descriptor.get("opaque"))
    if opaque:
        return {"kind": classifier_kind, "opaque": True}

    if classifier_kind == CLASSIFIER_TEST_DOUBLE:
        if type(classifier) is not MeanIntensityTestClassifier:
            raise ImageSequenceError(
                "reproducible injected_test_double requires the supported "
                "MeanIntensityTestClassifier implementation; the supplied "
                "callable is %r (pass an opaque descriptor for test doubles)"
                % (type(classifier).__name__,)
            )
        if float(descriptor["threshold"]) != float(classifier.threshold):
            raise ImageSequenceError(
                "descriptor threshold %r does not match the classifier "
                "threshold %r"
                % (descriptor["threshold"], classifier.threshold)
            )
        return {"kind": CLASSIFIER_TEST_DOUBLE,
                "threshold": float(classifier.threshold)}

    if classifier_kind == CLASSIFIER_ACTUAL:
        smallcnn_type = _smallcnn_classifier_type()
        if type(classifier) is not smallcnn_type:
            raise ImageSequenceError(
                "reproducible actual_smallcnn requires a loaded "
                "SmallCNNClassifier; the supplied callable is %r"
                % (type(classifier).__name__,)
            )
        verified_sha256 = getattr(classifier, "weight_sha256", None)
        device = getattr(classifier, "device", None)
        if not verified_sha256:
            raise ImageSequenceError(
                "the SmallCNNClassifier instance carries no verified weight "
                "SHA-256; reproducible identity is not available"
            )
        if device not in ("cpu", "cuda"):
            raise ImageSequenceError(
                "the SmallCNNClassifier instance carries no supported device"
            )
        if descriptor["weight_sha256"] != verified_sha256:
            raise ImageSequenceError(
                "descriptor weight SHA-256 does not match the verified SHA of "
                "the loaded classifier"
            )
        if descriptor.get("device") != device:
            raise ImageSequenceError(
                "descriptor device %r does not match the classifier device %r"
                % (descriptor.get("device"), device)
            )
        return {"kind": CLASSIFIER_ACTUAL,
                "weight_sha256": verified_sha256, "device": device}

    raise ImageSequenceError("unknown classifier kind %r" % (classifier_kind,))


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
    weight_sha256=None,
    image_labels=None,
    classifier_descriptor=None,
    classifier_device=None,
):
    """Replay an ordered image manifest through ROI -> B2 -> classifier.

    Returns a JSON-serialisable report with an explicit execution ``status``:

    - ``COMPLETE``: every manifest image was processed and every due
      observation completed without errors;
    - ``PARTIAL``: the replay started but stopped early, or at least one
      observation or preview failed (earlier successful work is retained);
    - ``FAILED``: no usable result could be produced (the first frame could not
      be read).

    Raises for invalid input configuration (bad ROI, stride, classifier kind,
    mismatched frame size) and for an unprovable reproducibility claim (see
    :func:`bind_classifier_descriptor`); those are input errors, not execution
    statuses.

    Reproducibility is bound to the runtime object, not to the descriptor:
    ``weight_sha256`` and ``classifier_device`` are retained for backwards
    compatibility but are **ignored** when deriving a descriptor, which always
    comes from the classifier instance itself.

    Report and event image references are portable: ``image_id`` is the frame
    ordinal plus a content SHA-256 prefix, and ``image_ref`` is the
    manifest-relative label (``image_labels`` when supplied). Absolute
    filesystem paths never appear in deterministic fields.

    The classifier descriptor (kind + behaviour-affecting parameters) is an
    explicit input to ``run_fingerprint``; an un-describable classifier is
    marked opaque and the run is reported as non-reproducible.
    """
    if classifier_kind not in (CLASSIFIER_ACTUAL, CLASSIFIER_TEST_DOUBLE):
        raise ImageSequenceError(
            "classifier_kind must be %r or %r"
            % (CLASSIFIER_ACTUAL, CLASSIFIER_TEST_DOUBLE)
        )
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ImageSequenceError(
            "stride must be a positive integer, got %r" % (stride,)
        )
    if not callable(classifier):
        raise ImageSequenceError("classifier must be callable")

    from .b2 import B2Config, B2SlotController
    from .state import SlotStateManager

    config = _require_roi_config(roi_config)
    source = ImageSequenceFrameSource(paths, clock=clock, labels=image_labels)
    cadence = ObservationCadence(MODE_FRAME_STRIDE, stride=stride)
    sampler = ObservationCadenceSampler(cadence, list(config.slot_ids))

    descriptor = classifier_descriptor
    if descriptor is None:
        # Derived from the runtime object only: caller-supplied weight SHA or
        # device hints cannot create a reproducible claim on their own.
        descriptor = derive_classifier_descriptor(classifier, classifier_kind)
    descriptor = validate_classifier_descriptor(
        descriptor, classifier_kind, classifier=classifier
    )
    # Structure alone cannot prove behaviour: bind the descriptor to the
    # actual runtime classifier before computing identity or processing images.
    descriptor = bind_classifier_descriptor(
        classifier, descriptor, classifier_kind
    )

    counting = CountingClassifierWrapper(classifier)
    controllers = {
        slot.slot_id: B2SlotController(slot.slot_id, counting)
        for slot in config.slots
    }
    states = SlotStateManager(list(config.slot_ids))

    b2_config = B2Config()

    frames_out = []
    events = []
    errors = []
    counters = {
        "frames_expected": len(source.manifest),
        # Attempted/decoded/processed/failed/not_attempted are documented in
        # the module docstring and runtime contracts; the invariants are:
        #   expected == attempted + not_attempted
        #   attempted == processed + failed
        "frames_attempted": 0,
        "frames_decoded": 0,
        "frames_processed": 0,
        "frames_failed": 0,
        "frames_not_attempted": 0,
        "observations_due": 0,
        "observations_succeeded": 0,
        "observations_failed": 0,
        "classifier_invocations": 0,
    }
    seen_size = None
    broke_early = False
    # Open first: existence/decodability problems are reported through the
    # source's portable error messages, before any path is used for hashing.
    source.open()
    try:
        # Content hashes feed run identity and image_id; they can only be taken
        # once every manifest entry has been confirmed to exist.
        digests = [file_sha256(path) for path in source.manifest]
        identity = compute_run_identity(
            digests, config, stride, b2_config.threshold,
            b2_config.audit_interval, classifier_descriptor=descriptor,
        )
        run_id = identity["run_id"]
        fingerprint = identity["run_fingerprint"]
        while True:
            try:
                frame = source.read()
            except FrameReadError as exc:
                sampler.note_failed_read()
                broke_early = True
                # The manifest entry was attempted and failed to decode: it is
                # failed, never decoded and never processed. Keep a stable
                # failed-frame record so it does not disappear from the report.
                failed_index = counters["frames_attempted"]
                counters["frames_attempted"] += 1
                counters["frames_failed"] += 1
                failed_image_id = make_image_id(failed_index, digests[failed_index])
                failed_image_ref = source.label(failed_index)
                errors.append({
                    "category": ERROR_FRAME_READ,
                    "stage": "frame_read",
                    "frame_index": failed_index,
                    "image_id": failed_image_id,
                    "image_ref": failed_image_ref,
                    "error": "%s: %s" % (ERROR_FRAME_READ, exc),
                })
                frames_out.append({
                    "frame_index": failed_index,
                    "image_id": failed_image_id,
                    "image_ref": failed_image_ref,
                    "observations": [],
                    "failed": True,
                    "error_category": ERROR_FRAME_READ,
                })
                break
            if frame is None:
                break
            counters["frames_attempted"] += 1
            counters["frames_decoded"] += 1
            size = (frame.width, frame.height)
            if seen_size is None:
                seen_size = size
                if size != (config.width, config.height):
                    raise ImageSequenceError(
                        "image size %dx%d does not match ROI reference %dx%d"
                        % (size[0], size[1], config.width, config.height)
                    )

            frame_image_id = make_image_id(frame.index, digests[frame.index])
            frame_image_ref = source.label(frame.index)
            due = sampler.observations_for(frame)
            counters["observations_due"] += len(due)
            observations = []
            frame_failed = False

            for slot_id in due:
                slot = config.slot(slot_id)
                observation = {
                    "slot_id": slot_id,
                    "observation_index": controllers[slot_id].observation_count,
                }
                try:
                    bounds = slot_pixel_bounds(slot, config)
                    crop = roi_to_classifier_crop(frame.image, slot, config)
                except CropGeometryError as exc:
                    frame_failed = True
                    counters["observations_failed"] += 1
                    observation["error"] = "%s: %s" % (ERROR_CROP_GEOMETRY, exc)
                    errors.append({
                        "category": ERROR_CROP_GEOMETRY,
                        "stage": "crop",
                        "frame_index": int(frame.index),
                        "image_id": frame_image_id,
                        "image_ref": frame_image_ref,
                        "slot_id": slot_id,
                        "error": observation["error"],
                    })
                    observations.append(observation)
                    continue

                calls_before = counting.calls
                try:
                    result = controllers[slot_id].observe(crop)
                except Exception as exc:
                    entered_classifier = counting.calls > calls_before
                    frame_failed = True
                    counters["observations_failed"] += 1
                    category = (
                        ERROR_CLASSIFIER if entered_classifier
                        else ERROR_B2_PROCESSING
                    )
                    stage = "classifier" if entered_classifier else "b2_observe"
                    observation["error"] = "%s: %s: %s" % (
                        category, type(exc).__name__, exc)
                    errors.append({
                        "category": category,
                        "stage": stage,
                        "frame_index": int(frame.index),
                        "image_id": frame_image_id,
                        "image_ref": frame_image_ref,
                        "slot_id": slot_id,
                        "error": observation["error"],
                    })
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
                counters["observations_succeeded"] += 1
                if result.invoked:
                    transition = states.record(
                        slot_id, result.prediction, result.observation_index,
                        frame.index,
                    )
                    events.append(make_event(
                        run_id, fingerprint, len(events), frame.index,
                        frame_image_id, frame_image_ref, slot_id,
                        transition.event_type, transition.previous,
                        transition.current, result.reason,
                        result.observation_index, classifier_kind,
                    ))

            if preview_writer is not None:
                try:
                    preview_writer(frame, config, observations)
                except Exception as exc:
                    frame_failed = True
                    errors.append({
                        "category": ERROR_PREVIEW,
                        "stage": "preview",
                        "frame_index": int(frame.index),
                        "image_id": frame_image_id,
                        "image_ref": frame_image_ref,
                        "error": "%s: %s: %s" % (
                            ERROR_PREVIEW, type(exc).__name__, exc),
                    })

            frames_out.append({
                "frame_index": int(frame.index),
                "image_id": frame_image_id,
                "image_ref": frame_image_ref,
                "observations": observations,
                "failed": bool(frame_failed),
            })
            if frame_failed:
                counters["frames_failed"] += 1
            else:
                counters["frames_processed"] += 1
    finally:
        source.close()

    counters["classifier_invocations"] = counting.calls
    counters["frames_not_attempted"] = max(
        0, counters["frames_expected"] - counters["frames_attempted"]
    )

    if (counters["frames_decoded"] == 0
            and counters["observations_succeeded"] == 0 and errors):
        # Nothing usable came out of the manifest at all.
        status = STATUS_FAILED
    elif (broke_early or counters["frames_failed"]
          or counters["observations_failed"]):
        status = STATUS_PARTIAL
    elif counters["frames_processed"] != counters["frames_expected"]:
        status = STATUS_PARTIAL
    else:
        status = STATUS_COMPLETE

    cadence_stats = sampler.stats()
    counts_by_type = event_counts(events)
    return {
        "configuration": {
            "classifier_kind": classifier_kind,
            "classifier_descriptor": descriptor,
            "reproducible": descriptor_is_reproducible(descriptor),
            "stride": stride,
            "cadence_mode": cadence.mode,
            "frames_in_manifest": len(source.manifest),
            "slots": list(config.slot_ids),
            "frame_size": None if seen_size is None else list(seen_size),
            "b2_threshold": b2_config.threshold,
            "b2_audit_interval": b2_config.audit_interval,
        },
        "run_id": run_id,
        "run_fingerprint": fingerprint,
        "provenance": identity["provenance"],
        "status": status,
        "frames": frames_out,
        "events": events,
        "summary": {
            "status": status,
            "counters": counters,
            # Flat mirrors of the counters keep earlier reports working.
            "frames_expected": counters["frames_expected"],
            "frames_attempted": counters["frames_attempted"],
            "frames_decoded": counters["frames_decoded"],
            "frames_processed": counters["frames_processed"],
            "frames_failed": counters["frames_failed"],
            "frames_not_attempted": counters["frames_not_attempted"],
            "observations_due": counters["observations_due"],
            "observations_succeeded": counters["observations_succeeded"],
            "observations_failed": counters["observations_failed"],
            "classifier_invocations": counters["classifier_invocations"],
            "observations": counters["observations_succeeded"],
            "errors": errors,
            "error_count": len(errors),
            "event_count": len(events),
            "event_counts": counts_by_type,
            "state_snapshots": states.snapshot(),
            "classifications": states.classification_count,
            "cadence": cadence_stats,
            "slot_states": {
                slot_id: {
                    "state": controllers[slot_id].state,
                    "observation_count": controllers[slot_id].observation_count,
                    "invocation_count": controllers[slot_id].invocation_count,
                    "last_confirmed_class": states.state(slot_id),
                }
                for slot_id in config.slot_ids
            },
            "deterministic_replay": True,
            "timestamps_are_synthetic": True,
        },
    }


def replay_exit_code(status):
    """Map a replay status to the CLI exit code (0 COMPLETE, 1 otherwise)."""
    return 0 if status == STATUS_COMPLETE else 1
