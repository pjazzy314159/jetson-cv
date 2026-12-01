"""Shared per-frame processing core for ordered replay and future live consumers.

``FrameProcessor`` owns the per-session ROI configuration, cadence sampler,
per-slot B2 controllers, bound classifier, slot state manager, and structured
event sequence. It does **not** own frame sources, image files, manifests,
cameras, or mailboxes.

One ``FrameProcessor`` instance is intended to be driven by a single consumer
thread calling :meth:`process_frame` sequentially.
"""

import os

from .cadence import MODE_FRAME_STRIDE, ObservationCadence, ObservationCadenceSampler
from .classifier_binding import (
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
    CountingClassifierWrapper,
    bind_classifier_descriptor,
    derive_classifier_descriptor,
    validate_classifier_descriptor,
)
from .cropping import CropGeometryError, roi_to_classifier_crop, slot_pixel_bounds
from .errors import ImageSequenceError
from .events import (
    ERROR_B2_PROCESSING,
    ERROR_CLASSIFIER,
    ERROR_CROP_GEOMETRY,
    ERROR_PREVIEW,
    IMAGE_ID_PATTERN,
    make_event,
)
from .frame_source import Frame
from .roi import ROIConfig, load_roi_config


def _require_roi_config(roi_config):
    if isinstance(roi_config, ROIConfig):
        return roi_config
    if isinstance(roi_config, str):
        return load_roi_config(roi_config)
    raise ImageSequenceError(
        "roi_config must be an ROIConfig or path string, got %r"
        % (type(roi_config).__name__,)
    )


def _validate_image_id(image_id, frame_index):
    if not isinstance(image_id, str) or not IMAGE_ID_PATTERN.match(image_id):
        raise ValueError(
            "image_id %r must be 'f<ordinal>-<12 hex chars>'" % (image_id,)
        )
    ordinal = int(image_id[1:image_id.index("-")])
    if ordinal != int(frame_index):
        raise ValueError(
            "image_id ordinal %d does not match frame.index %d"
            % (ordinal, int(frame_index))
        )


def _validate_image_ref(image_ref):
    if not isinstance(image_ref, str) or not image_ref.strip():
        raise ValueError("image_ref must be a non-empty relative string")
    if os.path.isabs(image_ref) or image_ref.startswith("/") or image_ref.startswith("\\"):
        raise ValueError("image_ref must be a portable relative reference, got %r" % (image_ref,))
    if len(image_ref) >= 2 and image_ref[1] == ":":
        raise ValueError("image_ref must not contain a drive letter, got %r" % (image_ref,))
    parts = image_ref.replace("\\", "/").split("/")
    if ".." in parts:
        raise ValueError("image_ref must not contain '..' traversal, got %r" % (image_ref,))


class FrameProcessResult(object):
    """Structured result of processing a single decoded frame."""

    def __init__(
        self,
        frame_index,
        image_id,
        image_ref,
        observations,
        failed,
        errors,
        events,
        observations_due,
        observations_succeeded,
        observations_failed,
    ):
        self.frame_index = int(frame_index)
        self.image_id = image_id
        self.image_ref = image_ref
        self.observations = list(observations)
        self.failed = bool(failed)
        self.errors = list(errors)
        self.events = list(events)
        self.observations_due = int(observations_due)
        self.observations_succeeded = int(observations_succeeded)
        self.observations_failed = int(observations_failed)

    def to_frame_record(self):
        return {
            "frame_index": self.frame_index,
            "image_id": self.image_id,
            "image_ref": self.image_ref,
            "observations": list(self.observations),
            "failed": self.failed,
        }


class FrameProcessor(object):
    """Reusable per-frame ROI -> cadence -> B2 -> classifier -> state -> event core.

    Not thread-safe: one consumer thread should own and call :meth:`process_frame`.

    Events are retained by default for replay. For streaming, provide an
    ``event_sink(event)`` and set ``retain_events=False``. The sink is called
    synchronously once per event in sequence order. A raised exception
    propagates and stops the processor permanently, without retrying the
    delivery. The emitted count includes only events whose sink call returned
    successfully (or events emitted without a sink).
    """

    def __init__(
        self,
        roi_config,
        classifier,
        classifier_kind=CLASSIFIER_TEST_DOUBLE,
        classifier_descriptor=None,
        run_id=None,
        run_fingerprint=None,
        stride=1,
        preview_writer=None,
        event_sink=None,
        retain_events=True,
    ):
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
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(run_fingerprint, str) or not run_fingerprint.strip():
            raise ValueError("run_fingerprint must be a non-empty string")
        if event_sink is not None and not callable(event_sink):
            raise ValueError("event_sink must be callable")
        if not retain_events and event_sink is None:
            raise ValueError("disabling event retention requires an event_sink")

        from .b2 import B2SlotController
        from .state import SlotStateManager

        self._config = _require_roi_config(roi_config)
        self._classifier_kind = classifier_kind
        self._run_id = run_id
        self._run_fingerprint = run_fingerprint
        self._preview_writer = preview_writer

        descriptor = classifier_descriptor
        if descriptor is None:
            descriptor = derive_classifier_descriptor(classifier, classifier_kind)
        descriptor = validate_classifier_descriptor(
            descriptor, classifier_kind, classifier=classifier
        )
        self._descriptor = bind_classifier_descriptor(
            classifier, descriptor, classifier_kind
        )

        self._cadence = ObservationCadence(MODE_FRAME_STRIDE, stride=stride)
        self._sampler = ObservationCadenceSampler(
            self._cadence, list(self._config.slot_ids)
        )
        self._counting = CountingClassifierWrapper(classifier)
        self._controllers = {
            slot.slot_id: B2SlotController(slot.slot_id, self._counting)
            for slot in self._config.slots
        }
        self._states = SlotStateManager(list(self._config.slot_ids))

        self._events = []
        self._events_emitted = 0
        self._event_sink = event_sink
        self._retain_events = retain_events
        self._event_sink_failed = False
        self._observations_due = 0
        self._observations_succeeded = 0
        self._observations_failed = 0
        self._last_frame_index = None

    @property
    def roi_config(self):
        return self._config

    @property
    def classifier_kind(self):
        return self._classifier_kind

    @property
    def classifier_descriptor(self):
        return dict(self._descriptor)

    @property
    def run_id(self):
        return self._run_id

    @property
    def run_fingerprint(self):
        return self._run_fingerprint

    @property
    def classifier_invocations(self):
        return self._counting.calls

    def note_failed_read(self):
        """Record a source-level failed frame read in the cadence sampler."""
        self._sampler.note_failed_read()

    def process_frame(self, frame, image_id, image_ref):
        """Process one decoded ``Frame`` and return a :class:`FrameProcessResult`."""
        if self._event_sink_failed:
            raise RuntimeError("processor cannot continue after an event sink failure")
        if not isinstance(frame, Frame):
            raise TypeError("frame must be a Frame instance, got %r" % (type(frame).__name__,))
        if self._last_frame_index is not None and frame.index <= self._last_frame_index:
            raise ValueError(
                "frame.index must be strictly monotonic: got %d after %d"
                % (frame.index, self._last_frame_index)
            )
        if (frame.width, frame.height) != (self._config.width, self._config.height):
            raise ImageSequenceError(
                "image size %dx%d does not match ROI reference %dx%d"
                % (frame.width, frame.height, self._config.width, self._config.height)
            )
        _validate_image_id(image_id, frame.index)
        _validate_image_ref(image_ref)
        self._last_frame_index = frame.index

        due = self._sampler.observations_for(frame)
        self._observations_due += len(due)

        observations = []
        frame_errors = []
        frame_events = []
        frame_failed = False
        obs_succeeded = 0
        obs_failed = 0

        for slot_id in due:
            slot = self._config.slot(slot_id)
            observation = {
                "slot_id": slot_id,
                "observation_index": self._controllers[slot_id].observation_count,
            }
            try:
                bounds = slot_pixel_bounds(slot, self._config)
                crop = roi_to_classifier_crop(frame.image, slot, self._config)
            except CropGeometryError as exc:
                frame_failed = True
                obs_failed += 1
                self._observations_failed += 1
                observation["error"] = "%s: %s" % (ERROR_CROP_GEOMETRY, exc)
                frame_errors.append({
                    "category": ERROR_CROP_GEOMETRY,
                    "stage": "crop",
                    "frame_index": int(frame.index),
                    "image_id": image_id,
                    "image_ref": image_ref,
                    "slot_id": slot_id,
                    "error": observation["error"],
                })
                observations.append(observation)
                continue

            calls_before = self._counting.calls
            try:
                result = self._controllers[slot_id].observe(crop)
            except Exception as exc:
                entered_classifier = self._counting.calls > calls_before
                frame_failed = True
                obs_failed += 1
                self._observations_failed += 1
                category = (
                    ERROR_CLASSIFIER if entered_classifier else ERROR_B2_PROCESSING
                )
                stage = "classifier" if entered_classifier else "b2_observe"
                observation["error"] = "%s: %s: %s" % (
                    category, type(exc).__name__, exc)
                frame_errors.append({
                    "category": category,
                    "stage": stage,
                    "frame_index": int(frame.index),
                    "image_id": image_id,
                    "image_ref": image_ref,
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
            obs_succeeded += 1
            self._observations_succeeded += 1
            if result.invoked:
                transition = self._states.record(
                    slot_id, result.prediction, result.observation_index,
                    frame.index,
                )
                event = make_event(
                    self._run_id, self._run_fingerprint, self._events_emitted,
                    frame.index, image_id, image_ref, slot_id,
                    transition.event_type, transition.previous,
                    transition.current, result.reason,
                    result.observation_index, self._classifier_kind,
                )
                if self._event_sink is not None:
                    try:
                        self._event_sink(dict(event))
                    except BaseException:
                        self._event_sink_failed = True
                        raise
                self._events_emitted += 1
                if self._retain_events:
                    self._events.append(event)
                frame_events.append(event)

        if self._preview_writer is not None:
            try:
                self._preview_writer(frame, self._config, observations)
            except Exception as exc:
                frame_failed = True
                frame_errors.append({
                    "category": ERROR_PREVIEW,
                    "stage": "preview",
                    "frame_index": int(frame.index),
                    "image_id": image_id,
                    "image_ref": image_ref,
                    "error": "%s: %s: %s" % (
                        ERROR_PREVIEW, type(exc).__name__, exc),
                })

        return FrameProcessResult(
            frame_index=frame.index,
            image_id=image_id,
            image_ref=image_ref,
            observations=observations,
            failed=frame_failed,
            errors=frame_errors,
            events=frame_events,
            observations_due=len(due),
            observations_succeeded=obs_succeeded,
            observations_failed=obs_failed,
        )

    @property
    def retains_events(self):
        """Whether emitted events are stored in the processor's history."""
        return bool(self._retain_events)

    @property
    def has_event_sink(self):
        """Whether the processor has a configured event delivery sink."""
        return self._event_sink is not None

    def events(self):
        """Return a copy of the retained event list."""
        return list(self._events)

    @property
    def events_emitted(self):
        """Total successfully emitted events, including unretained events."""
        return self._events_emitted

    def observation_counters(self):
        return {
            "observations_due": self._observations_due,
            "observations_succeeded": self._observations_succeeded,
            "observations_failed": self._observations_failed,
            "classifier_invocations": self._counting.calls,
        }

    def slot_states(self):
        return self._states.snapshot()

    def classification_count(self):
        return self._states.classification_count

    def cadence_stats(self):
        return self._sampler.stats()

    def controller_stats(self):
        return {
            slot_id: {
                "state": ctrl.state,
                "observation_count": ctrl.observation_count,
                "invocation_count": ctrl.invocation_count,
            }
            for slot_id, ctrl in self._controllers.items()
        }
