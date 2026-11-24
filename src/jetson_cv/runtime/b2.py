"""Frozen Nano B2 per-slot signal and inference scheduler (offline runtime).

This module reproduces the verified Nano B2 policy from
``reports/device_audit/raw/nano_replay.py`` (SHA-256
``897edc49...e363303``) without camera, ROI, model, or inference infrastructure.

Frozen policy
-------------
- Change signal: BGR -> grayscale (``cv2.COLOR_BGR2GRAY``), resize to 32x32 with
  explicit ``cv2.INTER_LINEAR`` (the verified Nano OpenCV 4.1.1 default), then
  ``float32`` on the 0-255 scale. No normalization.
- Change score: ``float(np.abs(signal - last_classified_signal).mean())``.
- Classify when ``d > 12.0`` (strictly greater; equality does not trigger).
- First observation always classifies.
- Every observation increments the audit counter once; classify when the
  counter reaches 8. Any classification resets it to zero.
- ``last_classified_signal`` and occupancy state update only on classification.
- No hysteresis, stabilization, FPS inference, or timestamp use in decisions.

If a change trigger and the periodic audit coincide, one classification runs and
the reason is reported as ``change``; the audit counter is reset by that same
classification.

Only the default ``B2Config`` values reproduce the verified policy. Changing
them is out of scope for this phase and must not be used for claims.

Classifier contract: an injected callable receives the original validated BGR
crop and must return a binary class ID (Python ``int`` 0/1 or a NumPy integer
scalar 0/1). Anything else raises :class:`B2ClassifierError` before any state
or counter is committed. Preprocessing and model loading are deliberately
outside this module. If the classifier raises, controller state and counters
are left unchanged so the caller can retry or report it.

Python 3.6 compatible; ``cv2`` is imported lazily inside the signal function.
"""

import math

import numpy as np

from .frame_source import FrameValidationError, validate_frame_image

B2_SIGNAL_SIZE = 32
B2_THRESHOLD = 12.0
B2_AUDIT_INTERVAL = 8

REASON_FIRST_OBSERVATION = "first_observation"
REASON_CHANGE = "change"
REASON_PERIODIC_AUDIT = "periodic_audit"
REASON_RETAINED = "retained"


class B2ConfigError(ValueError):
    """Raised for an invalid B2 configuration."""


class B2InputError(ValueError):
    """Raised for an invalid slot ID, crop, or missing callable."""


class B2ClassifierError(RuntimeError):
    """Raised when a classifier returns an unusable prediction."""


class B2Config(object):
    """B2 threshold/audit configuration.

    Defaults are the frozen, verified Nano values. They are not tuned here.

    Instances are immutable: attributes cannot be assigned or deleted after
    construction. Controllers defensively copy any supplied config, so later
    mutation attempts (which always fail) can never change a live policy.
    """

    __slots__ = ("_threshold", "_audit_interval")

    def __init__(self, threshold=B2_THRESHOLD, audit_interval=B2_AUDIT_INTERVAL):
        if isinstance(threshold, bool) or not isinstance(
            threshold, (int, float)
        ):
            raise B2ConfigError(
                "threshold must be a finite number > 0, got %r" % (threshold,)
            )
        threshold_value = float(threshold)
        if not math.isfinite(threshold_value) or threshold_value <= 0.0:
            raise B2ConfigError(
                "threshold must be a finite number > 0, got %r" % (threshold,)
            )
        if isinstance(audit_interval, bool) or not isinstance(
            audit_interval, int
        ):
            raise B2ConfigError(
                "audit_interval must be a positive integer, got %r"
                % (audit_interval,)
            )
        if audit_interval <= 0:
            raise B2ConfigError(
                "audit_interval must be > 0, got %r" % (audit_interval,)
            )
        object.__setattr__(self, "_threshold", threshold_value)
        object.__setattr__(self, "_audit_interval", audit_interval)

    def __setattr__(self, name, value):
        raise B2ConfigError(
            "B2Config is immutable; cannot set %r" % (name,)
        )

    def __delattr__(self, name):
        raise B2ConfigError(
            "B2Config is immutable; cannot delete %r" % (name,)
        )

    @property
    def threshold(self):
        return self._threshold

    @property
    def audit_interval(self):
        return self._audit_interval

    def __repr__(self):
        return "B2Config(threshold=%r, audit_interval=%r)" % (
            self._threshold,
            self._audit_interval,
        )

    def __eq__(self, other):
        if not isinstance(other, B2Config):
            return NotImplemented
        return (
            self._threshold == other._threshold
            and self._audit_interval == other._audit_interval
        )

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash((self._threshold, self._audit_interval))


def _copy_config(config):
    """Defensively copy a config so controllers never share mutable state."""
    if config is None:
        return B2Config()
    if not isinstance(config, B2Config):
        raise B2ConfigError("config must be a B2Config or None")
    return B2Config(
        threshold=config.threshold, audit_interval=config.audit_interval
    )


def _validate_prediction(value, slot_id):
    """Validate a classifier output and normalize it to a plain int.

    Accepts Python ``int`` 0/1 and NumPy integer scalars 0/1. Everything else
    (None, bools, other ints, floats incl. NaN/inf, strings, arrays, tensors
    or any non-scalar) raises :class:`B2ClassifierError` before any state is
    committed.
    """
    if isinstance(value, bool):
        raise B2ClassifierError(
            "classifier returned non-binary prediction %r for slot %r"
            % (value, slot_id)
        )
    if isinstance(value, np.integer):
        normalized = int(value)
    elif isinstance(value, int):
        normalized = value
    else:
        raise B2ClassifierError(
            "classifier returned non-binary prediction %r for slot %r"
            % (value, slot_id)
        )
    if normalized not in (0, 1):
        raise B2ClassifierError(
            "classifier returned non-binary prediction %r for slot %r"
            % (value, slot_id)
        )
    return normalized


class B2ObservationResult(object):
    """Structured outcome of one processed observation for one slot."""

    __slots__ = (
        "slot_id",
        "observation_index",
        "change_score",
        "invoked",
        "reason",
        "prediction",
        "state",
        "observations_since_classification",
        "invocation_count",
        "observation_count",
    )

    def __init__(
        self,
        slot_id,
        observation_index,
        change_score,
        invoked,
        reason,
        prediction,
        state,
        observations_since_classification,
        invocation_count,
        observation_count,
    ):
        self.slot_id = slot_id
        self.observation_index = observation_index
        self.change_score = change_score
        self.invoked = invoked
        self.reason = reason
        self.prediction = prediction
        self.state = state
        self.observations_since_classification = (
            observations_since_classification
        )
        self.invocation_count = invocation_count
        self.observation_count = observation_count

    def as_dict(self):
        return {
            "slot_id": self.slot_id,
            "observation_index": self.observation_index,
            "change_score": self.change_score,
            "invoked": self.invoked,
            "reason": self.reason,
            "prediction": self.prediction,
            "state": self.state,
            "observations_since_classification": (
                self.observations_since_classification
            ),
            "invocation_count": self.invocation_count,
            "observation_count": self.observation_count,
        }

    def __repr__(self):
        return (
            "B2ObservationResult(slot_id=%r, observation_index=%r, "
            "invoked=%r, reason=%r, state=%r, since=%r)"
            % (
                self.slot_id,
                self.observation_index,
                self.invoked,
                self.reason,
                self.state,
                self.observations_since_classification,
            )
        )


def _cv2():
    # Lazy import keeps cv2 out of package import paths.
    import cv2

    return cv2


def _validated_crop(crop):
    if crop is None:
        raise B2InputError("crop is required")
    try:
        return validate_frame_image(crop)
    except FrameValidationError as exc:
        raise B2InputError("invalid BGR crop: %s" % (exc,))


def _signal_from_validated_crop(crop):
    cv2 = _cv2()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray,
        (B2_SIGNAL_SIZE, B2_SIGNAL_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized.astype(np.float32)


def compute_b2_signal(crop):
    """Return the frozen 32x32 float32 B2 signal for a valid BGR crop."""
    return _signal_from_validated_crop(_validated_crop(crop))


def _valid_slot_id(slot_id):
    if not isinstance(slot_id, str):
        raise B2InputError(
            "slot_id must be a non-empty string, got %r" % (slot_id,)
        )
    stripped = slot_id.strip()
    if not stripped:
        raise B2InputError("slot_id must be a non-empty string")
    return stripped


class B2SlotController(object):
    """Independent B2 scheduler/state for exactly one parking slot."""

    __slots__ = (
        "slot_id",
        "classifier",
        "_config",
        "_last_classified_signal",
        "_state",
        "_observations_since_classification",
        "_observation_count",
        "_invocation_count",
    )

    def __init__(self, slot_id, classifier, config=None):
        self.slot_id = _valid_slot_id(slot_id)
        if not callable(classifier):
            raise B2InputError("classifier must be callable")
        self.classifier = classifier
        object.__setattr__(self, "_config", _copy_config(config))
        self._last_classified_signal = None
        self._state = None
        self._observations_since_classification = 0
        self._observation_count = 0
        self._invocation_count = 0

    @property
    def config(self):
        return self._config

    @property
    def state(self):
        return self._state

    @property
    def observation_count(self):
        return self._observation_count

    @property
    def invocation_count(self):
        return self._invocation_count

    @property
    def observations_since_classification(self):
        return self._observations_since_classification

    @property
    def last_classified_signal(self):
        if self._last_classified_signal is None:
            return None
        return self._last_classified_signal.copy()

    def observe(self, crop):
        """Process one valid crop and return :class:`B2ObservationResult`.

        The controller is transactional with respect to a classifier failure:
        on exception, no counter, signal, or state field is committed.
        """
        crop = _validated_crop(crop)
        signal = _signal_from_validated_crop(crop)

        observation_index = self._observation_count
        first = observation_index == 0
        next_since = self._observations_since_classification + 1
        change_score = None
        invoked = False
        reason = REASON_RETAINED

        if first:
            invoked = True
            reason = REASON_FIRST_OBSERVATION
        else:
            change_score = float(
                np.abs(signal - self._last_classified_signal).mean()
            )
            if change_score > self.config.threshold:
                invoked = True
                reason = REASON_CHANGE
            elif next_since >= self.config.audit_interval:
                invoked = True
                reason = REASON_PERIODIC_AUDIT

        prediction = None
        if invoked:
            prediction = _validate_prediction(
                self.classifier(crop), self.slot_id
            )

        self._observation_count += 1
        if invoked:
            self._invocation_count += 1
            self._state = prediction
            self._last_classified_signal = signal
            self._observations_since_classification = 0
        else:
            self._observations_since_classification = next_since

        return B2ObservationResult(
            slot_id=self.slot_id,
            observation_index=observation_index,
            change_score=change_score,
            invoked=invoked,
            reason=reason,
            prediction=prediction,
            state=self._state,
            observations_since_classification=(
                self._observations_since_classification
            ),
            invocation_count=self._invocation_count,
            observation_count=self._observation_count,
        )

    def __repr__(self):
        return (
            "B2SlotController(slot_id=%r, state=%r, observations=%d, "
            "invocations=%d, since=%d)"
            % (
                self.slot_id,
                self._state,
                self._observation_count,
                self._invocation_count,
                self._observations_since_classification,
            )
        )


class B2MultiSlotController(object):
    """Thin registry of independent :class:`B2SlotController` instances.

    Observation selection is external: callers use the Phase 4.1 cadence
    sampler and call :meth:`observe` only for slots that are due. A slot that
    is not observed keeps all of its counters and state unchanged.
    """

    __slots__ = ("_config", "_classifier", "_controllers", "_slot_ids")

    def __init__(self, slot_ids, classifier, config=None):
        if isinstance(slot_ids, str):
            raise B2InputError(
                "slot_ids must be an iterable of IDs, not a string"
            )
        ids = tuple(_valid_slot_id(slot_id) for slot_id in slot_ids)
        if not ids:
            raise B2InputError("at least one slot_id is required")
        seen = set()
        for slot_id in ids:
            if slot_id in seen:
                raise B2InputError("duplicate slot_id %r" % (slot_id,))
            seen.add(slot_id)
        if not callable(classifier):
            raise B2InputError("classifier must be callable")
        object.__setattr__(self, "_config", _copy_config(config))
        self._classifier = classifier
        self._slot_ids = ids
        self._controllers = dict(
            (
                slot_id,
                B2SlotController(
                    slot_id, classifier=classifier, config=self._config
                ),
            )
            for slot_id in ids
        )

    @property
    def config(self):
        return self._config

    @property
    def slot_ids(self):
        return self._slot_ids

    def controller(self, slot_id):
        slot_id = _valid_slot_id(slot_id)
        try:
            return self._controllers[slot_id]
        except KeyError:
            raise B2InputError("unknown slot_id %r" % (slot_id,))

    def observe(self, slot_id, crop):
        return self.controller(slot_id).observe(crop)
