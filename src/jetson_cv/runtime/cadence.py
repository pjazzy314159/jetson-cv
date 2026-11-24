"""Explicit per-slot observation-cadence contract.

Why this exists: the frozen B2 ``audit=8`` counts OBSERVATIONS since the last
classification, not seconds. Cadence therefore changes the wall-clock meaning
of the policy, so the runtime must state its sampling mode explicitly and must
never invent a frame rate.

Modes
-----
``frame_stride``
    Deterministic, for video files and replay. With stride ``N``, every frame
    whose source-assigned index is a multiple of ``N`` (0, N, 2N, ...) produces
    an observation for each configured slot. Frame order, not elapsed time,
    defines the cadence.

``time_interval``
    Uses monotonic capture timestamps assigned by the frame source (never file
    or source metadata). A slot's first successful frame yields an observation;
    afterwards an observation is emitted when
    ``frame.capture_timestamp - last_emitted_capture_timestamp >= interval``.
    This mode is only justified for a source whose capture clock reflects real
    capture instants. Timestamps must be non-decreasing; a backwards step
    raises :class:`CadenceConfigError`.

There is no default mode, stride, interval, or FPS. Missing, zero, negative,
or ambiguous settings are rejected.

Accounting rules
----------------
- ``observations_for(frame)`` counts one successful frame and returns the slot
  IDs whose observation is emitted for that frame.
- A slot that is not due gets a per-slot *skipped* count; a frame where no
  slot is due gets a *skipped frame* count. These are separate from observation
  counts.
- A failed read emits no observation. The caller must call
  ``note_failed_read()``, which increments only the failed-read counter.
- This module defines no B2 scheduling, trigger, or audit behavior. Callers may
  feed emitted observations to the existing frozen policy later.

Python 3.6 compatible on purpose.
"""

import math

MODE_FRAME_STRIDE = "frame_stride"
MODE_TIME_INTERVAL = "time_interval"
SUPPORTED_MODES = (MODE_FRAME_STRIDE, MODE_TIME_INTERVAL)

_CONFIG_KEYS = frozenset(("mode", "stride", "interval_seconds"))


class CadenceConfigError(ValueError):
    """Raised for missing, invalid, or ambiguous cadence configuration."""


def _positive_finite(value, name):
    if isinstance(value, bool):
        raise CadenceConfigError("%s must be a finite number > 0" % (name,))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise CadenceConfigError(
            "%s must be a finite number > 0, got %r" % (name, value)
        )
    if not math.isfinite(number) or number <= 0.0:
        raise CadenceConfigError(
            "%s must be a finite number > 0, got %r" % (name, value)
        )
    return number


class ObservationCadence(object):
    """Validated cadence configuration for one sampling protocol.

    Exactly one mode-specific setting is allowed:

    - ``ObservationCadence(MODE_FRAME_STRIDE, stride=N)``
    - ``ObservationCadence(MODE_TIME_INTERVAL, interval_seconds=T)``
    """

    __slots__ = ("mode", "stride", "interval_seconds")

    def __init__(self, mode, stride=None, interval_seconds=None):
        if mode not in SUPPORTED_MODES:
            raise CadenceConfigError(
                "mode must be one of %s, got %r"
                % (", ".join(SUPPORTED_MODES), mode)
            )
        if mode == MODE_FRAME_STRIDE:
            if interval_seconds is not None:
                raise CadenceConfigError(
                    "frame_stride cadence must not set interval_seconds"
                )
            if stride is None:
                raise CadenceConfigError(
                    "frame_stride cadence requires an explicit stride"
                )
            if isinstance(stride, bool) or not isinstance(stride, int):
                raise CadenceConfigError(
                    "stride must be a positive integer, got %r" % (stride,)
                )
            if stride <= 0:
                raise CadenceConfigError(
                    "stride must be > 0, got %r" % (stride,)
                )
            self.stride = stride
            self.interval_seconds = None
        else:
            if stride is not None:
                raise CadenceConfigError(
                    "time_interval cadence must not set stride"
                )
            if interval_seconds is None:
                raise CadenceConfigError(
                    "time_interval cadence requires an explicit interval_seconds"
                )
            self.stride = None
            self.interval_seconds = _positive_finite(
                interval_seconds, "interval_seconds"
            )
        self.mode = mode

    def __repr__(self):
        if self.mode == MODE_FRAME_STRIDE:
            detail = "stride=%r" % (self.stride,)
        else:
            detail = "interval_seconds=%r" % (self.interval_seconds,)
        return "ObservationCadence(mode=%r, %s)" % (self.mode, detail)


def cadence_from_dict(data):
    """Build an :class:`ObservationCadence` from a decoded JSON object.

    ``mode`` is mandatory. Unknown keys are rejected so typos cannot silently
    change the protocol.
    """
    if not isinstance(data, dict):
        raise CadenceConfigError("cadence config must be an object")
    unknown = sorted(set(data) - set(_CONFIG_KEYS))
    if unknown:
        raise CadenceConfigError(
            "unknown cadence key(s): %s" % (", ".join(repr(k) for k in unknown))
        )
    if "mode" not in data:
        raise CadenceConfigError("cadence config must state its mode explicitly")
    return ObservationCadence(
        data["mode"],
        stride=data.get("stride"),
        interval_seconds=data.get("interval_seconds"),
    )


def _frame_field(frame, name):
    value = getattr(frame, name, None)
    if value is None:
        raise CadenceConfigError(
            "frame is missing required attribute %r" % (name,)
        )
    return value


class ObservationCadenceSampler(object):
    """Apply one cadence to a fixed set of slot IDs and keep honest counters.

    ``observations_for(frame)`` returns a tuple of slot IDs in configuration
    order. Calling it with the same or an earlier frame index raises
    :class:`CadenceConfigError`; cadence accounting assumes forward-only frames.
    """

    def __init__(self, cadence, slot_ids):
        if not isinstance(cadence, ObservationCadence):
            raise CadenceConfigError("cadence must be an ObservationCadence")
        ids = tuple(slot_ids)
        if not ids:
            raise CadenceConfigError("at least one slot_id is required")
        seen = set()
        for slot_id in ids:
            if not isinstance(slot_id, str) or not slot_id:
                raise CadenceConfigError(
                    "slot_id must be a non-empty string, got %r" % (slot_id,)
                )
            if slot_id in seen:
                raise CadenceConfigError("duplicate slot_id %r" % (slot_id,))
            seen.add(slot_id)
        self._cadence = cadence
        self._slot_ids = ids
        self._observations = dict((slot_id, 0) for slot_id in ids)
        self._skipped = dict((slot_id, 0) for slot_id in ids)
        self._last_emitted = dict((slot_id, None) for slot_id in ids)
        self._last_frame_index = None
        self._last_capture_timestamp = None
        self._frames_read = 0
        self._failed_reads = 0
        self._skipped_frames = 0

    @property
    def cadence(self):
        return self._cadence

    @property
    def slot_ids(self):
        return self._slot_ids

    def observations_for(self, frame):
        index = _frame_field(frame, "index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise CadenceConfigError(
                "frame.index must be an int, got %r" % (index,)
            )
        if self._last_frame_index is not None and index <= self._last_frame_index:
            raise CadenceConfigError(
                "frame index must increase: got %r after %r"
                % (index, self._last_frame_index)
            )
        timestamp = _frame_field(frame, "capture_timestamp")
        if isinstance(timestamp, bool):
            raise CadenceConfigError("capture_timestamp must be a number")
        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError):
            raise CadenceConfigError(
                "capture_timestamp must be a number, got %r" % (timestamp,)
            )
        if not math.isfinite(timestamp):
            raise CadenceConfigError(
                "capture_timestamp must be finite, got %r" % (timestamp,)
            )
        if (
            self._cadence.mode == MODE_TIME_INTERVAL
            and self._last_capture_timestamp is not None
            and timestamp < self._last_capture_timestamp
        ):
            raise CadenceConfigError(
                "capture_timestamp went backwards: %r after %r"
                % (timestamp, self._last_capture_timestamp)
            )

        self._last_frame_index = index
        self._last_capture_timestamp = timestamp
        self._frames_read += 1

        due = []
        if self._cadence.mode == MODE_FRAME_STRIDE:
            is_due = index % self._cadence.stride == 0
            for slot_id in self._slot_ids:
                if is_due:
                    due.append(slot_id)
                    self._observations[slot_id] += 1
                    self._last_emitted[slot_id] = timestamp
                else:
                    self._skipped[slot_id] += 1
        else:
            interval = self._cadence.interval_seconds
            for slot_id in self._slot_ids:
                last = self._last_emitted[slot_id]
                if last is None or (timestamp - last) >= interval:
                    due.append(slot_id)
                    self._observations[slot_id] += 1
                    self._last_emitted[slot_id] = timestamp
                else:
                    self._skipped[slot_id] += 1
        if not due:
            self._skipped_frames += 1
        return tuple(due)

    def note_failed_read(self):
        """Record a failed frame read; never creates an observation."""
        self._failed_reads += 1

    def stats(self):
        """Return counters as copies, safe for logging/telemetry."""
        return {
            "mode": self._cadence.mode,
            "frames_read": self._frames_read,
            "failed_reads": self._failed_reads,
            "skipped_frames": self._skipped_frames,
            "observations": dict(self._observations),
            "skipped": dict(self._skipped),
        }
