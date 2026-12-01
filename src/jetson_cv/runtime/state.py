"""Per-slot last-confirmed-class state manager (Phase 4.7C).

This module is pure Python: no camera, OpenCV, PyTorch, Flask, filesystem or
model access. It consumes *successful* B2 classification outcomes and records
the last confirmed class per slot.

Event semantics
---------------
==========================  ===========================  =========================
previous state              new classifier result        event
==========================  ===========================  =========================
Unknown (``None``)          class 0 or 1                 ``slot_state_initialized``
0                           1                            ``slot_state_changed``
1                           0                            ``slot_state_changed``
0 or 1                      same class                   ``slot_state_confirmed``
==========================  ===========================  =========================

Class IDs are integers ``0``/``1`` only. Their semantic meaning (occupied vs
free) is **not** assumed or invented here: any such mapping must come from an
authoritative project source, which does not exist yet.

Rules enforced
--------------
- a retained B2 observation (``invoked=False``) must not be passed in: callers
  only record real classifier outcomes;
- a failed classifier call must not mutate state (the controller is
  transactional and the caller records nothing);
- repeated identical predictions produce a *confirmation*, never a change;
- state is independent per slot;
- observations must be recorded once per slot, in increasing observation order
  and increasing frame order (duplicates and out-of-order input are rejected);
- no hysteresis, debounce or occupancy policy is implemented here.

Python 3.6 compatible.
"""

CLASS_UNKNOWN = None
VALID_CLASS_IDS = (0, 1)

EVENT_INITIALIZED = "slot_state_initialized"
EVENT_CHANGED = "slot_state_changed"
EVENT_CONFIRMED = "slot_state_confirmed"
EVENT_TYPES = (EVENT_INITIALIZED, EVENT_CHANGED, EVENT_CONFIRMED)


class SlotStateError(ValueError):
    """Raised for invalid slots, classes, or observation ordering."""


def _valid_slot_id(value):
    return isinstance(value, str) and bool(value.strip())


def _require_int(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlotStateError("%s must be an integer, got %r" % (name, value))
    if value < minimum:
        raise SlotStateError(
            "%s must be >= %d, got %r" % (name, minimum, value)
        )
    return value


def _require_class(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlotStateError(
            "predicted class must be the integer 0 or 1, got %r" % (value,)
        )
    if value not in VALID_CLASS_IDS:
        raise SlotStateError(
            "predicted class must be 0 or 1, got %r" % (value,)
        )
    return value


class SlotTransition(object):
    """One recorded transition: previous -> current plus the resulting event."""

    __slots__ = ("slot_id", "previous", "current", "event_type",
                 "observation_index", "frame_index")

    def __init__(self, slot_id, previous, current, event_type,
                 observation_index, frame_index):
        self.slot_id = slot_id
        self.previous = previous
        self.current = current
        self.event_type = event_type
        self.observation_index = observation_index
        self.frame_index = frame_index

    def as_dict(self):
        return {
            "slot_id": self.slot_id,
            "previous": self.previous,
            "current": self.current,
            "event_type": self.event_type,
            "observation_index": self.observation_index,
            "frame_index": self.frame_index,
        }

    def __repr__(self):
        return (
            "SlotTransition(slot_id=%r, %r -> %r, %r)"
            % (self.slot_id, self.previous, self.current, self.event_type)
        )


class SlotStateManager(object):
    """Track the last confirmed class per slot and classify each update."""

    def __init__(self, slot_ids):
        if isinstance(slot_ids, (str, bytes)) or slot_ids is None:
            raise SlotStateError("slot_ids must be a sequence of slot IDs")
        try:
            ids = list(slot_ids)
        except TypeError:
            raise SlotStateError("slot_ids must be a sequence of slot IDs")
        if not ids:
            raise SlotStateError("at least one slot ID is required")
        seen = set()
        for slot_id in ids:
            if not _valid_slot_id(slot_id):
                raise SlotStateError(
                    "slot IDs must be non-empty strings, got %r" % (slot_id,)
                )
            if slot_id in seen:
                raise SlotStateError("duplicate slot ID %r" % (slot_id,))
            seen.add(slot_id)
        self._slot_ids = tuple(ids)
        self._states = dict((slot_id, CLASS_UNKNOWN) for slot_id in ids)
        self._last_observation = dict((slot_id, None) for slot_id in ids)
        self._last_frame = dict((slot_id, None) for slot_id in ids)
        self._event_counts = dict((kind, 0) for kind in EVENT_TYPES)
        self._classification_count = 0

    # ------------------------------------------------------------- read side

    @property
    def slot_ids(self):
        return self._slot_ids

    def state(self, slot_id):
        """Return the last confirmed class for ``slot_id`` (``None`` unknown)."""
        if slot_id not in self._states:
            raise SlotStateError("unknown slot %r" % (slot_id,))
        return self._states[slot_id]

    def snapshot(self):
        """Return a copy of ``{slot_id: class_or_None}``."""
        return dict(self._states)

    def event_counts(self):
        return dict(self._event_counts)

    @property
    def classification_count(self):
        return self._classification_count

    # ------------------------------------------------------------ write side

    def record(self, slot_id, predicted_class, observation_index, frame_index):
        """Record one successful classification and return a transition.

        Raises :class:`SlotStateError` for an unknown slot, an invalid class,
        a duplicate/out-of-order observation, or a frame index that goes
        backwards. Nothing is mutated when validation fails.
        """
        if slot_id not in self._states:
            raise SlotStateError("unknown slot %r" % (slot_id,))
        predicted_class = _require_class(predicted_class)
        observation_index = _require_int(observation_index, "observation_index")
        frame_index = _require_int(frame_index, "frame_index")

        last_observation = self._last_observation[slot_id]
        if last_observation is not None:
            if observation_index == last_observation:
                raise SlotStateError(
                    "slot %r already recorded observation %d"
                    % (slot_id, observation_index)
                )
            if observation_index < last_observation:
                raise SlotStateError(
                    "slot %r observation index must increase: got %d after %d"
                    % (slot_id, observation_index, last_observation)
                )
        last_frame = self._last_frame[slot_id]
        if last_frame is not None and frame_index < last_frame:
            raise SlotStateError(
                "slot %r frame index must not decrease: got %d after %d"
                % (slot_id, frame_index, last_frame)
            )

        previous = self._states[slot_id]
        if previous is CLASS_UNKNOWN:
            event_type = EVENT_INITIALIZED
        elif previous != predicted_class:
            event_type = EVENT_CHANGED
        else:
            event_type = EVENT_CONFIRMED

        self._states[slot_id] = predicted_class
        self._last_observation[slot_id] = observation_index
        self._last_frame[slot_id] = frame_index
        self._event_counts[event_type] += 1
        self._classification_count += 1

        return SlotTransition(
            slot_id, previous, predicted_class, event_type,
            observation_index, frame_index,
        )
