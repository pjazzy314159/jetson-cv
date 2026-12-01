"""Per-slot state manager tests (Phase 4.7C). Pure Python, no images."""

import pytest

from jetson_cv.runtime.state import (
    CLASS_UNKNOWN,
    EVENT_CHANGED,
    EVENT_CONFIRMED,
    EVENT_INITIALIZED,
    SlotStateError,
    SlotStateManager,
)


def manager(*slot_ids):
    return SlotStateManager(list(slot_ids) or ["A1"])


# ------------------------------------------------------------- construction


def test_single_slot_starts_unknown():
    states = manager("A1")
    assert states.slot_ids == ("A1",)
    assert states.state("A1") is CLASS_UNKNOWN
    assert states.snapshot() == {"A1": None}
    assert states.classification_count == 0


def test_rejects_empty_duplicate_and_invalid_slot_ids():
    with pytest.raises(SlotStateError):
        SlotStateManager([])
    with pytest.raises(SlotStateError):
        SlotStateManager(["A1", "A1"])
    with pytest.raises(SlotStateError):
        SlotStateManager(["  "])
    with pytest.raises(SlotStateError):
        SlotStateManager("A1")


# --------------------------------------------------------------- transitions


def test_unknown_to_class_zero_is_initialization():
    states = manager("A1")
    transition = states.record("A1", 0, 0, 0)
    assert transition.event_type == EVENT_INITIALIZED
    assert transition.previous is CLASS_UNKNOWN
    assert transition.current == 0
    assert states.state("A1") == 0


def test_unknown_to_class_one_is_initialization():
    states = manager("A1")
    transition = states.record("A1", 1, 0, 0)
    assert transition.event_type == EVENT_INITIALIZED
    assert transition.current == 1


@pytest.mark.parametrize("first,second", [(0, 1), (1, 0)])
def test_class_change_emits_changed(first, second):
    states = manager("A1")
    states.record("A1", first, 0, 0)
    transition = states.record("A1", second, 1, 1)
    assert transition.event_type == EVENT_CHANGED
    assert transition.previous == first
    assert transition.current == second
    assert states.state("A1") == second


@pytest.mark.parametrize("value", [0, 1])
def test_repeated_same_class_is_confirmation(value):
    states = manager("A1")
    states.record("A1", value, 0, 0)
    transition = states.record("A1", value, 1, 1)
    assert transition.event_type == EVENT_CONFIRMED
    assert transition.previous == transition.current == value


def test_event_counts_accumulate_by_type():
    states = manager("A1")
    states.record("A1", 0, 0, 0)   # initialized
    states.record("A1", 0, 1, 1)   # confirmed
    states.record("A1", 1, 2, 2)   # changed
    states.record("A1", 1, 3, 3)   # confirmed
    assert states.event_counts() == {
        EVENT_INITIALIZED: 1, EVENT_CHANGED: 1, EVENT_CONFIRMED: 2,
    }
    assert states.classification_count == 4


# ------------------------------------------------------------- independence


def test_two_slots_keep_independent_state():
    states = manager("A1", "A2")
    states.record("A1", 1, 0, 0)
    states.record("A2", 0, 0, 0)
    assert states.state("A1") == 1
    assert states.state("A2") == 0
    transition = states.record("A1", 0, 1, 1)
    assert transition.event_type == EVENT_CHANGED
    assert states.state("A2") == 0, "A2 must not be affected by A1's change"
    assert states.event_counts()[EVENT_INITIALIZED] == 2


def test_snapshot_is_a_copy():
    states = manager("A1")
    states.record("A1", 1, 0, 0)
    snapshot = states.snapshot()
    snapshot["A1"] = 0
    snapshot["injected"] = 1
    assert states.state("A1") == 1
    assert states.snapshot() == {"A1": 1}


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("bad", [True, False, 2, -1, 1.0, "1", None])
def test_class_must_be_strict_integer_zero_or_one(bad):
    states = manager("A1")
    with pytest.raises(SlotStateError):
        states.record("A1", bad, 0, 0)
    assert states.state("A1") is CLASS_UNKNOWN
    assert states.classification_count == 0


def test_unknown_slot_is_rejected_without_mutation():
    states = manager("A1")
    with pytest.raises(SlotStateError):
        states.record("nope", 1, 0, 0)
    assert states.snapshot() == {"A1": None}


def test_duplicate_observation_is_rejected():
    states = manager("A1")
    states.record("A1", 1, 3, 5)
    with pytest.raises(SlotStateError) as exc_info:
        states.record("A1", 0, 3, 5)
    assert "already recorded" in str(exc_info.value)
    assert states.state("A1") == 1, "rejected input must not mutate state"


def test_out_of_order_observation_is_rejected():
    states = manager("A1")
    states.record("A1", 1, 5, 7)
    with pytest.raises(SlotStateError) as exc_info:
        states.record("A1", 0, 4, 8)
    assert "must increase" in str(exc_info.value)
    assert states.state("A1") == 1


def test_frame_index_must_not_go_backwards():
    states = manager("A1")
    states.record("A1", 1, 0, 5)
    with pytest.raises(SlotStateError) as exc_info:
        states.record("A1", 1, 1, 4)
    assert "frame index" in str(exc_info.value)


@pytest.mark.parametrize("bad", [True, -1, 1.5, "0", None])
def test_invalid_indices_are_rejected(bad):
    states = manager("A1")
    with pytest.raises(SlotStateError):
        states.record("A1", 1, bad, 0)
    with pytest.raises(SlotStateError):
        states.record("A1", 1, 0, bad)
    assert states.classification_count == 0


def test_retained_observations_cannot_be_recorded():
    # A retained B2 observation has no classifier result; the manager must be
    # given a real class, so None is rejected rather than treated as a state.
    states = manager("A1")
    with pytest.raises(SlotStateError):
        states.record("A1", None, 0, 0)
    assert states.state("A1") is CLASS_UNKNOWN
