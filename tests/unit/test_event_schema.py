"""Event schema v1 validation tests (Phase 4.7D). Pure Python, stdlib only."""

import copy

import pytest

from jetson_cv.runtime.events import (
    EVENT_FIELDS,
    EventSchemaError,
    event_problems,
    make_event,
    validate_event,
    validate_event_sequence,
)

RUN_ID = "run-aaaaaaaaaaaaaaaa"
FINGERPRINT = "a" * 64


def base_event(event_index=0, frame_index=0, image_id_value="f0000-aaaaaaaaaaaa",
               image_ref="frames/f0.png", slot_id="A1",
               event_type="slot_state_initialized", previous_class=None,
               current_class=1, b2_reason="first_observation",
               b2_observation_index=0, classifier_kind="injected_test_double",
               run_id=None, run_fingerprint=None, **extra):
    """Build a valid event; ``**extra`` overrides fields after construction."""
    event = make_event(
        RUN_ID if run_id is None else run_id,
        FINGERPRINT if run_fingerprint is None else run_fingerprint,
        event_index, frame_index, image_id_value, image_ref, slot_id,
        event_type, previous_class, current_class, b2_reason,
        b2_observation_index, classifier_kind,
    )
    event.update(extra)
    return event


def test_valid_initialization_event_passes():
    assert validate_event(base_event()) is True
    assert event_problems(base_event()) == []


def test_valid_change_and_confirmation_events_pass():
    changed = base_event(event_index=1, event_type="slot_state_changed",
                         previous_class=0, current_class=1, b2_reason="change")
    confirmed = base_event(event_index=2, event_type="slot_state_confirmed",
                           previous_class=1, current_class=1,
                           b2_reason="periodic_audit")
    assert validate_event(changed) is True
    assert validate_event(confirmed) is True


def test_audit_can_also_emit_a_change():
    event = base_event(event_index=3, event_type="slot_state_changed",
                       previous_class=1, current_class=0,
                       b2_reason="periodic_audit")
    assert validate_event(event) is True


def test_exact_field_set_is_enforced():
    missing = base_event()
    del missing["image_ref"]
    assert any("missing keys" in p for p in event_problems(missing))

    extra = base_event()
    extra["capture_timestamp"] = 123.0
    problems = event_problems(extra)
    assert any("unknown keys" in p for p in problems)
    assert any("timestamp" in p for p in problems)
    with pytest.raises(EventSchemaError):
        validate_event(extra)


def test_schema_version_must_be_exactly_one():
    for bad in (2, 0, "1", 1.0, True, None):
        problems = event_problems(base_event(event_schema_version=bad))
        assert any("event_schema_version" in p for p in problems), bad


def test_event_types_are_restricted():
    problems = event_problems(base_event(event_type="slot_state_flipped"))
    assert any("not a schema v1 event type" in p for p in problems)


def test_reasons_are_restricted():
    problems = event_problems(base_event(b2_reason="because"))
    assert any("b2_reason" in p for p in problems)


def test_reason_and_type_must_agree():
    # first_observation must initialize
    problems = event_problems(base_event(
        event_type="slot_state_confirmed", previous_class=1, current_class=1))
    assert any("first_observation must initialize" in p for p in problems)
    # initialization must come from first_observation
    problems = event_problems(base_event(b2_reason="change"))
    assert any("initialization must come from first_observation" in p
               for p in problems)


def test_previous_class_null_only_for_initialization():
    problems = event_problems(base_event(
        event_type="slot_state_changed", previous_class=None, current_class=1))
    assert any("previous_class must be the integer" in p for p in problems)

    problems = event_problems(base_event(previous_class=1))
    assert any("previous_class must be null" in p for p in problems)


@pytest.mark.parametrize("bad", [True, False, 2, -1, "0", 0.0, 1.5, None])
def test_class_values_are_strict(bad):
    problems = event_problems(base_event(current_class=bad))
    assert any("current_class" in p for p in problems), bad
    changed = base_event(event_index=1, event_type="slot_state_changed",
                         previous_class=bad, current_class=1,
                         b2_reason="change")
    assert any("previous_class" in p for p in event_problems(changed)), bad


def test_changed_requires_different_classes():
    problems = event_problems(base_event(
        event_index=1, event_type="slot_state_changed", previous_class=1,
        current_class=1, b2_reason="change"))
    assert any("requires a different class" in p for p in problems)


def test_confirmed_requires_same_class():
    problems = event_problems(base_event(
        event_index=1, event_type="slot_state_confirmed", previous_class=0,
        current_class=1, b2_reason="change"))
    assert any("requires the same class" in p for p in problems)


@pytest.mark.parametrize("key", ["event_id", "run_id", "slot_id", "image_id",
                                 "image_ref", "classifier_kind"])
def test_provenance_strings_must_be_non_empty(key):
    for bad in ("", "   "):
        event = base_event()
        event[key] = bad
        problems = event_problems(event)
        assert any(key in p for p in problems), (key, bad)


def test_run_fingerprint_must_be_a_hex_digest():
    for bad in ("short", "z" * 64, 123, None):
        event = base_event()
        event["run_fingerprint"] = bad
        problems = event_problems(event)
        assert any("run_fingerprint" in p for p in problems), bad


@pytest.mark.parametrize("key", ["event_index", "frame_index",
                                 "b2_observation_index"])
def test_indices_must_be_non_negative_integers(key):
    for bad in (-1, 1.5, "1", True, None):
        event = base_event()
        event[key] = bad
        problems = event_problems(event)
        assert any(key in p for p in problems), (key, bad)


def test_event_must_be_an_object():
    for bad in (None, [], "event", 3):
        problems = event_problems(bad)
        assert problems


# ------------------------------------------------------------------ sequence


def sequence():
    return [
        make_event(RUN_ID, FINGERPRINT, 0, 0, "f0000-aaaaaaaaaaaa",
                   "frames/f0.png", "A1", "slot_state_initialized", None, 1,
                   "first_observation", 0, "injected_test_double"),
        make_event(RUN_ID, FINGERPRINT, 1, 1, "f0001-bbbbbbbbbbbb",
                   "frames/f1.png", "A1", "slot_state_changed", 1, 0,
                   "change", 1, "injected_test_double"),
        make_event(RUN_ID, FINGERPRINT, 2, 2, "f0002-cccccccccccc",
                   "frames/f2.png", "A1", "slot_state_confirmed", 0, 0,
                   "periodic_audit", 2, "injected_test_double"),
    ]


def test_valid_sequence_passes():
    assert validate_event_sequence(sequence()) is True
    assert validate_event_sequence([]) is True


def test_duplicate_event_ids_are_rejected():
    events = sequence()
    events[1] = dict(events[1], event_id=events[0]["event_id"])
    with pytest.raises(EventSchemaError) as exc_info:
        validate_event_sequence(events)
    assert any("duplicate event_id" in p for p in exc_info.value.problems)


def test_event_indices_must_increase():
    events = sequence()
    events[2] = dict(events[2], event_index=1)
    with pytest.raises(EventSchemaError) as exc_info:
        validate_event_sequence(events)
    assert any("contiguous" in p for p in exc_info.value.problems)


def test_mixed_run_identity_is_rejected():
    events = sequence()
    events[2] = dict(events[2], run_id="run-ffffffffffffffff")
    with pytest.raises(EventSchemaError) as exc_info:
        validate_event_sequence(events)
    assert any("mixes run_id" in p for p in exc_info.value.problems)

    events = sequence()
    events[1] = dict(events[1], run_fingerprint="b" * 64)
    with pytest.raises(EventSchemaError) as exc_info:
        validate_event_sequence(events)
    assert any("mixes run_fingerprint" in p for p in exc_info.value.problems)


def test_sequence_rejects_non_sequence():
    for bad in (None, "events", 5):
        with pytest.raises(EventSchemaError):
            validate_event_sequence(bad)


def test_schema_has_no_timestamp_field():
    assert "timestamp" not in EVENT_FIELDS
    assert "capture_timestamp" not in EVENT_FIELDS
