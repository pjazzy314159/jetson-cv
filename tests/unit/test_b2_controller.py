"""Golden tests for the frozen B2 per-slot controller (synthetic crops only)."""

import numpy as np
import pytest

from jetson_cv.runtime.b2 import (
    B2_AUDIT_INTERVAL,
    B2_THRESHOLD,
    B2ClassifierError,
    B2Config,
    B2ConfigError,
    B2InputError,
    B2MultiSlotController,
    B2SlotController,
    REASON_CHANGE,
    REASON_FIRST_OBSERVATION,
    REASON_PERIODIC_AUDIT,
    REASON_RETAINED,
)


def crop(value, size=32):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR crop whose signal is all ``value``."""
    return np.full((size, size, 3), value, dtype=np.uint8)


class QueueClassifier(object):
    """Deterministic classifier returning queued predictions."""

    def __init__(self, predictions, default=None):
        self.predictions = list(predictions)
        self.default = default
        self.calls = 0
        self.crops = []

    def __call__(self, observed_crop):
        self.crops.append(observed_crop)
        index = self.calls
        self.calls += 1
        if index < len(self.predictions):
            return self.predictions[index]
        if self.default is not None:
            return self.default
        return self.predictions[-1] if self.predictions else 0


def observe_values(controller, values):
    return [controller.observe(crop(value)) for value in values]


def test_frozen_constants_are_pinned():
    assert B2_THRESHOLD == 12.0
    assert B2_AUDIT_INTERVAL == 8
    assert B2Config().threshold == 12.0
    assert B2Config().audit_interval == 8


def test_config_rejects_invalid_values():
    for threshold in (0, -1, float("nan"), float("inf"), True, "12"):
        with pytest.raises(B2ConfigError):
            B2Config(threshold=threshold)
    for interval in (0, -1, 2.0, True, "8"):
        with pytest.raises(B2ConfigError):
            B2Config(audit_interval=interval)


def test_first_observation_always_classifies():
    classifier = QueueClassifier([1])
    controller = B2SlotController("SYNTHETIC_A", classifier)
    result = controller.observe(crop(0))

    assert result.slot_id == "SYNTHETIC_A"
    assert result.observation_index == 0
    assert result.change_score is None
    assert result.invoked is True
    assert result.reason == REASON_FIRST_OBSERVATION
    assert result.prediction == 1
    assert result.state == 1
    assert result.observations_since_classification == 0
    assert result.invocation_count == 1
    assert result.observation_count == 1
    assert classifier.calls == 1


def test_golden_b2_decision_sequence():
    # Hand-computed: first classify, two retained, change, seven retained,
    # periodic audit on the 8th observation after the change, one retained.
    values = [0, 0, 0, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13]
    classifier = QueueClassifier([1, 0, 1])
    controller = B2SlotController("SYNTHETIC_A", classifier)
    results = observe_values(controller, values)

    assert [r.invoked for r in results] == [
        True, False, False, True, False, False, False,
        False, False, False, False, True, False,
    ]
    assert [r.reason for r in results] == [
        REASON_FIRST_OBSERVATION,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_CHANGE,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_RETAINED,
        REASON_PERIODIC_AUDIT,
        REASON_RETAINED,
    ]
    assert [r.observations_since_classification for r in results] == [
        0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1,
    ]
    assert [r.invocation_count for r in results] == [
        1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
    ]
    assert [r.state for r in results] == [
        1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
    ]
    assert [r.prediction for r in results] == [
        1, None, None, 0, None, None, None,
        None, None, None, None, 1, None,
    ]
    assert [r.change_score for r in results] == [
        None, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    assert [r.observation_index for r in results] == list(range(13))


def test_audit_triggers_exactly_on_eighth_observation():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0] * 9)
    assert [r.reason for r in results[1:]] == [REASON_RETAINED] * 7 + [
        REASON_PERIODIC_AUDIT
    ]
    assert results[-1].observations_since_classification == 0
    assert results[-1].invocation_count == 2


def test_change_above_threshold_triggers_immediately():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0, 13])
    assert results[1].invoked is True
    assert results[1].reason == REASON_CHANGE
    assert results[1].change_score == pytest.approx(13.0)
    assert results[1].observations_since_classification == 0


def test_change_exactly_equal_to_threshold_does_not_trigger():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0, 12])
    assert results[1].invoked is False
    assert results[1].reason == REASON_RETAINED
    assert results[1].change_score == pytest.approx(12.0)
    assert results[1].observations_since_classification == 1


def test_change_compares_with_last_classified_not_last_observed():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0, 8, 8])
    assert [r.invoked for r in results] == [True, False, False]
    assert results[1].change_score == pytest.approx(8.0)
    # If the comparison were against the previous observation (8), this would
    # be 0.0. It must remain 8.0 against the last CLASSIFIED signal (0).
    assert results[2].change_score == pytest.approx(8.0)


def test_small_changes_accumulate_relative_to_last_classified():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0, 8, 8, 13])
    assert [r.invoked for r in results] == [True, False, False, True]
    assert [r.change_score for r in results[1:]] == pytest.approx(
        [8.0, 8.0, 13.0]
    )
    assert results[-1].reason == REASON_CHANGE


def test_change_classification_resets_audit_counter():
    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, [0, 13] + [13] * 8)
    assert results[1].reason == REASON_CHANGE
    assert results[1].observations_since_classification == 0
    assert [r.reason for r in results[2:-1]] == [REASON_RETAINED] * 7
    assert results[-1].reason == REASON_PERIODIC_AUDIT
    assert results[-1].invocation_count == 3


def test_simultaneous_change_and_audit_is_one_classification():
    classifier = QueueClassifier([1], default=1)
    controller = B2SlotController("A", classifier)
    # First classification at 0, seven retained, then the 8th observation both
    # reaches the audit threshold and changes by 13.
    results = observe_values(controller, [0] + [0] * 7 + [13])
    last = results[-1]
    assert last.invoked is True
    assert last.reason == REASON_CHANGE
    assert last.observations_since_classification == 0
    assert last.invocation_count == 2
    assert classifier.calls == 2


def test_retained_observations_keep_previous_state():
    classifier = QueueClassifier([1, 0], default=0)
    controller = B2SlotController("A", classifier)
    first = controller.observe(crop(0))
    retained = controller.observe(crop(0))
    assert first.state == 1
    assert retained.state == 1
    assert retained.prediction is None
    assert controller.state == 1


def test_classifier_receives_original_bgr_crop_only_when_invoked():
    seen = []

    def classifier(observed_crop):
        seen.append(observed_crop)
        return 1

    controller = B2SlotController("A", classifier)
    first_crop = crop(7)
    controller.observe(first_crop)
    controller.observe(crop(7))  # retained, no classifier call
    controller.observe(crop(20))  # change, classifier call

    assert len(seen) == 2
    assert seen[0].shape == (32, 32, 3)
    np.testing.assert_array_equal(seen[0], first_crop)


def test_two_slots_keep_independent_state_and_counters():
    classifier = QueueClassifier([1, 0, 1, 0], default=0)
    multi = B2MultiSlotController(["A", "B"], classifier)

    multi.observe("A", crop(0))
    multi.observe("B", crop(100))
    for _ in range(7):
        multi.observe("A", crop(0))

    controller_a = multi.controller("A")
    controller_b = multi.controller("B")
    assert controller_a.observation_count == 8
    assert controller_a.observations_since_classification == 7
    assert controller_b.observation_count == 1
    assert controller_b.observations_since_classification == 0
    assert controller_b.state == 0

    audit = multi.observe("A", crop(0))
    assert audit.reason == REASON_PERIODIC_AUDIT
    assert controller_b.observation_count == 1
    assert controller_b.invocation_count == 1

    # B's change is measured against its own last classified crop (100).
    changed = multi.observe("B", crop(113))
    assert changed.reason == REASON_CHANGE
    assert changed.change_score == pytest.approx(13.0)
    assert controller_a.observation_count == 9
    assert controller_a.state == 1


def test_slot_not_observed_does_not_increment():
    multi = B2MultiSlotController(["A", "B"], QueueClassifier([1], default=1))
    multi.observe("A", crop(0))
    controller_b = multi.controller("B")
    assert controller_b.observation_count == 0
    assert controller_b.observations_since_classification == 0
    assert controller_b.state is None
    assert controller_b.last_classified_signal is None


def test_classifier_exception_leaves_state_and_counters_unchanged():
    class FlakyClassifier(object):
        def __init__(self, fail_on):
            self.fail_on = set(fail_on)
            self.calls = 0

        def __call__(self, observed_crop):
            self.calls += 1
            if self.calls in self.fail_on:
                raise RuntimeError("simulated classifier failure")
            return 1

    classifier = FlakyClassifier(fail_on=(1, 3))
    controller = B2SlotController("A", classifier)

    with pytest.raises(RuntimeError):
        controller.observe(crop(0))
    assert controller.observation_count == 0
    assert controller.invocation_count == 0
    assert controller.state is None
    assert controller.last_classified_signal is None

    first = controller.observe(crop(0))
    assert first.reason == REASON_FIRST_OBSERVATION
    assert controller.observation_count == 1
    assert controller.state == 1
    last_signal = controller.last_classified_signal

    with pytest.raises(RuntimeError):
        controller.observe(crop(20))
    assert controller.observation_count == 1
    assert controller.invocation_count == 1
    assert controller.observations_since_classification == 0
    assert controller.state == 1
    np.testing.assert_array_equal(
        controller.last_classified_signal, last_signal
    )

    retried = controller.observe(crop(20))
    assert retried.reason == REASON_CHANGE
    assert controller.observation_count == 2
    assert controller.invocation_count == 2


def test_classifier_returning_none_is_rejected_without_commit():
    controller = B2SlotController("A", lambda observed_crop: None)
    with pytest.raises(B2ClassifierError):
        controller.observe(crop(0))
    assert controller.observation_count == 0
    assert controller.state is None
    assert controller.last_classified_signal is None


@pytest.mark.parametrize("slot_id", ["", "   ", None, 3, ["A"]])
def test_invalid_slot_identifier_is_rejected(slot_id):
    with pytest.raises(B2InputError):
        B2SlotController(slot_id, lambda observed_crop: 1)


def test_missing_classifier_is_rejected():
    with pytest.raises(B2InputError):
        B2SlotController("A", None)
    with pytest.raises(B2InputError):
        B2SlotController("A", "not-callable")


@pytest.mark.parametrize(
    "bad_crop",
    [
        None,
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 4), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
        np.zeros((0, 32, 3), dtype=np.uint8),
    ],
)
def test_invalid_observations_are_rejected_without_counting(bad_crop):
    controller = B2SlotController("A", lambda observed_crop: 1)
    with pytest.raises(B2InputError):
        controller.observe(bad_crop)
    assert controller.observation_count == 0
    assert controller.invocation_count == 0


def test_multi_slot_rejects_duplicates_unknown_and_string_input():
    classifier = lambda observed_crop: 1
    with pytest.raises(B2InputError):
        B2MultiSlotController(["A", "A"], classifier)
    with pytest.raises(B2InputError):
        B2MultiSlotController([], classifier)
    with pytest.raises(B2InputError):
        B2MultiSlotController("AB", classifier)
    with pytest.raises(B2InputError):
        B2MultiSlotController(["A"], None)

    multi = B2MultiSlotController(["A"], classifier)
    with pytest.raises(B2InputError):
        multi.observe("B", crop(0))
    with pytest.raises(B2InputError):
        multi.controller("B")


def test_deterministic_repeated_execution_matches():
    values = [0, 0, 8, 8, 13, 13] + [13] * 8 + [0, 0]

    def run_once():
        controller = B2SlotController(
            "A", QueueClassifier([1, 0, 1, 0], default=0)
        )
        return [result.as_dict() for result in observe_values(controller, values)]

    first = run_once()
    second = run_once()
    assert first == second


def test_reference_nano_b2_schedule_parity():
    """Independent reimplementation of the reference loop's invariants."""
    values = [0, 0, 13, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 0, 13]

    reference_invoked = []
    reference_since = []
    last_signal = None
    since_audit = 0
    for index, value in enumerate(values):
        signal = np.full(
            (32, 32), float(value), dtype=np.float32
        )
        do_clf = False
        if last_signal is not None:
            d = float(np.abs(signal - last_signal).mean())
            if d > 12.0:
                do_clf = True
        since_audit += 1
        if since_audit >= 8:
            do_clf = True
            since_audit = 0
        if index == 0:
            do_clf = True
        if do_clf:
            last_signal = signal
            since_audit = 0
        reference_invoked.append(do_clf)
        reference_since.append(since_audit)

    controller = B2SlotController("A", QueueClassifier([1], default=1))
    results = observe_values(controller, values)
    assert [r.invoked for r in results] == reference_invoked
    assert [r.observations_since_classification for r in results] == (
        reference_since
    )
