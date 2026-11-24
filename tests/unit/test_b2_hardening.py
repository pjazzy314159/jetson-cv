"""B2 contract hardening: immutable config and binary prediction validation."""

import numpy as np
import pytest

from jetson_cv.runtime.b2 import (
    B2ClassifierError,
    B2Config,
    B2ConfigError,
    B2MultiSlotController,
    B2SlotController,
)


def crop(value=0):
    return np.full((32, 32, 3), value, dtype=np.uint8)


def test_config_defaults_are_frozen_values():
    config = B2Config()
    assert config.threshold == 12.0
    assert config.audit_interval == 8


def test_config_custom_values_allowed_for_isolated_research():
    config = B2Config(threshold=5.0, audit_interval=3)
    assert config.threshold == 5.0
    assert config.audit_interval == 3


def test_config_is_immutable():
    config = B2Config()
    with pytest.raises(B2ConfigError):
        config.threshold = 99.0
    with pytest.raises(B2ConfigError):
        config.audit_interval = 99
    with pytest.raises(B2ConfigError):
        del config.threshold
    assert config.threshold == 12.0
    assert config.audit_interval == 8


def test_controller_copies_config_and_exposes_immutable_view():
    original = B2Config()
    controller = B2SlotController("A", lambda crop: 1, config=original)
    assert controller.config == original
    assert controller.config is not original
    with pytest.raises(B2ConfigError):
        controller.config.threshold = 99.0
    with pytest.raises(B2ConfigError):
        original.threshold = 99.0
    # Behavior unchanged: audit still at 8 with frozen defaults.
    for _ in range(7):
        controller.observe(crop(0))
    assert controller.observations_since_classification == 6
    assert controller.observation_count == 7
    assert controller.invocation_count == 1


def test_controller_config_attribute_cannot_be_replaced():
    controller = B2SlotController("A", lambda crop: 1)
    with pytest.raises(AttributeError):
        controller.config = B2Config(threshold=1.0, audit_interval=1)


def test_multi_slot_config_cannot_be_mutated_externally():
    original = B2Config()
    multi = B2MultiSlotController(["A", "B"], lambda crop: 1, config=original)
    assert multi.config == original
    with pytest.raises(B2ConfigError):
        multi.config.threshold = 1.0
    with pytest.raises(B2ConfigError):
        original.audit_interval = 1
    controller_a = multi.controller("A")
    assert controller_a.config == B2Config()
    assert controller_a.config.threshold == 12.0


def test_custom_config_behavior_preserved_but_isolated():
    original = B2Config(threshold=100.0, audit_interval=3)
    controller = B2SlotController("A", lambda crop: 1, config=original)
    assert controller.config.threshold == 100.0
    # With threshold 100 and identical crops, audit-3 triggers on 4th obs.
    results = [controller.observe(crop(0)) for _ in range(4)]
    assert [r.invoked for r in results] == [True, False, False, True]


@pytest.mark.parametrize("value", [0, 1])
def test_valid_int_predictions_accepted_and_normalized(value):
    controller = B2SlotController("A", lambda crop: value)
    result = controller.observe(crop(0))
    assert result.prediction == value
    assert type(result.prediction) is int
    assert controller.state == value


@pytest.mark.parametrize("value", [np.int32(0), np.int64(1), np.uint8(1)])
def test_numpy_integer_predictions_accepted_and_normalized(value):
    controller = B2SlotController("A", lambda crop: value)
    result = controller.observe(crop(0))
    assert result.prediction == int(value)
    assert type(result.prediction) is int


@pytest.mark.parametrize(
    "value",
    [
        None,
        2,
        -1,
        1.0,
        0.0,
        float("nan"),
        float("inf"),
        "1",
        True,
        False,
        np.float32(1.0),
        [1],
        (1,),
        np.array(1),
        np.array([1]),
    ],
)
def test_invalid_predictions_rejected_transactionally(value):
    controller = B2SlotController("A", lambda crop: value)
    with pytest.raises(B2ClassifierError):
        controller.observe(crop(0))
    assert controller.observation_count == 0
    assert controller.invocation_count == 0
    assert controller.observations_since_classification == 0
    assert controller.state is None
    assert controller.last_classified_signal is None


def test_invalid_prediction_mid_sequence_leaves_counters_unchanged():
    calls = {"n": 0}

    def classifier(observed_crop):
        calls["n"] += 1
        if calls["n"] == 2:
            return 7
        return 1

    controller = B2SlotController("A", classifier)
    first = controller.observe(crop(0))
    assert first.invoked is True
    with pytest.raises(B2ClassifierError):
        controller.observe(crop(50))
    assert controller.observation_count == 1
    assert controller.invocation_count == 1
    assert controller.observations_since_classification == 0
    assert controller.state == 1
    before = controller.last_classified_signal.copy()
    retried = controller.observe(crop(0))
    assert retried.invoked is False
    np.testing.assert_array_equal(
        controller.last_classified_signal, before
    )
