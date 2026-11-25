"""Host-side tests for Nano conformance helpers (synthetic, no Jetson/CUDA)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reports" / "consolidation"))

import phase43_nano_conformance as harness  # noqa: E402


def manifest_two_sequences(n0=3, n1=2):
    """Mirror the real device manifest: one wrapped sequence per key."""
    seq_a = [["a_%d.jpg" % i, i % 2] for i in range(n0)]
    seq_b = [["b_%d.jpg" % i, (i + 1) % 2] for i in range(n1)]
    return {"b-key": [seq_b], "a-key": [seq_a]}


def test_limit_zero_rejected():
    with pytest.raises(ValueError):
        harness.parse_limit(0)


def test_limit_negative_rejected():
    with pytest.raises(ValueError):
        harness.parse_limit(-3)


@pytest.mark.parametrize("bad", [None, True, False, 2.0, "9", [9]])
def test_limit_non_integer_rejected(bad):
    with pytest.raises(ValueError):
        harness.parse_limit(bad)


def test_limit_positive_accepted():
    assert harness.parse_limit(9) == 9


def test_empty_manifest_rejected():
    with pytest.raises(ValueError):
        harness.select_samples({}, 9)


def test_non_object_manifest_rejected():
    with pytest.raises(ValueError):
        harness.select_samples([], 9)


def test_fewer_than_two_keys_rejected():
    with pytest.raises(ValueError):
        harness.select_samples({}, 9)
    with pytest.raises(ValueError):
        # A single key with a valid wrapped sequence still cannot satisfy
        # the two-sequence sample (mirrors the real single-segment schema).
        harness.select_samples({"only": [[["a.jpg", 0]]]}, 9)


def test_empty_wrapper_rejected():
    with pytest.raises(ValueError):
        harness.select_samples(
            {"k1": [], "k2": [[["a.jpg", 0]]]}, 9
        )


def test_multiple_sequences_per_key_rejected():
    with pytest.raises(ValueError):
        harness.select_samples(
            {"k1": [[["a.jpg", 0]], [["b.jpg", 1]]],
             "k2": [[["c.jpg", 0]]]},
            9,
        )


def test_empty_selected_sequence_rejected():
    with pytest.raises(ValueError):
        harness.select_samples({"k1": [[]], "k2": [[["a.jpg", 0]]]}, 9)


def test_valid_deterministic_selection():
    manifest = manifest_two_sequences(n0=4, n1=5)
    first = harness.select_samples(manifest, 3)
    second = harness.select_samples(manifest, 3)
    assert first == second
    assert [item["manifest_key"] for item in first] == ["a-key", "b-key"]
    assert [item["sequence_index"] for item in first] == [0, 1]
    assert first[0]["rel_paths"] == ["a_0.jpg", "a_1.jpg", "a_2.jpg"]
    assert first[1]["rel_paths"] == ["b_0.jpg", "b_1.jpg", "b_2.jpg"]
    assert harness.validate_selection(first) == 6
    assert harness.count_selected_observations(first) == 6


def test_selection_truncation_to_limit():
    manifest = manifest_two_sequences(n0=12, n1=12)
    selected = harness.select_samples(manifest, 9)
    assert [item["observation_count"] for item in selected] == [9, 9]


# ---------------------------------------------------------------------------
# Phase 4.4B: device-schema selection contract (one wrapped sequence per key).
# ---------------------------------------------------------------------------

def test_selection_holds_one_sequence_per_key():
    manifest = manifest_two_sequences(n0=4, n1=5)
    selected = harness.select_samples(manifest, 9)
    assert len(selected) == 2
    assert selected[0]["manifest_key"] == "a-key"
    assert selected[1]["manifest_key"] == "b-key"
    assert selected[0]["observation_count"] == 4
    assert selected[1]["observation_count"] == 5


def test_selection_uses_lexicographic_key_order():
    manifest = {
        "z-key": [[["z_0.jpg", 0]]],
        "m-key": [[["m_0.jpg", 1]]],
        "a-key": [[["a_0.jpg", 0]]],
    }
    selected = harness.select_samples(manifest, 9)
    assert [item["manifest_key"] for item in selected] == ["a-key", "m-key"]


def test_selection_takes_first_two_keys_not_nested_segments():
    manifest = {
        "c-key": [[["c_0.jpg", 0]]],
        "b-key": [[["b_0.jpg", 1]]],
        "a-key": [[["a_0.jpg", 0]]],
    }
    selected = harness.select_samples(manifest, 9)
    assert len(selected) == 2
    assert [item["manifest_key"] for item in selected] == ["a-key", "b-key"]
    assert [item["sequence_index"] for item in selected] == [0, 1]


def test_single_sequence_wrapper_is_unwrapped():
    manifest = {"b-key": [[["b_0.jpg", 1], ["b_1.jpg", 0]]],
                "a-key": [[["a_0.jpg", 0], ["a_1.jpg", 1]]]}
    selected = harness.select_samples(manifest, 9)
    assert selected[0]["rel_paths"] == ["a_0.jpg", "a_1.jpg"]
    assert selected[0]["labels"] == [0, 1]
    assert selected[1]["rel_paths"] == ["b_0.jpg", "b_1.jpg"]
    assert selected[1]["labels"] == [1, 0]


def test_selection_preserves_observation_order():
    seq_a = [["a_%d.jpg" % i, i] for i in range(6)]
    seq_b = [["b_%d.jpg" % i, i] for i in range(6)]
    manifest = {"b-key": [seq_b], "a-key": [seq_a]}
    selected = harness.select_samples(manifest, 9)
    assert selected[0]["rel_paths"] == ["a_%d.jpg" % i for i in range(6)]
    assert selected[0]["labels"] == list(range(6))
    assert selected[1]["rel_paths"] == ["b_%d.jpg" % i for i in range(6)]
    assert selected[1]["labels"] == list(range(6))


def test_selection_does_not_concatenate_sequences():
    manifest = manifest_two_sequences(n0=4, n1=5)
    selected = harness.select_samples(manifest, 9)
    assert selected[0]["rel_paths"] == ["a_%d.jpg" % i for i in range(4)]
    assert selected[1]["rel_paths"] == ["b_%d.jpg" % i for i in range(5)]
    assert all(path.startswith("a_") for path in selected[0]["rel_paths"])
    assert all(path.startswith("b_") for path in selected[1]["rel_paths"])
    assert harness.count_selected_observations(selected) == 9


def test_selection_metadata_reports_key_and_sequence_index():
    manifest = manifest_two_sequences(n0=4, n1=5)
    selected = harness.select_samples(manifest, 3)
    assert selected[0]["manifest_key"] == "a-key"
    assert selected[0]["sequence_index"] == 0
    assert selected[0]["observation_count"] == 3
    assert selected[1]["manifest_key"] == "b-key"
    assert selected[1]["sequence_index"] == 1
    assert selected[1]["observation_count"] == 3


def test_malformed_observation_pair_rejected():
    bad_entries = [
        [["lonely.jpg"]],
        [[["a.jpg", 0, "extra"]]],
        [["not-a-pair"]],
    ]
    for bad in bad_entries:
        with pytest.raises(ValueError):
            harness.select_samples({"k1": bad, "k2": [[["ok.jpg", 0]]]}, 9)


def test_invalid_rel_path_rejected():
    for bad_rel in ["", "   ", None, 12]:
        with pytest.raises(ValueError):
            harness.select_samples(
                {"k1": [[[bad_rel, 0]]], "k2": [[["ok.jpg", 0]]]}, 9
            )


def test_selection_preserves_labels_exactly():
    manifest = {"b-key": [[[["b.jpg", 0]]]], "a-key": [[[["a.jpg", 0]]]]}
    # Nested one level too deep: the "sequence" is not a pair list.
    with pytest.raises(ValueError):
        harness.select_samples(manifest, 9)
    manifest = {"b-key": [[["b.jpg", 7]]], "a-key": [[["a.jpg", -1]]]}
    selected = harness.select_samples(manifest, 9)
    assert selected[0]["labels"] == [-1]
    assert selected[1]["labels"] == [7]


def test_each_selected_sequence_gets_independent_controller():
    manifest = manifest_two_sequences(n0=4, n1=5)
    selected = harness.select_samples(manifest, 9)
    built = []

    class StubController(object):
        def __init__(self, slot_id):
            self.slot_id = slot_id

    counters = harness.new_comparison_counters()
    controllers = []

    def factory(slot_id):
        built.append(slot_id)
        return StubController(slot_id)

    for sample in selected:
        controller, failure = harness.create_controller_or_fail(
            factory,
            "CONFORMANCE",
            counters,
            "dataset",
            sample["observation_count"],
            "controller_construction",
        )
        assert failure is None
        controllers.append(controller)
    assert built == ["CONFORMANCE", "CONFORMANCE"]
    assert len(controllers) == 2
    assert controllers[0] is not controllers[1]
    assert counters["dataset_compared"] == 0
    assert counters["dataset_failed"] == 0


def test_device_schema_shape_many_keys_variable_lengths():
    manifest = {}
    for index in range(960):
        key = "2015-11-20|01|%04d" % index
        length = 19 + (index % 4)
        manifest[key] = [
            [["k%04d_%d.jpg" % (index, i), i % 2] for i in range(length)]
        ]
    selected = harness.select_samples(manifest, 9)
    assert len(selected) == 2
    assert [item["manifest_key"] for item in selected] == [
        "2015-11-20|01|0000", "2015-11-20|01|0001",
    ]
    assert [item["observation_count"] for item in selected] == [9, 9]
    assert harness.count_selected_observations(selected) == 18
    assert harness.validate_selection(selected) == 18
    assert selected[0]["rel_paths"][0] == "k0000_0.jpg"
    assert selected[0]["rel_paths"][-1] == "k0000_8.jpg"
    assert selected[1]["rel_paths"][0] == "k0001_0.jpg"
    assert selected[1]["rel_paths"][-1] == "k0001_8.jpg"


def test_no_observation_result_cannot_pass():
    ref = {
        "signal_equal": True,
        "tensor_equal": True,
        "prediction": None,
        "invoked": False,
        "state": 1,
        "change_score": 0.0,
        "reason": "retained",
        "observations_since_classification": 1,
    }
    # Empty comparison sets are rejected upstream; an empty selection raises.
    with pytest.raises(ValueError):
        harness.validate_selection([])
    # A zero-length audit control is rejected as well.
    with pytest.raises(ValueError):
        harness.build_audit_control(np.zeros((4, 4, 3), dtype=np.uint8),
                                    length=0)


def _obs(**overrides):
    base = {
        "signal_equal": True,
        "tensor_equal": True,
        "prediction": 1,
        "invoked": True,
        "state": 1,
        "change_score": None,
        "reason": "first_observation",
        "observations_since_classification": 0,
    }
    base.update(overrides)
    return base


def test_signal_mismatch_detected():
    result = harness.compare_observation(_obs(), _obs(signal_equal=False))
    assert result["signal_match"] is False
    assert result["pass"] is False


def test_tensor_mismatch_detected():
    result = harness.compare_observation(_obs(), _obs(tensor_equal=False))
    assert result["tensor_match"] is False
    assert result["pass"] is False


def test_prediction_mismatch_detected():
    ref = _obs(prediction=1)
    new = _obs(prediction=0)
    result = harness.compare_observation(ref, new)
    assert result["prediction_match"] is False
    assert result["pass"] is False


def test_retained_prediction_must_both_be_none():
    ref = _obs(invoked=False, prediction=None, state=1,
               change_score=0.0, reason="retained",
               observations_since_classification=1)
    new = _obs(invoked=False, prediction=1, state=1,
               change_score=0.0, reason="retained",
               observations_since_classification=1)
    result = harness.compare_observation(ref, new)
    assert result["prediction_match"] is False
    assert result["pass"] is False


def test_invocation_mismatch_detected():
    ref = _obs(invoked=True, prediction=1)
    new = _obs(invoked=False, prediction=None)
    result = harness.compare_observation(ref, new)
    assert result["invoked_match"] is False
    assert result["pass"] is False


def test_state_mismatch_detected():
    result = harness.compare_observation(_obs(state=1), _obs(state=0))
    assert result["state_match"] is False
    assert result["pass"] is False


def test_change_score_mismatch_detected():
    ref = _obs(invoked=False, prediction=None, state=1,
               change_score=0.0, reason="retained",
               observations_since_classification=3)
    new = _obs(invoked=False, prediction=None, state=1,
               change_score=5.0, reason="retained",
               observations_since_classification=3)
    result = harness.compare_observation(ref, new)
    assert result["change_match"] is False
    assert result["pass"] is False


def test_change_score_tolerance_documented():
    ref = _obs(invoked=False, prediction=None, state=1,
               change_score=1.0, reason="retained",
               observations_since_classification=1)
    new = _obs(invoked=False, prediction=None, state=1,
               change_score=1.0 + 1e-7, reason="retained",
               observations_since_classification=1)
    assert harness.compare_observation(ref, new)["pass"] is True
    assert harness.CHANGE_TOLERANCE == pytest.approx(1e-6)


def test_reason_mismatch_detected():
    result = harness.compare_observation(
        _obs(reason="change"), _obs(reason="periodic_audit")
    )
    assert result["reason_match"] is False
    assert result["pass"] is False


def test_audit_counter_mismatch_detected():
    result = harness.compare_observation(
        _obs(observations_since_classification=0),
        _obs(observations_since_classification=7),
    )
    assert result["since_match"] is False
    assert result["pass"] is False


def test_matching_observation_passes():
    assert harness.compare_observation(_obs(), _obs())["pass"] is True


def test_reconstruct_first_observation_and_retained():
    diagnostics = harness.reconstruct_reference_diagnostics(
        [np.zeros((2, 2)), np.zeros((2, 2))],
        [{"invoked": True, "state": 1}, {"invoked": False, "state": 1}],
    )
    assert diagnostics[0]["reason"] == "first_observation"
    assert diagnostics[0]["change_score"] is None
    assert diagnostics[0]["observations_since_classification"] == 0
    assert diagnostics[1]["reason"] == "retained"
    assert diagnostics[1]["change_score"] == pytest.approx(0.0)
    assert diagnostics[1]["observations_since_classification"] == 1


def test_reconstruct_change_takes_precedence_over_audit():
    signals = [np.zeros((2, 2))] + [np.zeros((2, 2)) for _ in range(7)]
    signals.append(np.full((2, 2), 50.0))
    recs = [{"invoked": True, "state": 1}]
    recs += [{"invoked": False, "state": 1} for _ in range(7)]
    recs.append({"invoked": True, "state": 0})
    diagnostics = harness.reconstruct_reference_diagnostics(signals, recs)
    assert diagnostics[-1]["reason"] == "change"
    assert diagnostics[-1]["observations_since_classification"] == 0


def test_reconstruct_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        harness.reconstruct_reference_diagnostics([], [])
    with pytest.raises(ValueError):
        harness.reconstruct_reference_diagnostics(
            [np.zeros((2, 2))],
            [{"invoked": True, "state": 1}, {"invoked": False, "state": 1}],
        )


def test_periodic_audit_control_sequence():
    """Identical-signal control must audit at exactly the 9th observation."""
    from jetson_cv.runtime.b2 import B2SlotController

    crop = np.full((8, 8, 3), 7, dtype=np.uint8)
    # Bypasses cv2 by feeding precomputed zero signals through the
    # reconstruction helper while the real controller observes the crop.
    signals = [np.zeros((4, 4)) for _ in range(10)]
    controller = B2SlotController("AUDIT", lambda observed: 1)
    results = [controller.observe(crop) for _ in range(10)]
    ref_recs = [
        {"invoked": result.invoked, "state": result.state}
        for result in results
    ]
    diagnostics = harness.reconstruct_reference_diagnostics(signals, ref_recs)
    reasons = [item["reason"] for item in diagnostics]
    assert reasons[0] == "first_observation"
    assert reasons[1:8] == ["retained"] * 7
    assert reasons[8] == "periodic_audit"
    assert reasons[9] == "retained"
    assert [item["observations_since_classification"] for item in diagnostics] == [
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1,
    ]
    assert [result.reason for result in results] == reasons
    control = harness.build_audit_control(crop)
    assert len(control) == harness.AUDIT_CONTROL_LENGTH == 10


def test_frozen_config_validation():
    assert harness.validate_frozen_config({"thr": 12.0, "audit": 8}) is True
    with pytest.raises(ValueError):
        harness.validate_frozen_config({"thr": 11.9, "audit": 8})
    with pytest.raises(ValueError):
        harness.validate_frozen_config({"thr": 12.0, "audit": 7})
    with pytest.raises(ValueError):
        harness.validate_frozen_config({})


def test_main_rejects_zero_limit_without_pass(tmp_path, capsys):
    exit_code = harness.main(["--limit", "0"])
    assert exit_code == 2
    report = __import__("json").loads(capsys.readouterr().out)
    assert report["status"] == "NOT_RUN"
    assert report["match"] is False
    assert report["total_compared_observations"] == 0


# ---------------------------------------------------------------------------
# Phase 4.3.2: FAIL versus NOT_RUN semantics, strict predictions, accounting.
# ---------------------------------------------------------------------------

def test_missing_crop_before_any_comparison_is_fail_not_not_run():
    # A selected crop that cannot be read starts the comparison process and
    # then fails: execution failure with zero successful comparisons is FAIL.
    assert harness.finalize_status(
        compared_total=0, all_match=False, execution_failed=True
    ) == "FAIL"


def test_all_runtime_observations_raising_is_fail():
    # Every runtime observation raising before comparison leaves compared=0
    # but the process started and failed: FAIL, never NOT_RUN.
    counters = harness.new_comparison_counters()
    for _ in range(3):
        harness.record_failed_observation(counters, "dataset")
    assert counters["total_compared"] == 0
    assert counters["dataset_failed"] == 3
    assert harness.finalize_status(
        compared_total=counters["total_compared"],
        all_match=False,
        execution_failed=True,
    ) == "FAIL"


def test_reference_execution_failure_is_fail():
    assert harness.finalize_status(
        compared_total=0, all_match=False, execution_failed=True
    ) == "FAIL"


def test_prerequisite_failure_before_comparison_is_not_run():
    # Hash/config/selection/CUDA aborts happen before the comparison process
    # starts: NOT_RUN, never PASS and never a masked FAIL.
    assert harness.finalize_status(
        compared_total=0, all_match=True, execution_failed=False
    ) == "NOT_RUN"


def test_genuine_all_matching_run_is_pass():
    status = harness.finalize_status(
        compared_total=4, all_match=True, execution_failed=False
    )
    assert status == "PASS"


@pytest.mark.parametrize("bad", [True, False])
def test_boolean_predictions_are_rejected(bad):
    ref = _obs(invoked=True, prediction=bad)
    new = _obs(invoked=True, prediction=1)
    assert harness.compare_observation(ref, new)["pass"] is False
    ref = _obs(invoked=True, prediction=1)
    new = _obs(invoked=True, prediction=bad)
    result = harness.compare_observation(ref, new)
    assert result["prediction_match"] is False
    assert result["pass"] is False


@pytest.mark.parametrize("value", [0, 1])
def test_integer_predictions_accepted(value):
    assert harness.compare_observation(
        _obs(invoked=True, prediction=value),
        _obs(invoked=True, prediction=value),
    )["pass"] is True


@pytest.mark.parametrize(
    "value", [np.int32(0), np.int32(1), np.int64(0), np.int64(1)]
)
def test_numpy_integer_predictions_accepted(value):
    assert harness.compare_observation(
        _obs(invoked=True, prediction=value),
        _obs(invoked=True, prediction=int(value)),
    )["pass"] is True


def test_none_predictions_only_when_both_retained():
    retained = _obs(
        invoked=False, prediction=None, state=1,
        change_score=0.0, reason="retained",
        observations_since_classification=2,
    )
    assert harness.compare_observation(retained, retained)["pass"] is True
    invoked = _obs(invoked=True, prediction=1)
    result = harness.compare_observation(invoked, retained)
    assert result["prediction_match"] is False
    assert result["pass"] is False
    result = harness.compare_observation(retained, invoked)
    assert result["prediction_match"] is False
    assert result["pass"] is False


def test_accounting_separates_dataset_and_audit_control():
    counters = harness.new_comparison_counters()
    harness.record_comparison(counters, "dataset", True)
    harness.record_comparison(counters, "dataset", False)
    harness.record_comparison(counters, "audit_control", True)
    assert counters["dataset_compared"] == 2
    assert counters["audit_control_compared"] == 1
    assert counters["total_compared"] == 3
    assert counters["total_compared"] == (
        counters["dataset_compared"]
        + counters["audit_control_compared"]
    )
    assert counters["dataset_failed"] == 1
    assert counters["audit_control_failed"] == 0


def test_failed_observations_are_not_counted_as_compared():
    counters = harness.new_comparison_counters()
    harness.record_failed_observation(counters, "dataset")
    harness.record_failed_observation(counters, "audit_control")
    assert counters["dataset_failed"] == 1
    assert counters["audit_control_failed"] == 1
    assert counters["total_compared"] == 0
    assert counters["dataset_compared"] == 0
    assert counters["audit_control_compared"] == 0


def test_final_status_and_exit_code_agree():
    assert harness.exit_code_for_status("PASS") == 0
    assert harness.exit_code_for_status("FAIL") == 1
    assert harness.exit_code_for_status("NOT_RUN") == 1
    for status, match, failed in [
        ("PASS", True, False),
        ("FAIL", False, True),
        ("NOT_RUN", False, False),
    ]:
        decided = harness.finalize_status(
            compared_total=2 if status == "PASS" else 0,
            all_match=match,
            execution_failed=failed,
        )
        assert decided == status
        assert (harness.exit_code_for_status(decided) == 0) == (
            decided == "PASS"
        )


# ---------------------------------------------------------------------------
# Phase 4.3.3: exception boundaries, sequence abort, setup NOT_RUN.
# ---------------------------------------------------------------------------

import json  # noqa: E402


class FakeResult(object):
    def __init__(self, invoked, prediction, state, change_score, reason,
                 since):
        self.invoked = invoked
        self.prediction = prediction
        self.state = state
        self.change_score = change_score
        self.reason = reason
        self.observations_since_classification = since


class FakeController(object):
    def __init__(self, length, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at
        self.length = length

    def observe(self, crop):
        index = self.calls
        self.calls += 1
        if self.fail_at is not None and index == self.fail_at:
            raise RuntimeError("simulated classifier failure")
        if index == 0:
            return FakeResult(True, 1, 1, None, "first_observation", 0)
        return FakeResult(False, None, 1, 0.0, "retained", index)


def sequence_fixture(length=4):
    crops = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(length)]
    sequence = [(crop, 0) for crop in crops]
    records = [
        {"invoked": index == 0, "state": 1} for index in range(length)
    ]
    predictions = [1]
    signals = [np.zeros((3, 3)) for _ in range(length)]
    diagnostics = []
    for index in range(length):
        if index == 0:
            diagnostics.append(
                {
                    "change_score": None,
                    "reason": "first_observation",
                    "observations_since_classification": 0,
                }
            )
        else:
            diagnostics.append(
                {
                    "change_score": 0.0,
                    "reason": "retained",
                    "observations_since_classification": index,
                }
            )
    return sequence, records, predictions, signals, diagnostics


def run_fixture(group="dataset", length=4, fail_at=None, counters=None,
                **overrides):
    sequence, records, predictions, signals, diagnostics = (
        sequence_fixture(length)
    )
    if counters is None:
        counters = harness.new_comparison_counters()
    kwargs = {
        "runtime_tensor": lambda crop: np.zeros((1, 3, 8, 8)),
        "reference_tensor": lambda crop: np.zeros((1, 3, 8, 8)),
        "runtime_signal": lambda crop: np.zeros((3, 3)),
        "array_equal": np.array_equal,
    }
    kwargs.update(overrides)
    outcome = harness.compare_sequence(
        group,
        sequence,
        records,
        predictions,
        signals,
        diagnostics,
        FakeController(length, fail_at=fail_at),
        counters,
        **kwargs
    )
    return outcome, counters


def test_dataset_preprocessing_failure_generates_fail():
    calls = {"n": 0}

    def boom(crop):
        index = calls["n"]
        calls["n"] += 1
        if index == 1:
            raise RuntimeError("synthetic preprocess blowup")
        return np.zeros((1, 3, 8, 8))

    outcome, counters = run_fixture(length=4, fail_at=None, runtime_tensor=boom)
    assert outcome["aborted"] is True
    assert outcome["error"].startswith("runtime_tensor:")
    assert counters["dataset_compared"] == 1
    assert counters["dataset_failed"] == 3
    assert harness.finalize_status(
        counters["total_compared"], False, True
    ) == "FAIL"


def test_reference_signal_generation_failure_generates_fail():
    counters = harness.new_comparison_counters()
    report = harness.sequence_failure(
        counters, "dataset", 4, "reference_signal", RuntimeError("sig boom")
    )
    assert counters["dataset_compared"] == 0
    assert counters["dataset_failed"] == 4
    assert report["error"].startswith("reference_signal:")
    assert report["pass"] is False
    assert harness.finalize_status(0, False, True) == "FAIL"


def test_runtime_signal_generation_failure_generates_fail():
    calls = {"n": 0}

    def boom(crop):
        index = calls["n"]
        calls["n"] += 1
        if index == 1:
            raise RuntimeError("synthetic signal blowup")
        return np.zeros((3, 3))

    outcome, counters = run_fixture(length=4, fail_at=None, runtime_signal=boom)
    assert outcome["aborted"] is True
    assert outcome["error"].startswith("runtime_signal:")
    assert counters["dataset_compared"] == 1
    assert counters["dataset_failed"] == 3
    assert harness.finalize_status(1, False, True) == "FAIL"


def test_classifier_exception_aborts_current_sequence():
    outcome, counters = run_fixture(length=4, fail_at=1)
    assert outcome["aborted"] is True
    assert outcome["error"].startswith("controller_observe:")
    assert len(outcome["obs"]) == 2
    assert outcome["obs"][1]["pass"] is False


def test_unprocessed_dataset_tail_counted_failed_once():
    outcome, counters = run_fixture(length=4, fail_at=1)
    assert counters["dataset_compared"] == 1
    assert counters["dataset_failed"] == 3
    assert (
        counters["dataset_compared"] + counters["dataset_failed"] == 4
    )


def test_no_observations_after_failure_reported_as_compared():
    outcome, counters = run_fixture(length=6, fail_at=2)
    compared_rows = [
        row for row in outcome["obs"] if "pass" in row and "error" not in row
    ]
    assert len(compared_rows) == 2
    assert [row["index"] for row in compared_rows] == [0, 1]
    assert counters["dataset_compared"] == 2
    assert counters["dataset_failed"] == 4


def test_next_independent_sequence_starts_fresh():
    counters = harness.new_comparison_counters()
    first_outcome, counters = run_fixture(
        length=3, fail_at=1, counters=counters
    )
    second_outcome, counters = run_fixture(
        length=3, fail_at=None, counters=counters
    )
    assert first_outcome["aborted"] is True
    assert second_outcome["aborted"] is False
    assert second_outcome["obs"][0]["invoked_new"] is True
    assert counters["dataset_compared"] == 1 + 3
    assert counters["dataset_failed"] == 2


def test_audit_control_failure_aborts_remaining():
    outcome, counters = run_fixture(
        group="audit_control", length=10, fail_at=2
    )
    assert outcome["aborted"] is True
    assert outcome["error"].startswith("controller_observe:")
    assert len(outcome["obs"]) == 3
    assert counters["audit_control_compared"] == 2
    assert counters["audit_control_failed"] == 8


def test_audit_control_tail_counted_exactly_once():
    _outcome, counters = run_fixture(
        group="audit_control", length=10, fail_at=2
    )
    assert (
        counters["audit_control_compared"]
        + counters["audit_control_failed"]
        == 10
    )
    assert counters["dataset_compared"] == 0
    assert counters["dataset_failed"] == 0


def test_model_initialization_failure_is_not_run():
    report = harness._fail_report(9, "placeholder", "init")
    report["status"] = "PASS"
    report["total_compared_observations"] = 3

    def boom():
        raise RuntimeError("model init failed")

    ok, value = harness.setup_step(report, "model_init", boom)
    assert ok is False
    assert value is None
    assert report["status"] == "NOT_RUN"
    assert report["match"] is False
    assert report["total_compared_observations"] == 0
    assert report["error"] == {
        "stage": "model_init",
        "message": "model_init: model init failed",
    }


def test_reference_module_loading_failure_is_not_run():
    report = harness._fail_report(9, "placeholder", "init")

    def broken_loader(path):
        raise ImportError("synthetic reference module failure")

    ok, _module = harness.setup_step(
        report,
        "reference_module",
        lambda: harness.load_reference_module(
            "/synthetic/nano_replay.py", module_loader=broken_loader
        ),
    )
    assert ok is False
    assert report["status"] == "NOT_RUN"
    assert "reference_module" in report["error"]["stage"]
    assert "synthetic reference module failure" in report["error"]["message"]


def test_cuda_model_initialization_failure_is_not_run():
    report = harness._fail_report(9, "placeholder", "init")

    def cuda_boom():
        raise RuntimeError("synthetic CUDA init failure")

    ok, _value = harness.setup_step(report, "reference_cuda", cuda_boom)
    assert ok is False
    assert report["status"] == "NOT_RUN"
    assert report["error"]["stage"] == "reference_cuda"
    assert "synthetic CUDA init failure" in report["error"]["message"]
    assert report["total_compared_observations"] == 0


def test_error_reports_are_valid_json_with_stage_and_message(capsys):
    report = harness._fail_report(9, "placeholder", "init")
    harness.setup_step(
        report, "adapter_model_create", lambda: 1 / 0
    )
    harness.emit_report(report)
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["status"] == "NOT_RUN"
    assert parsed["error"]["stage"] == "adapter_model_create"
    assert "division by zero" in parsed["error"]["message"]


def test_accounting_invariants_hold_with_mixed_groups():
    counters = harness.new_comparison_counters()
    harness.record_comparison(counters, "dataset", True)
    harness.record_comparison(counters, "dataset", False)
    harness.record_comparison(counters, "audit_control", True)
    harness.record_failed_observation(counters, "dataset")
    harness.record_failed_observations(counters, "audit_control", 3)
    assert counters["total_compared"] == (
        counters["dataset_compared"]
        + counters["audit_control_compared"]
    )
    assert counters["dataset_compared"] == 2
    # One produced comparison failed, plus one observation that never compared.
    assert counters["dataset_failed"] == 2
    assert counters["audit_control_compared"] == 1
    assert counters["audit_control_failed"] == 3
    assert counters["total_compared"] == 3


# ---------------------------------------------------------------------------
# Phase 4.3.4: non-fatal metadata, crop/controller failures, CLI JSON errors.
# ---------------------------------------------------------------------------

def _raising_importer(exc):
    def importer(name):
        raise exc

    return importer


def test_safe_module_version_handles_import_error():
    version = harness.safe_module_version(
        "torch", importer=_raising_importer(ImportError("absent"))
    )
    assert version == "MISSING"


def test_safe_module_version_handles_os_error():
    version = harness.safe_module_version(
        "cv2", importer=_raising_importer(OSError("native lib failed"))
    )
    assert version.startswith("ERROR: OSError:")
    assert "native lib failed" in version


def test_safe_module_version_handles_runtime_error():
    version = harness.safe_module_version(
        "numpy", importer=_raising_importer(RuntimeError("probe blew up"))
    )
    assert version.startswith("ERROR: RuntimeError:")
    assert "probe blew up" in version


def test_environment_failure_never_suppresses_json(capsys):
    report = harness._fail_report(9, "placeholder", "init")
    report["environment"] = harness.environment_report(
        probe=True, importer=_raising_importer(OSError("metadata boom"))
    )
    harness.emit_report(report)
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["status"] == "NOT_RUN"
    assert parsed["environment"]["torch"].startswith("ERROR: OSError:")
    assert parsed["environment"]["cv2"].startswith("ERROR: OSError:")


def test_dataset_imread_none_is_structured_failure():
    with pytest.raises(harness.CropLoadError) as excinfo:
        harness.load_dataset_crops(
            ["selected/a.jpg"], "/spot", lambda path: None
        )
    assert excinfo.value.rel_path == "selected/a.jpg"
    assert "imread returned None" in str(excinfo.value)


def test_dataset_imread_exception_preserves_message():
    class FakeCvError(Exception):
        pass

    def imread(path):
        raise FakeCvError("decoder exploded")

    with pytest.raises(harness.CropLoadError) as excinfo:
        harness.load_dataset_crops(["b.jpg"], "/spot", imread)
    assert excinfo.value.rel_path == "b.jpg"
    assert "FakeCvError" in str(excinfo.value)
    assert "decoder exploded" in str(excinfo.value)


def test_crop_loading_failure_counts_all_observations_once():
    counters = harness.new_comparison_counters()
    try:
        harness.load_dataset_crops(["a.jpg"], "/spot", lambda path: None)
    except harness.CropLoadError as exc:
        seq = harness.sequence_failure(
            counters, "dataset", 4, "dataset_crop_read", exc
        )
    assert seq["pass"] is False
    assert seq["error"].startswith("dataset_crop_read:")
    assert counters["dataset_compared"] == 0
    assert counters["dataset_failed"] == 4
    assert harness.finalize_status(0, False, True) == "FAIL"


def test_dataset_controller_construction_failure_counts_all():
    counters = harness.new_comparison_counters()

    def factory(slot_id):
        raise RuntimeError("controller factory failed")

    controller, failure = harness.create_controller_or_fail(
        factory, "CONFORMANCE", counters, "dataset", 4,
        "controller_construction",
    )
    assert controller is None
    assert failure["error"].startswith("controller_construction:")
    assert counters["dataset_compared"] == 0
    assert counters["dataset_failed"] == 4


def test_later_sequence_gets_fresh_controller():
    calls = []

    def factory(slot_id):
        calls.append(slot_id)
        if len(calls) == 1:
            raise RuntimeError("first construction failed")
        return FakeController(2)

    counters = harness.new_comparison_counters()
    first, first_failure = harness.create_controller_or_fail(
        factory, "CONFORMANCE", counters, "dataset", 2,
        "controller_construction",
    )
    second, second_failure = harness.create_controller_or_fail(
        factory, "CONFORMANCE", counters, "dataset", 2,
        "controller_construction",
    )
    assert first is None and first_failure is not None
    assert second is not None and second_failure is None
    assert calls == ["CONFORMANCE", "CONFORMANCE"]
    assert counters["dataset_failed"] == 2
    assert counters["dataset_compared"] == 0


def test_audit_controller_construction_failure_counts_all():
    counters = harness.new_comparison_counters()

    def factory(slot_id):
        raise RuntimeError("audit controller failed")

    controller, failure = harness.create_controller_or_fail(
        factory, "AUDIT_CONTROL", counters, "audit_control", 10,
        "audit_controller_construction",
    )
    assert controller is None
    assert failure["error"].startswith("audit_controller_construction:")
    assert counters["audit_control_compared"] == 0
    assert counters["audit_control_failed"] == 10
    assert counters["dataset_failed"] == 0


def test_invalid_non_numeric_limit_emits_json(capsys):
    exit_code = harness.main(["--limit", "abc"])
    parsed = json.loads(capsys.readouterr().out)
    assert exit_code != 0
    assert parsed["status"] == "NOT_RUN"
    assert parsed["match"] is False
    assert parsed["total_compared_observations"] == 0
    assert parsed["error"]["stage"] == "arguments"
    assert "abc" in parsed["error"]["message"]


def test_invalid_argument_report_has_stage_and_message(capsys):
    exit_code = harness.main(["--unknown-flag"])
    parsed = json.loads(capsys.readouterr().out)
    assert exit_code != 0
    assert parsed["status"] == "NOT_RUN"
    assert parsed["error"]["stage"] == "arguments"
    assert "unknown" in parsed["error"]["message"].lower()


def test_status_semantics_still_hold():
    assert harness.finalize_status(1, True, False) == "PASS"
    assert harness.finalize_status(0, False, True) == "FAIL"
    assert harness.finalize_status(0, True, False) == "NOT_RUN"
    assert harness.exit_code_for_status("PASS") == 0
    assert harness.exit_code_for_status("FAIL") != 0
    assert harness.exit_code_for_status("NOT_RUN") != 0


def test_accounting_invariants_under_mixed_sequences():
    counters = harness.new_comparison_counters()

    # Dataset sequence: one comparison, then failure with tail.
    outcome, counters = run_fixture(
        length=4, fail_at=1, counters=counters
    )
    assert outcome["aborted"] is True
    # Independent successful dataset sequence.
    outcome2, counters = run_fixture(
        length=3, fail_at=None, counters=counters
    )
    assert outcome2["aborted"] is False
    # Audit-control sequence aborting at observation 2.
    outcome3, counters = run_fixture(
        group="audit_control", length=10, fail_at=2, counters=counters
    )
    assert outcome3["aborted"] is True

    assert counters["dataset_compared"] == 4
    assert counters["dataset_failed"] == 3
    assert counters["audit_control_compared"] == 2
    assert counters["audit_control_failed"] == 8
    assert counters["total_compared"] == 6
    assert counters["total_compared"] == (
        counters["dataset_compared"]
        + counters["audit_control_compared"]
    )
    assert (
        counters["dataset_compared"] + counters["dataset_failed"] == 7
    )
    assert (
        counters["audit_control_compared"]
        + counters["audit_control_failed"]
        == 10
    )
