"""Host-side tests for Nano conformance helpers (synthetic, no Jetson/CUDA)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reports" / "consolidation"))

import phase43_nano_conformance as harness  # noqa: E402


def manifest_two_segments(n0=3, n1=2):
    seg0 = [["s0_%d.jpg" % i, i % 2] for i in range(n0)]
    seg1 = [["s1_%d.jpg" % i, (i + 1) % 2] for i in range(n1)]
    return {"b-key": [seg0, seg1], "a-key": [seg0, seg1]}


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


def test_insufficient_segments_rejected():
    with pytest.raises(ValueError):
        harness.select_samples({"only": [[["a.jpg", 0]]]}, 9)


def test_empty_selected_sequence_rejected():
    with pytest.raises(ValueError):
        harness.select_samples({"k": [[], [["a.jpg", 0]]]}, 9)


def test_valid_deterministic_selection():
    manifest = manifest_two_segments(n0=4, n1=5)
    first = harness.select_samples(manifest, 3)
    second = harness.select_samples(manifest, 3)
    assert first == second
    assert first[0]["manifest_key"] == "a-key"
    assert [item["segment_index"] for item in first] == [0, 1]
    assert first[0]["rel_paths"] == ["s0_0.jpg", "s0_1.jpg", "s0_2.jpg"]
    assert first[1]["rel_paths"] == ["s1_0.jpg", "s1_1.jpg", "s1_2.jpg"]
    assert harness.validate_selection(first) == 6
    assert harness.count_selected_observations(first) == 6


def test_selection_truncation_to_limit():
    manifest = manifest_two_segments(n0=12, n1=12)
    selected = harness.select_samples(manifest, 9)
    assert [item["observation_count"] for item in selected] == [9, 9]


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
