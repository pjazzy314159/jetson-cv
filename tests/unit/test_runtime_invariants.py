"""Frame-accounting invariants, portable references, event identity and
classifier-descriptor consistency (Phase 4.7E).

Synthetic full-frame fixtures generated per test; nothing committed. Host only.
"""

import json
import os
import shutil
import sys

import numpy as np
import pytest

from jetson_cv.runtime.b2 import B2SlotController
from jetson_cv.runtime.events import (
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    build_classifier_descriptor,
    compute_run_identity,
    event_problems,
    make_event,
    portable_image_ref,
    sanitize_image_ref,
    validate_classifier_descriptor,
    validate_event_sequence,
)
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
    ImageSequenceError,
    MeanIntensityTestClassifier,
    run_image_replay,
)
from jetson_cv.runtime.roi import parse_roi_config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(REPO_ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import image_replay  # noqa: E402

FRAME_W = 320
FRAME_H = 240


# ------------------------------------------------------------------ helpers


def make_frame(a1, a2, background=30):
    """SYNTHETIC_TEST_FIXTURE: full frame with two filled slot rectangles."""
    image = np.full((FRAME_H, FRAME_W, 3), background, dtype=np.uint8)
    image[40:100, 40:100] = a1
    image[40:100, 180:240] = a2
    return image


def write_frames(directory, pairs):
    import cv2

    os.makedirs(str(directory), exist_ok=True)
    paths = []
    for index, values in enumerate(pairs):
        path = os.path.join(str(directory), "frame_%03d.png" % index)
        cv2.imwrite(path, make_frame(*values))
        paths.append(path)
    return paths


def roi_config(slots=None):
    return parse_roi_config({
        "schema_version": 1,
        "camera_id": "synthetic-fixture",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": slots if slots is not None else [
            {"slot_id": "A1", "polygon": [[40 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 100 / 240.0],
                                          [40 / 320.0, 100 / 240.0]]},
            {"slot_id": "A2", "polygon": [[180 / 320.0, 40 / 240.0],
                                          [240 / 320.0, 40 / 240.0],
                                          [240 / 320.0, 100 / 240.0],
                                          [180 / 320.0, 100 / 240.0]]},
        ],
    })


def thin_slots():
    return [
        {"slot_id": "A1", "polygon": [[0.5000, 0.2], [0.5001, 0.2],
                                      [0.5001, 0.4]]},
        {"slot_id": "A2", "polygon": [[0.6000, 0.2], [0.6001, 0.2],
                                      [0.6001, 0.4]]},
    ]


def assert_frame_invariants(report):
    """Every frame accounting assertion used by this module goes through here."""
    c = report["summary"]["counters"]
    assert c["frames_expected"] == (c["frames_attempted"]
                                    + c["frames_not_attempted"]), c
    assert c["frames_attempted"] == (c["frames_processed"]
                                     + c["frames_failed"]), c
    assert c["frames_processed"] + c["frames_failed"] <= c["frames_expected"], c
    assert c["frames_decoded"] <= c["frames_attempted"], c
    assert c["frames_failed"] <= len(report["frames"]) + 1, c
    assert c["observations_succeeded"] + c["observations_failed"] <= (
        c["observations_due"]), c
    # A classifier may be entered for observations that then fail, so
    # invocations are bounded by due observations, not by successes.
    assert c["classifier_invocations"] <= c["observations_due"], c
    return c


def run(directory, pairs, classifier=None, roi=None, labels=None, **kwargs):
    paths = write_frames(directory, pairs)
    return run_image_replay(
        paths, roi or roi_config(),
        classifier or MeanIntensityTestClassifier(),
        image_labels=labels, **kwargs)


# ------------------------------------------------------------ §1 accounting


def test_two_crop_failures_count_one_failed_frame(tmp_path):
    report = run(tmp_path / "f", [(200, 0)], roi=roi_config(thin_slots()))
    counters = assert_frame_invariants(report)
    assert counters["frames_expected"] == 1
    assert counters["frames_attempted"] == 1
    assert counters["frames_decoded"] == 1
    assert counters["frames_processed"] == 0
    assert counters["frames_failed"] == 1
    assert counters["frames_not_attempted"] == 0
    assert len(report["summary"]["errors"]) == 2, "two errors, one failed frame"
    assert counters["observations_failed"] == 2
    assert report["status"] == STATUS_PARTIAL
    assert report["frames"][0]["failed"] is True


def test_one_successful_slot_and_one_failed_slot(tmp_path, monkeypatch):
    original = B2SlotController.observe

    def fail_a1(self, crop):
        if self.slot_id == "A1":
            raise RuntimeError("controller failure")
        return original(self, crop)

    monkeypatch.setattr(B2SlotController, "observe", fail_a1)
    report = run(tmp_path / "f", [(200, 0)])
    counters = assert_frame_invariants(report)
    assert counters["frames_processed"] == 0
    assert counters["frames_failed"] == 1
    assert counters["observations_succeeded"] == 1, "A2 still succeeded"
    assert counters["observations_failed"] == 1
    assert len(report["events"]) == 1, "A2's initialization event is kept"
    assert report["events"][0]["slot_id"] == "A2"
    assert report["frames"][0]["failed"] is True


def test_preview_failure_after_successful_classification(tmp_path):
    def broken_preview(frame, config, observations):
        raise IOError("cannot write preview")

    report = run(tmp_path / "f", [(200, 0)], preview_writer=broken_preview)
    counters = assert_frame_invariants(report)
    assert counters["frames_processed"] == 0
    assert counters["frames_failed"] == 1
    assert counters["observations_succeeded"] == 2
    assert len(report["events"]) == 2, "events survive a preview failure"
    assert report["frames"][0]["failed"] is True
    assert report["summary"]["errors"][0]["category"] == "preview"


def test_corrupt_first_frame_accounting(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0)])
    with open(paths[0], "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    counters = assert_frame_invariants(report)
    assert counters["frames_attempted"] == 1
    assert counters["frames_decoded"] == 0
    assert counters["frames_failed"] == 1
    assert counters["frames_not_attempted"] == 1
    assert report["status"] == STATUS_FAILED
    # The corrupt entry keeps a stable failed-frame record.
    assert len(report["frames"]) == 1
    failed = report["frames"][0]
    assert failed["frame_index"] == 0
    assert failed["failed"] is True
    assert failed["error_category"] == "frame_read"
    assert failed["image_id"].startswith("f0000-")
    assert failed["observations"] == []


def test_corrupt_middle_frame_accounting(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0), (10, 10)])
    with open(paths[1], "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    counters = assert_frame_invariants(report)
    assert counters["frames_attempted"] == 2
    assert counters["frames_decoded"] == 1
    assert counters["frames_processed"] == 1
    assert counters["frames_failed"] == 1
    assert counters["frames_not_attempted"] == 1
    assert counters["observations_succeeded"] == 2
    assert report["status"] == STATUS_PARTIAL


def test_classifier_exception_after_entry_accounting(tmp_path):
    class Boom(object):
        def __call__(self, crop):
            raise RuntimeError("boom")

    report = run(tmp_path / "f", [(200, 0)], classifier=Boom())
    counters = assert_frame_invariants(report)
    assert counters["frames_failed"] == 1
    assert counters["observations_failed"] == 2
    assert counters["classifier_invocations"] == 2
    assert {e["category"] for e in report["summary"]["errors"]} == {"classifier"}


def test_b2_processing_failure_before_entry_accounting(tmp_path, monkeypatch):
    original = B2SlotController.observe

    def fail_a1(self, crop):
        if self.slot_id == "A1":
            raise RuntimeError("signal failure")
        return original(self, crop)

    monkeypatch.setattr(B2SlotController, "observe", fail_a1)
    report = run(tmp_path / "f", [(200, 0)])
    counters = assert_frame_invariants(report)
    assert counters["classifier_invocations"] == 1, "A1 never reached the callable"
    assert counters["frames_failed"] == 1
    assert report["summary"]["errors"][0]["category"] == "b2_processing"


def test_complete_run_zero_errors_accounting(tmp_path):
    report = run(tmp_path / "f", [(200, 0), (200, 240)])
    counters = assert_frame_invariants(report)
    assert counters["frames_attempted"] == 2
    assert counters["frames_processed"] == 2
    assert counters["frames_failed"] == 0
    assert counters["frames_not_attempted"] == 0
    assert report["summary"]["errors"] == []
    assert report["status"] == STATUS_COMPLETE


# ------------------------------------------------------- §2 portable refs


@pytest.mark.parametrize("label", [
    "C:/Users/someone/parking/frame_001.png",
    "C:\\Users\\someone\\parking\\frame_001.png",
    "/home/someone/frames/frame_001.png",
    "\\\\server\\share\\frame.png",
    "../outside/frame.png",
    "frames/../../etc/passwd",
    "frames//frame.png",
    "./",
    "",
    None,
    123,
])
def test_non_portable_labels_are_rejected(label):
    assert sanitize_image_ref(label) is None


@pytest.mark.parametrize("label,expected", [
    ("frames/frame_000.png", "frames/frame_000.png"),
    ("./frames/frame_000.png", "frames/frame_000.png"),
    ("frames\\frame_000.png", "frames/frame_000.png"),
    ("a/b/c.jpg", "a/b/c.jpg"),
])
def test_portable_labels_are_normalized(label, expected):
    assert sanitize_image_ref(label) == expected


def test_absolute_entries_get_ordinal_basename_labels():
    assert portable_image_ref("C:\\data\\parking\\frame_001.png", 3) == (
        "frame_0003-frame_001.png")
    assert portable_image_ref("/home/x/frames/a.png", 0) == (
        "frame_0000-a.png")
    assert portable_image_ref("frames/a.png", 7) == "frames/a.png"


def test_cli_absolute_manifest_produces_portable_output(tmp_path):
    one = tmp_path / "abs_one"
    two = tmp_path / "abs_two"
    pairs = [(200, 0), (200, 240)]
    for directory in (one, two):
        paths = write_frames(directory, pairs)
        with open(os.path.join(str(directory), "manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump([str(p) for p in paths], handle)
        with open(os.path.join(str(directory), "roi.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({
                "schema_version": 1, "camera_id": "synthetic-fixture",
                "reference_frame": {"width": FRAME_W, "height": FRAME_H},
                "coordinate_convention": "normalized_topleft_xy",
                "slots": [
                    {"slot_id": "A1", "polygon": [[40 / 320.0, 40 / 240.0],
                                                  [100 / 320.0, 40 / 240.0],
                                                  [100 / 320.0, 100 / 240.0],
                                                  [40 / 320.0, 100 / 240.0]]},
                    {"slot_id": "A2", "polygon": [[180 / 320.0, 40 / 240.0],
                                                  [240 / 320.0, 40 / 240.0],
                                                  [240 / 320.0, 100 / 240.0],
                                                  [180 / 320.0, 100 / 240.0]]},
                ],
            }, handle)

    reports = []
    jsonls = []
    for directory in (one, two):
        out = os.path.join(str(directory), "report.json")
        events = os.path.join(str(directory), "events.jsonl")
        code = image_replay.main([
            "--manifest", os.path.join(str(directory), "manifest.json"),
            "--roi", os.path.join(str(directory), "roi.json"),
            "--out", out, "--events-out", events,
        ])
        assert code == 0
        with open(out, "rb") as handle:
            reports.append(handle.read())
        with open(events, "rb") as handle:
            jsonls.append(handle.read())

    assert reports[0] == reports[1], "absolute inputs must not leak their root"
    assert jsonls[0] == jsonls[1]
    text = reports[0].decode("utf-8")
    for token in ("C:\\\\", "AppData", "Users", str(tmp_path), "abs_one",
                  "abs_two"):
        assert token not in text, token
    report = json.loads(text)
    assert report["frames"][0]["image_ref"] == "frame_0000-frame_000.png"


def test_direct_api_rejects_non_portable_labels(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    with pytest.raises(ImageSequenceError):
        run_image_replay(paths, roi_config(), MeanIntensityTestClassifier(),
                         image_labels=["C:\\Users\\x\\frame_000.png"])
    with pytest.raises(ImageSequenceError):
        run_image_replay(paths, roi_config(), MeanIntensityTestClassifier(),
                         image_labels=["../frame_000.png"])


def test_direct_api_derives_portable_labels_without_hint(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    assert report["frames"][0]["image_ref"] == "frame_0000-frame_000.png"
    assert str(tmp_path) not in json.dumps(report, sort_keys=True)


def test_duplicate_basenames_from_different_dirs_are_distinct(tmp_path):
    first = write_frames(tmp_path / "one" / "frames", [(200, 0)])
    second = write_frames(tmp_path / "two" / "frames", [(10, 200)])
    shutil.copyfile(first[0], second[0])  # identical basename, different dirs
    report = run_image_replay(first + second, roi_config(),
                              MeanIntensityTestClassifier())
    refs = [frame["image_ref"] for frame in report["frames"]]
    ids = [frame["image_id"] for frame in report["frames"]]
    assert len(set(ids)) == 2, "image_id distinguishes the two frames"
    assert all("/" not in ref for ref in refs)


def test_error_references_stay_portable_with_absolute_paths(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0)])
    with open(paths[1], "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    blob = json.dumps(report, sort_keys=True)
    assert str(tmp_path) not in blob
    error = report["summary"]["errors"][0]
    assert error["category"] == "frame_read"
    assert error["frame_index"] == 1
    assert "frame_0001-frame_001.png" in error["error"]


# ------------------------------------------------- §3 event identity rules


def _identity():
    roi = roi_config()
    return compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_TEST_DOUBLE, threshold=127.5))


def _events():
    identity = _identity()
    run_id = identity["run_id"]
    fingerprint = identity["run_fingerprint"]
    return [
        make_event(run_id, fingerprint, 0, 0, "f0000-aaaaaaaaaaaa",
                   "frames/f0.png", "A1", "slot_state_initialized", None, 1,
                   "first_observation", 0, CLASSIFIER_TEST_DOUBLE),
        make_event(run_id, fingerprint, 1, 0, "f0000-aaaaaaaaaaaa",
                   "frames/f0.png", "A2", "slot_state_initialized", None, 0,
                   "first_observation", 0, CLASSIFIER_TEST_DOUBLE),
        make_event(run_id, fingerprint, 2, 1, "f0001-bbbbbbbbbbbb",
                   "frames/f1.png", "A1", "slot_state_changed", 1, 0,
                   "change", 1, CLASSIFIER_TEST_DOUBLE),
    ]


def test_valid_event_sequence_passes_with_and_without_slot_order():
    events = _events()
    assert validate_event_sequence(events) is True
    assert validate_event_sequence(events, slot_order=["A1", "A2"]) is True


def test_wrong_run_id_is_rejected():
    events = _events()
    events[0] = dict(events[0], run_id="run-0000000000000000")
    problems = event_problems(events[0])
    assert any("does not match run_fingerprint" in p for p in problems)


def test_forged_event_id_is_rejected():
    events = _events()
    events[1] = dict(events[1], event_id="evt-0000000000000000")
    problems = event_problems(events[1])
    assert any("does not match its contents" in p for p in problems)


@pytest.mark.parametrize("bad", [
    "img-0001", "f0001-ZZZZZZZZZZZZ", "f1-aaaaaaaaaaaa",
    "f0001-aaaaaaaaaa", "0001-aaaaaaaaaaaa", "f0001-AAAAAAAAAAAA",
])
def test_malformed_image_ids_are_rejected(bad):
    events = _events()
    events[0] = dict(events[0], image_id=bad)
    assert any("image_id" in p for p in event_problems(events[0]))


@pytest.mark.parametrize("bad", [
    "C:/Users/x/frame.png", "/home/x/frame.png", "../frame.png",
    "frames/../x.png",
])
def test_non_portable_image_refs_are_rejected(bad):
    events = _events()
    events[0] = dict(events[0], image_ref=bad)
    assert any("portable" in p for p in event_problems(events[0]))


def test_duplicate_frame_slot_event_is_rejected():
    events = _events()
    events.append(dict(events[0], event_index=3))
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events)
    assert any("duplicate event for frame" in p
               for p in exc_info.value.problems)


def test_out_of_order_frames_are_rejected():
    events = _events()
    events[2] = make_event(
        events[2]["run_id"], events[2]["run_fingerprint"], 2, 0,
        "f0000-aaaaaaaaaaaa", "frames/f0.png", "A1", "slot_state_changed",
        1, 0, "change", 1, CLASSIFIER_TEST_DOUBLE)
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events)
    problems = exc_info.value.problems
    assert any("frame_index must not decrease" in p for p in problems) or any(
        "duplicate event for frame" in p for p in problems)


def test_slot_order_violation_is_rejected():
    events = _events()
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events, slot_order=["A2", "A1"])
    assert any("slot_order" in p for p in exc_info.value.problems)


def test_gapped_event_indices_are_rejected():
    events = _events()
    events[2] = dict(events[2], event_index=5)
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events)
    assert any("contiguous" in p for p in exc_info.value.problems)


def test_sequence_must_start_at_zero():
    events = _events()[1:]
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events)
    assert any("must start at 0" in p for p in exc_info.value.problems)


def test_mixed_run_identity_is_rejected():
    events = _events()
    other = compute_run_identity(
        ["b" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_TEST_DOUBLE, threshold=127.5))
    assert other["run_id"] != events[0]["run_id"]
    events[1] = make_event(other["run_id"], other["run_fingerprint"], 1, 0,
                           "f0000-aaaaaaaaaaaa", "frames/f0.png", "A2",
                           "slot_state_initialized", None, 0,
                           "first_observation", 0, CLASSIFIER_TEST_DOUBLE)
    with pytest.raises(Exception) as exc_info:
        validate_event_sequence(events)
    assert any("mixes run_id" in p for p in exc_info.value.problems)


def test_empty_event_list_is_valid():
    assert validate_event_sequence([]) is True


def test_committed_phase47d_artifacts_validate():
    base = os.path.join(REPO_ROOT, "reports", "consolidation")
    for name in ("phase47d_replay_test_double.json",
                 "phase47d_replay_actual_smallcnn.json",
                 "phase47d_replay_partial_frame_read.json"):
        with open(os.path.join(base, name), encoding="utf-8") as handle:
            report = json.load(handle)
        validate_event_sequence(report["events"])


# ------------------------------------------------ §4 descriptor consistency


def test_descriptor_matches_actual_threshold():
    classifier = MeanIntensityTestClassifier(threshold=140.0)
    descriptor = validate_classifier_descriptor(
        {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 140.0},
        CLASSIFIER_TEST_DOUBLE, classifier=classifier)
    assert descriptor == {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 140.0}


def test_descriptor_threshold_mismatch_is_rejected():
    classifier = MeanIntensityTestClassifier(threshold=140.0)
    with pytest.raises(ValueError) as exc_info:
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 100.0},
            CLASSIFIER_TEST_DOUBLE, classifier=classifier)
    assert "does not match" in str(exc_info.value)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "127.5", True,
                                 None, [1]])
def test_invalid_thresholds_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": bad},
            CLASSIFIER_TEST_DOUBLE)


@pytest.mark.parametrize("bad", ["abc", "A" * 64, "a" * 63, None, 123])
def test_invalid_weight_sha_is_rejected(bad):
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "weight_sha256": bad,
             "device": "cpu"}, CLASSIFIER_ACTUAL)


def test_unsupported_device_is_rejected():
    with pytest.raises(ValueError) as exc_info:
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "weight_sha256": "a" * 64,
             "device": "tpu"}, CLASSIFIER_ACTUAL)
    assert "unsupported device" in str(exc_info.value)


def test_kind_mismatch_is_rejected():
    with pytest.raises(ValueError) as exc_info:
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5},
            CLASSIFIER_ACTUAL)
    assert "does not match classifier_kind" in str(exc_info.value)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5,
             "extra": 1}, CLASSIFIER_TEST_DOUBLE)


def test_opaque_descriptor_is_non_reproducible_end_to_end(tmp_path):
    report = run(tmp_path / "f", [(200, 0)], classifier=lambda crop: 1)
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}


def test_run_rejects_descriptor_object_mismatch(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    with pytest.raises(ValueError):
        run_image_replay(
            paths, roi_config(), MeanIntensityTestClassifier(threshold=140.0),
            classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                                   "threshold": 90.0})


def test_identical_descriptors_share_identity():
    roi = roi_config()
    first = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    second = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    assert first["run_id"] == second["run_id"]
    assert first["classifier_descriptor"] == second["classifier_descriptor"]
