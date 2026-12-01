"""Replay provenance, accounting and exit-code tests (Phase 4.7D).

Synthetic full-frame fixtures generated per test; nothing committed. Host only.
"""

import json
import os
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


def make_frame(a1, a2, background=30):
    """SYNTHETIC_TEST_FIXTURE: full frame with two filled slot rectangles."""
    image = np.full((FRAME_H, FRAME_W, 3), background, dtype=np.uint8)
    image[40:100, 40:100] = a1
    image[40:100, 180:240] = a2
    return image


def write_manifest_and_frames(directory, pairs):
    """Create frames + manifest.json + roi.json inside ``directory``."""
    import cv2

    os.makedirs(str(directory), exist_ok=True)
    entries = []
    for index, values in enumerate(pairs):
        name = os.path.join("frames", "frame_%03d.png" % index)
        path = os.path.join(str(directory), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, make_frame(*values))
        entries.append(name.replace(os.sep, "/"))
    manifest = os.path.join(str(directory), "manifest.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump(entries, handle)
    roi = os.path.join(str(directory), "roi.json")
    with open(roi, "w", encoding="utf-8") as handle:
        json.dump({
            "schema_version": 1,
            "camera_id": "synthetic-fixture",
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
    return manifest, roi


def run_cli(directory, extra=None):
    manifest, roi = os.path.join(directory, "manifest.json"), os.path.join(
        directory, "roi.json")
    out = os.path.join(str(directory), "report.json")
    events = os.path.join(str(directory), "events.jsonl")
    args = ["--manifest", manifest, "--roi", roi, "--out", out,
            "--events-out", events]
    args.extend(extra or [])
    code = image_replay.main(args)
    report = None
    if os.path.isfile(out):
        with open(out, encoding="utf-8") as handle:
            report = json.load(handle)
    return code, report, out, events


def _roi():
    return parse_roi_config({
        "schema_version": 1,
        "camera_id": "synthetic-fixture",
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
    })


def resolved(directory, pairs):
    manifest, _roi_path = write_manifest_and_frames(directory, pairs)
    base = os.path.dirname(manifest)
    with open(manifest, encoding="utf-8") as handle:
        entries = json.load(handle)
    return [os.path.join(base, entry) for entry in entries], entries, base


# ------------------------------------------------------- classifier identity


def test_different_test_double_thresholds_change_identity():
    roi = _roi()
    low = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_TEST_DOUBLE, threshold=100.0))
    high = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_TEST_DOUBLE, threshold=200.0))
    assert low["run_id"] != high["run_id"]
    assert low["run_fingerprint"] != high["run_fingerprint"]
    assert low["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "threshold": 100.0}


def test_identical_descriptors_give_identical_identity():
    roi = _roi()
    first = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    second = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    assert first["run_fingerprint"] == second["run_fingerprint"]
    assert first["run_id"] == second["run_id"]


def test_different_weight_shas_change_identity():
    roi = _roi()
    first = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_ACTUAL, weight_sha256="1" * 64, device="cpu"))
    second = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8,
        classifier_descriptor=build_classifier_descriptor(
            CLASSIFIER_ACTUAL, weight_sha256="2" * 64, device="cpu"))
    assert first["run_id"] != second["run_id"]
    assert first["classifier_descriptor"]["weight_sha256"] == "1" * 64


def test_opaque_classifier_is_marked_non_reproducible():
    descriptor = build_classifier_descriptor(CLASSIFIER_TEST_DOUBLE)
    assert descriptor == {"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}
    roi = _roi()
    identity = compute_run_identity(
        ["a" * 64], roi, 1, 12.0, 8, classifier_descriptor=descriptor)
    assert identity["reproducible"] is False


def test_report_records_descriptor_and_reproducibility(tmp_path):
    paths, _entries, _base = resolved(tmp_path / "a", [(200, 0)])
    report = run_image_replay(
        paths, _roi(), MeanIntensityTestClassifier(threshold=120.0),
        image_labels=["frames/frame_000.png"])
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "threshold": 120.0}
    assert report["configuration"]["reproducible"] is True
    assert report["provenance"]["classifier"]["threshold"] == 120.0

    opaque = run_image_replay(
        paths, _roi(), lambda crop: 1,
        image_labels=["frames/frame_000.png"])
    assert opaque["configuration"]["reproducible"] is False
    assert opaque["configuration"]["classifier_descriptor"]["opaque"] is True


def test_descriptor_threshold_changes_run_id_end_to_end(tmp_path):
    paths, _e, _b = resolved(tmp_path / "a", [(200, 0)])
    first = run_image_replay(paths, _roi(),
                             MeanIntensityTestClassifier(threshold=100.0))
    second = run_image_replay(paths, _roi(),
                              MeanIntensityTestClassifier(threshold=200.0))
    assert first["run_id"] != second["run_id"]
    assert first["events"][0]["run_id"] != second["events"][0]["run_id"]


# --------------------------------------------------------------- portability


def test_reports_are_byte_identical_across_directories(tmp_path):
    pairs = [(200, 0), (200, 240), (10, 10)]
    first_dir = tmp_path / "one"
    second_dir = tmp_path / "second-place"
    paths_a, labels_a, _ = resolved(first_dir, pairs)
    paths_b, labels_b, _ = resolved(second_dir, pairs)

    report_a = run_image_replay(paths_a, _roi(),
                                MeanIntensityTestClassifier(),
                                image_labels=labels_a)
    report_b = run_image_replay(paths_b, _roi(),
                                MeanIntensityTestClassifier(),
                                image_labels=labels_b)
    text_a = json.dumps(report_a, indent=1, sort_keys=True)
    text_b = json.dumps(report_b, indent=1, sort_keys=True)
    assert text_a == text_b, "portable inputs must give identical reports"
    assert report_a["run_id"] == report_b["run_id"]
    assert [e["event_id"] for e in report_a["events"]] == [
        e["event_id"] for e in report_b["events"]]


def test_deterministic_output_contains_no_absolute_paths(tmp_path):
    paths, labels, base = resolved(tmp_path / "location", [(200, 0), (10, 10)])
    report = run_image_replay(paths, _roi(), MeanIntensityTestClassifier(),
                              image_labels=labels)
    text = json.dumps(report, indent=1, sort_keys=True)
    for token in ("C:\\", "AppData", "Users", str(tmp_path), base,
                  os.sep + "location"):
        assert token not in text, "deterministic output leaks %r" % (token,)
    for frame in report["frames"]:
        assert "path" not in frame
        assert frame["image_ref"].startswith("frames/")
        assert frame["image_id"].startswith("f%04d-" % frame["frame_index"])
    for event in report["events"]:
        assert "path" not in event
        assert "/" in event["image_ref"]
    validate_event_sequence(report["events"])


def test_jsonl_is_byte_identical_across_directories(tmp_path):
    pairs = [(200, 0), (200, 240)]
    first = tmp_path / "one"
    second = tmp_path / "other"

    for directory in (first, second):
        write_manifest_and_frames(directory, pairs)
    code_a, report_a, _o, events_a = run_cli(first)
    code_b, report_b, _o2, events_b = run_cli(second)
    assert code_a == code_b == 0
    with open(events_a, "rb") as handle:
        bytes_a = handle.read()
    with open(events_b, "rb") as handle:
        bytes_b = handle.read()
    assert bytes_a == bytes_b
    assert bytes_a
    for line in bytes_a.decode("utf-8").splitlines():
        event = json.loads(line)
        assert not any(token in line for token in
                       ("C:\\\\", "AppData", "Users", str(tmp_path)))


def test_error_references_are_portable(tmp_path):
    paths, labels, _ = resolved(tmp_path / "d", [(200, 0), (200, 0)])
    with open(paths[1], "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay(paths, _roi(), MeanIntensityTestClassifier(),
                              image_labels=labels)
    assert report["status"] == STATUS_PARTIAL
    error = report["summary"]["errors"][0]
    assert error["category"] == "frame_read"
    assert error["frame_index"] == 1
    blob = json.dumps(report, sort_keys=True)
    assert str(tmp_path) not in blob
    assert "AppData" not in blob


# --------------------------------------------------------------- accounting


def test_classifier_invocation_counts_actual_entries(tmp_path):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0), (200, 0)])

    class Counting(object):
        def __init__(self):
            self.calls = 0

        def __call__(self, crop):
            self.calls += 1
            return 1

    classifier = Counting()
    report = run_image_replay(paths, _roi(), classifier, image_labels=labels)
    # 2 slots initialize on frame 0; the second frame is retained for both.
    assert classifier.calls == 2
    assert report["summary"]["counters"]["classifier_invocations"] == 2


def test_preprocessing_failure_is_not_counted_as_classifier_invocation(
        tmp_path, monkeypatch):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0)])
    original = B2SlotController.observe

    def fail_a1(self, crop):
        if self.slot_id == "A1":
            raise RuntimeError("signal failure before classifier")
        return original(self, crop)

    monkeypatch.setattr(B2SlotController, "observe", fail_a1)
    report = run_image_replay(paths, _roi(), MeanIntensityTestClassifier(),
                              image_labels=labels)
    counters = report["summary"]["counters"]
    assert counters["classifier_invocations"] == 1, "only A2 reached a classifier"
    assert counters["observations_succeeded"] == 1
    assert counters["observations_failed"] == 1
    assert report["summary"]["errors"][0]["category"] == "b2_processing"
    assert report["summary"]["errors"][0]["stage"] == "b2_observe"


def test_classifier_exception_after_entry_is_counted(tmp_path):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0)])

    class Boom(object):
        def __init__(self):
            self.calls = 0

        def __call__(self, crop):
            self.calls += 1
            raise RuntimeError("classifier exploded")

    classifier = Boom()
    report = run_image_replay(paths, _roi(), classifier, image_labels=labels)
    assert classifier.calls == 2
    assert report["summary"]["counters"]["classifier_invocations"] == 2
    assert report["summary"]["counters"]["observations_succeeded"] == 0
    assert report["summary"]["counters"]["observations_failed"] == 2
    assert all(e["category"] == "classifier" for e in report["summary"]["errors"])


def test_frame_failure_is_counted_once_for_multiple_errors(tmp_path):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0)])
    thin = parse_roi_config({
        "schema_version": 1,
        "camera_id": "c",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [
            {"slot_id": "A1", "polygon": [[0.5000, 0.2], [0.5001, 0.2],
                                          [0.5001, 0.4]]},
            {"slot_id": "A2", "polygon": [[0.6000, 0.2], [0.6001, 0.2],
                                          [0.6001, 0.4]]},
        ],
    })
    report = run_image_replay(paths, thin, MeanIntensityTestClassifier(),
                              image_labels=labels)
    counters = report["summary"]["counters"]
    assert len(report["summary"]["errors"]) == 2, "both slots fail"
    assert counters["frames_failed"] == 1, "the frame is counted once"
    assert counters["observations_failed"] == 2
    assert report["frames"][0]["failed"] is True


def test_preview_failure_marks_frame_failed_after_classification(tmp_path):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0)])

    def broken_preview(frame, config, observations):
        raise IOError("cannot write preview")

    report = run_image_replay(paths, _roi(), MeanIntensityTestClassifier(),
                              image_labels=labels,
                              preview_writer=broken_preview)
    counters = report["summary"]["counters"]
    assert counters["observations_succeeded"] == 2, "classification still counts"
    assert counters["frames_failed"] == 1
    assert report["frames"][0]["failed"] is True
    assert report["summary"]["errors"][0]["category"] == "preview"
    assert report["status"] == STATUS_PARTIAL
    assert len(report["events"]) == 2


def test_not_attempted_accounting_for_corrupt_middle_frame(tmp_path):
    paths, labels, _ = resolved(tmp_path / "a", [(200, 0), (200, 0), (10, 10)])
    with open(paths[1], "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay(paths, _roi(), MeanIntensityTestClassifier(),
                              image_labels=labels)
    counters = report["summary"]["counters"]
    assert counters["frames_expected"] == 3
    assert counters["frames_processed"] == 1
    assert counters["frames_failed"] == 1
    assert counters["frames_not_attempted"] == 1
    assert (counters["frames_processed"] + counters["frames_failed"]
            + counters["frames_not_attempted"]) == counters["frames_expected"]


# ------------------------------------------------------------------ exit codes


def test_empty_manifest_exits_two(tmp_path):
    directory = tmp_path / "empty"
    write_manifest_and_frames(directory, [(200, 0)])
    with open(os.path.join(str(directory), "manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump([], handle)
    code, report, _out, _ev = run_cli(directory)
    assert code == 2
    assert report is None, "no report for an invalid input"


def test_invalid_manifest_entries_exit_two(tmp_path):
    directory = tmp_path / "bad"
    write_manifest_and_frames(directory, [(200, 0)])
    for payload in ({"not": "a list"}, [1, 2], ["  "]):
        with open(os.path.join(str(directory), "manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(payload, handle)
        code, _report, _out, _ev = run_cli(directory)
        assert code == 2, payload


def test_missing_image_exits_two(tmp_path):
    directory = tmp_path / "missing"
    write_manifest_and_frames(directory, [(200, 0)])
    os.remove(os.path.join(str(directory), "frames", "frame_000.png"))
    code, _report, _out, _ev = run_cli(directory)
    assert code == 2


def test_invalid_roi_and_stride_exit_two(tmp_path):
    directory = tmp_path / "cfg"
    write_manifest_and_frames(directory, [(200, 0)])
    assert run_cli(directory, ["--stride", "0"])[0] == 2
    with open(os.path.join(str(directory), "roi.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"schema_version": 1}, handle)
    assert run_cli(directory)[0] == 2


def test_bare_string_manifest_rejected_by_api():
    with pytest.raises(ImageSequenceError):
        run_image_replay("frames/a.png", _roi(), MeanIntensityTestClassifier())


def test_corrupt_first_image_exits_one_with_failed_report(tmp_path):
    directory = tmp_path / "corrupt_first"
    write_manifest_and_frames(directory, [(200, 0)])
    with open(os.path.join(str(directory), "frames", "frame_000.png"), "wb") as h:
        h.write(b"corrupt")
    code, report, _out, _ev = run_cli(directory)
    assert code == 1
    assert report["status"] == STATUS_FAILED


def test_corrupt_middle_image_exits_one_with_partial_report(tmp_path):
    directory = tmp_path / "corrupt_mid"
    write_manifest_and_frames(directory, [(200, 0), (200, 0), (10, 10)])
    with open(os.path.join(str(directory), "frames", "frame_001.png"), "wb") as h:
        h.write(b"corrupt")
    code, report, _out, _ev = run_cli(directory)
    assert code == 1
    assert report["status"] == STATUS_PARTIAL
    assert report["summary"]["counters"]["frames_processed"] == 1


def test_runtime_classifier_failure_exits_one(tmp_path):
    directory = tmp_path / "cls_fail"
    write_manifest_and_frames(directory, [(200, 0)])

    class Boom(object):
        def __call__(self, crop):
            raise RuntimeError("nope")

    manifest = os.path.join(str(directory), "manifest.json")
    roi = os.path.join(str(directory), "roi.json")
    with open(manifest, encoding="utf-8") as handle:
        entries = json.load(handle)
    base = str(directory)
    paths = [os.path.join(base, entry) for entry in entries]
    report = run_image_replay(paths, _roi(), Boom(), image_labels=entries)
    assert report["status"] == STATUS_PARTIAL
    assert image_replay.replay_exit_code(report["status"]) == 1


def test_complete_run_still_exits_zero(tmp_path):
    directory = tmp_path / "ok"
    write_manifest_and_frames(directory, [(200, 0), (10, 10)])
    code, report, _out, _ev = run_cli(directory)
    assert code == 0
    assert report["status"] == STATUS_COMPLETE
