"""Event schema, replay status and CLI exit-code tests (Phase 4.7C).

Synthetic full-frame fixtures generated per test; nothing committed. No camera,
no Jetson. Predictions from the deterministic test double are never accuracy.
"""

import json
import os
import sys

import numpy as np
import pytest

from jetson_cv.runtime.b2 import B2_AUDIT_INTERVAL
from jetson_cv.runtime.events import (
    EVENT_SCHEMA_VERSION,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    canonical_json,
    compute_run_identity,
    event_counts,
    make_event,
    write_jsonl,
)
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_TEST_DOUBLE,
    MeanIntensityTestClassifier,
    replay_exit_code,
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


def write_frames(directory, pairs):
    import cv2

    os.makedirs(str(directory), exist_ok=True)
    paths = []
    for index, values in enumerate(pairs):
        path = os.path.join(str(directory), "frame_%03d.png" % index)
        cv2.imwrite(path, make_frame(*values))
        paths.append(path)
    return paths


def roi_config():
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


def prepare(tmp_path, pairs, name="frames"):
    directory = tmp_path / name
    paths = write_frames(directory, pairs)
    roi_path = os.path.join(str(tmp_path), "roi.json")
    with open(roi_path, "w", encoding="utf-8") as handle:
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
    manifest = os.path.join(str(tmp_path), "manifest.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump([os.path.relpath(p, str(tmp_path)) for p in paths], handle)
    return directory, paths, manifest, roi_path


def corrupt(path):
    with open(path, "wb") as handle:
        handle.write(b"not an image")


# ------------------------------------------------------------- event schema


def test_event_has_schema_v1_fields():
    identity = {"run_fingerprint": "f" * 64, "run_id": "run-ffffffffffffffff"}
    event = make_event(identity["run_id"], identity["run_fingerprint"], 0, 3,
                       "f0003-0123456789ab", "frames/frame_003.png", "A1",
                       "slot_state_changed", 0, 1, "change", 2,
                       CLASSIFIER_TEST_DOUBLE)
    assert event["event_schema_version"] == EVENT_SCHEMA_VERSION == 1
    for key in ("event_id", "run_id", "run_fingerprint", "event_index",
                "frame_index", "image_id", "image_ref", "slot_id",
                "event_type", "previous_class", "current_class", "b2_reason",
                "b2_observation_index", "classifier_kind"):
        assert key in event
    assert event["previous_class"] == 0 and event["current_class"] == 1
    assert isinstance(event["previous_class"], int)
    # Portable reference only: no absolute path, no capture timestamp.
    assert event["image_ref"] == "frames/frame_003.png"
    assert ":" not in event["image_ref"].replace("::", "")
    assert "timestamp" not in canonical_json(event)


def test_event_ids_are_deterministic_and_distinct():
    first = make_event("run-1", "fp", 0, 0, "f0000-aaaaaaaaaaaa",
                       "frames/a.png", "A1", "slot_state_initialized",
                       None, 1, "first_observation", 0,
                       CLASSIFIER_TEST_DOUBLE)
    same = make_event("run-1", "fp", 0, 0, "f0000-aaaaaaaaaaaa",
                      "frames/a.png", "A1", "slot_state_initialized",
                      None, 1, "first_observation", 0,
                      CLASSIFIER_TEST_DOUBLE)
    other = make_event("run-1", "fp", 1, 0, "f0000-aaaaaaaaaaaa",
                       "frames/a.png", "A2", "slot_state_initialized",
                       None, 0, "first_observation", 0,
                       CLASSIFIER_TEST_DOUBLE)
    assert first == same
    assert first["event_id"] != other["event_id"]


def test_run_identity_is_content_based_not_path_based(tmp_path):
    roi = roi_config()
    literal = compute_run_identity(["a" * 64], roi, 1, 12.0, 8,
                                   CLASSIFIER_TEST_DOUBLE)
    again = compute_run_identity(["a" * 64], roi, 1, 12.0, 8,
                                 CLASSIFIER_TEST_DOUBLE)
    assert literal["run_id"] == again["run_id"]
    assert literal["run_fingerprint"] == again["run_fingerprint"]

    different_stride = compute_run_identity(["a" * 64], roi, 2, 12.0, 8,
                                            CLASSIFIER_TEST_DOUBLE)
    different_sha = compute_run_identity(["a" * 64], roi, 1, 12.0, 8,
                                         "actual_smallcnn", "b" * 64)
    assert different_stride["run_id"] != literal["run_id"]
    assert different_sha["run_id"] != literal["run_id"]
    assert "C:" not in literal["run_fingerprint"]
    assert not any("Temp" in value for value in literal["provenance"].values()
                   if isinstance(value, str))


def test_identical_content_in_different_directories_shares_identity(tmp_path):
    first_dir, first_paths, _, _ = prepare(tmp_path, [(200, 0)], "one")
    second_dir, second_paths, _, _ = prepare(tmp_path, [(200, 0)], "two")
    first = run_image_replay(first_paths, roi_config(),
                             MeanIntensityTestClassifier())
    second = run_image_replay(second_paths, roi_config(),
                              MeanIntensityTestClassifier())
    assert first["run_id"] == second["run_id"], (
        "run identity must follow image content, not the directory")
    assert first["events"][0]["event_id"] == second["events"][0]["event_id"]


# ---------------------------------------------------------------- integration


def test_complete_run_status_and_counters(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0), (200, 0), (10, 200)])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    assert report["status"] == STATUS_COMPLETE
    counters = report["summary"]["counters"]
    assert counters["frames_expected"] == 3
    assert counters["frames_processed"] == 3
    assert counters["frames_failed"] == 0
    assert counters["observations_due"] == 6
    assert counters["observations_succeeded"] == 6
    assert counters["observations_failed"] == 0
    # 2 initial classifications + 2 change-triggered reclassifications.
    assert counters["classifier_invocations"] == 4
    assert report["summary"]["errors"] == []


def test_events_only_for_invoked_observations(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)] * 3)
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    # frame0: both slots initialize; frames 1-2: retained -> no events
    assert len(report["events"]) == 2
    assert [e["event_type"] for e in report["events"]] == [
        "slot_state_initialized", "slot_state_initialized"]
    assert report["summary"]["observations_succeeded"] == 6
    assert report["summary"]["event_counts"] == {"slot_state_initialized": 2}


def test_event_ordering_is_frame_then_slot_order(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0), (200, 240), (10, 10)])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    ordering = [(e["frame_index"], e["slot_id"]) for e in report["events"]]
    assert ordering == sorted(ordering, key=lambda pair: (pair[0],
                                                          ["A1", "A2"].index(pair[1])))
    assert [e["event_index"] for e in report["events"]] == list(
        range(len(report["events"])))


def test_state_manager_agrees_with_b2_controller(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0), (10, 10)])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    slot_states = report["summary"]["slot_states"]
    snapshots = report["summary"]["state_snapshots"]
    for slot_id, entry in slot_states.items():
        assert entry["last_confirmed_class"] == entry["state"]
        assert snapshots[slot_id] == entry["state"]


def test_change_then_confirmation_events(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0), (200, 240), (200, 250), (200, 250)])
    report = run_image_replay(paths, roi_config(),
                              MeanIntensityTestClassifier(threshold=120.0))
    a2_events = [e["event_type"] for e in report["events"] if e["slot_id"] == "A2"]
    assert a2_events == ["slot_state_initialized", "slot_state_changed"]
    # The last frame is retained for A2 (no change, audit not due), so no event.
    assert report["status"] == STATUS_COMPLETE


def test_periodic_audit_produces_confirmation(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)] * (B2_AUDIT_INTERVAL + 1))
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    audit_events = [e for e in report["events"] if e["b2_reason"] == "periodic_audit"]
    assert len(audit_events) == 2, "both slots audit at observation 8"
    assert all(e["event_type"] == "slot_state_confirmed" for e in audit_events)
    assert all(e["frame_index"] == B2_AUDIT_INTERVAL for e in audit_events)


# -------------------------------------------------------------------- status


def test_corrupt_image_mid_manifest_is_partial_and_keeps_earlier_work(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0), (200, 0), (10, 10)])
    corrupt(paths[1])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    assert report["status"] == STATUS_PARTIAL
    counters = report["summary"]["counters"]
    assert counters["frames_processed"] == 1
    assert counters["frames_expected"] == 3
    assert counters["frames_failed"] == 1
    assert counters["observations_succeeded"] == 2
    assert report["summary"]["errors"][0]["category"] == "frame_read"
    assert len(report["frames"]) == 2, "the good frame plus a failed record"
    assert report["frames"][0]["frame_index"] == 0
    assert report["frames"][1]["frame_index"] == 1
    assert report["frames"][1]["failed"] is True


def test_corrupt_first_image_is_failed(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)])
    corrupt(paths[0])
    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier())
    assert report["status"] == STATUS_FAILED
    assert report["summary"]["counters"]["frames_processed"] == 0
    assert report["summary"]["errors"][0]["category"] == "frame_read"
    assert report["events"] == []


def test_one_slot_classifier_failure_is_partial(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)] * 2)

    class FailsOnA2(object):
        def __init__(self):
            self.calls = []

        def __call__(self, crop):
            self.calls.append(crop)
            raise RuntimeError("boom")

    report = run_image_replay(paths, roi_config(), FailsOnA2())
    assert report["status"] == STATUS_PARTIAL
    counters = report["summary"]["counters"]
    assert counters["observations_failed"] == 4, "both slots fail on both frames"
    assert counters["observations_succeeded"] == 0
    categories = set(e["category"] for e in report["summary"]["errors"])
    assert categories == {"classifier"}
    assert report["events"] == []


def test_crop_failure_is_partial(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)])
    thin = parse_roi_config({
        "schema_version": 1,
        "camera_id": "c",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [{"slot_id": "A1",
                   "polygon": [[0.5000, 0.2], [0.5001, 0.2], [0.5001, 0.4]]}],
    })
    report = run_image_replay(paths, thin, MeanIntensityTestClassifier())
    assert report["status"] == STATUS_PARTIAL
    assert report["summary"]["errors"][0]["category"] == "crop_geometry"
    assert report["summary"]["counters"]["observations_failed"] == 1


def test_preview_failure_is_partial_and_recorded(tmp_path):
    _d, paths, _, _ = prepare(tmp_path, [(200, 0)])

    def broken_writer(frame, config, observations):
        raise IOError("disk full")

    report = run_image_replay(paths, roi_config(), MeanIntensityTestClassifier(),
                              preview_writer=broken_writer)
    assert report["status"] == STATUS_PARTIAL
    assert report["summary"]["errors"][0]["category"] == "preview"
    assert report["summary"]["counters"]["observations_succeeded"] == 2


def test_replay_exit_code_mapping():
    assert replay_exit_code(STATUS_COMPLETE) == 0
    assert replay_exit_code(STATUS_PARTIAL) == 1
    assert replay_exit_code(STATUS_FAILED) == 1


# ----------------------------------------------------------------------- CLI


def test_cli_complete_exit_zero_and_events_file(tmp_path):
    _d, paths, manifest, roi = prepare(tmp_path, [(200, 0), (200, 240)])
    out = os.path.join(str(tmp_path), "report.json")
    events = os.path.join(str(tmp_path), "events.jsonl")
    code = image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--out", out, "--events-out", events])
    assert code == 0
    with open(out, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["status"] == STATUS_COMPLETE
    with open(events, encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle if line.strip()]
    assert lines == report["events"], "JSONL must match the report exactly"


def test_cli_partial_run_exits_one_and_still_writes_report(tmp_path):
    _d, paths, manifest, roi = prepare(tmp_path, [(200, 0), (10, 10)])
    corrupt(paths[1])
    out = os.path.join(str(tmp_path), "report.json")
    code = image_replay.main(["--manifest", manifest, "--roi", roi, "--out", out])
    assert code == 1
    with open(out, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["status"] == STATUS_PARTIAL
    assert report["summary"]["counters"]["frames_processed"] == 1


def test_cli_failed_run_exits_one(tmp_path):
    _d, paths, manifest, roi = prepare(tmp_path, [(200, 0)])
    corrupt(paths[0])
    code = image_replay.main(["--manifest", manifest, "--roi", roi])
    assert code == 1


def test_cli_input_error_exits_two(tmp_path):
    _d, _paths, manifest, roi = prepare(tmp_path, [(200, 0)])
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--stride", "0"]) == 2
    assert image_replay.main(["--manifest", os.path.join(str(tmp_path), "x.json"),
                              "--roi", roi]) == 2


def test_cli_events_jsonl_is_deterministic(tmp_path):
    _d, paths, manifest, roi = prepare(tmp_path, [(200, 0), (200, 240), (10, 10)])
    first = os.path.join(str(tmp_path), "e1.jsonl")
    second = os.path.join(str(tmp_path), "e2.jsonl")
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--events-out", first,
                              "--out", os.path.join(str(tmp_path), "r1.json")]) == 0
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--events-out", second,
                              "--out", os.path.join(str(tmp_path), "r2.json")]) == 0
    with open(first, "rb") as handle:
        first_bytes = handle.read()
    with open(second, "rb") as handle:
        second_bytes = handle.read()
    assert first_bytes == second_bytes
    assert first_bytes, "events must have been written"
    # Every line parses and is canonical (sorted keys, no spaces).
    for line in first_bytes.decode("utf-8").splitlines():
        parsed = json.loads(line)
        assert canonical_json(parsed) == line


def test_write_jsonl_round_trip(tmp_path):
    path = os.path.join(str(tmp_path), "events.jsonl")
    records = [{"b": 2, "a": 1}, {"a": 3}]
    write_jsonl(path, records)
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert lines == ['{"a":1,"b":2}', '{"a":3}']
