"""Image-sequence replay tests (Phase 4.7B).

Synthetic full-frame fixtures only (generated per test in ``tmp_path``): no
committed dataset imagery, no camera, no Jetson. The fixtures are full frames
with drawn "parking slots", not CNRPark-EXT patches, and nothing here
constitutes real-scene validation or accuracy measurement.
"""

import json
import os
import sys

import numpy as np
import pytest

from jetson_cv.runtime.b2 import B2_AUDIT_INTERVAL, B2_THRESHOLD
from jetson_cv.runtime.frame_source import FrameReadError
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
    ImageReadError,
    ImageSequenceError,
    ImageSequenceFrameSource,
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


def make_frame(slot_values, background=30):
    """SYNTHETIC_TEST_FIXTURE: full frame with two filled slot rectangles."""
    image = np.full((FRAME_H, FRAME_W, 3), background, dtype=np.uint8)
    # slots occupy exactly the polygons used by the ROI config below
    image[40:100, 40:100] = slot_values[0]      # "A1"
    image[40:100, 180:240] = slot_values[1]     # "A2"
    return image


def write_frames(directory, slot_pairs):
    """Write one PNG per (a1, a2) value pair; return the ordered paths."""
    import cv2

    os.makedirs(directory, exist_ok=True)
    paths = []
    for index, values in enumerate(slot_pairs):
        path = os.path.join(directory, "frame_%03d.png" % index)
        cv2.imwrite(path, make_frame(values))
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


class CountingClassifier(object):
    """Deterministic test double that records every call."""

    def __init__(self, mapping=None):
        self.calls = []
        self.mapping = mapping or {}

    def __call__(self, crop):
        mean = float(np.asarray(crop, dtype=np.float64).mean())
        self.calls.append(mean)
        if self.mapping:
            return self.mapping(mean)
        return 1 if mean >= 127.5 else 0


# ------------------------------------------------------------- frame source


def test_sequence_source_reads_in_manifest_order(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (10, 10)])
    source = ImageSequenceFrameSource(paths)
    source.open()
    first = source.read()
    second = source.read()
    assert (first.index, second.index) == (0, 1)
    assert first.width == FRAME_W and first.height == FRAME_H
    assert first.source_timestamp is None
    assert source.read() is None, "EOF is explicit"
    source.close()


def test_sequence_source_rejects_bare_string_and_empty_manifest():
    with pytest.raises(ImageSequenceError):
        ImageSequenceFrameSource("frames/a.png")
    with pytest.raises(ImageSequenceError):
        ImageSequenceFrameSource([])


def test_sequence_source_rejects_missing_files(tmp_path):
    source = ImageSequenceFrameSource([str(tmp_path / "nope.png")])
    with pytest.raises(ImageSequenceError) as exc_info:
        source.open()
    assert "not found" in str(exc_info.value)


def test_sequence_source_rejects_inconsistent_dimensions(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    import cv2
    other = os.path.join(str(tmp_path), "wide.png")
    cv2.imwrite(other, np.zeros((100, 200, 3), dtype=np.uint8))
    source = ImageSequenceFrameSource(paths + [other])
    source.open()
    assert source.read() is not None
    with pytest.raises(ImageReadError) as exc_info:
        source.read()
    assert "sequence started at" in str(exc_info.value)


def test_sequence_source_reports_undecodable_image(tmp_path):
    bad = os.path.join(str(tmp_path), "bad.png")
    with open(bad, "wb") as handle:
        handle.write(b"not an image")
    source = ImageSequenceFrameSource([bad])
    source.open()
    with pytest.raises(ImageReadError):
        source.read()


def test_sequence_source_allows_repeated_paths(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    source = ImageSequenceFrameSource(paths * 3)
    source.open()
    indices = [frame.index for frame in source]
    assert indices == [0, 1, 2]


# ---------------------------------------------------------------- pipeline


def test_single_image_first_observation(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    classifier = CountingClassifier()
    report = run_image_replay(paths, roi_config(), classifier)
    assert report["configuration"]["classifier_kind"] == CLASSIFIER_TEST_DOUBLE
    assert report["summary"]["frames_processed"] == 1
    observations = report["frames"][0]["observations"]
    assert [o["slot_id"] for o in observations] == ["A1", "A2"]
    for observation in observations:
        assert observation["reason"] == "first_observation"
        assert observation["invoked"] is True
        assert observation["change_score"] is None
        assert observation["crop_size"] == [150, 150]
        assert observation["roi_bounds"] == (
            [40, 40, 100, 100] if observation["slot_id"] == "A1"
            else [180, 40, 240, 100])
    assert report["summary"]["observations"] == 2
    assert sorted(report["summary"]["slot_states"]) == ["A1", "A2"]


def test_unchanged_images_are_retained_until_audit(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)] * 3)
    report = run_image_replay(paths, roi_config(), CountingClassifier())
    second = report["frames"][1]["observations"][0]
    assert second["invoked"] is False
    assert second["reason"] == "retained"
    assert second["change_score"] == pytest.approx(0.0)
    assert second["prediction"] is None


def test_changed_slot_triggers_b2_change(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 240)])
    report = run_image_replay(paths, roi_config(), CountingClassifier())
    frame1 = {o["slot_id"]: o for o in report["frames"][1]["observations"]}
    assert frame1["A1"]["invoked"] is False, "unchanged slot stays retained"
    assert frame1["A2"]["invoked"] is True
    assert frame1["A2"]["reason"] == "change"
    assert frame1["A2"]["change_score"] > B2_THRESHOLD


def test_periodic_audit_after_configured_observations(tmp_path):
    # audit interval counts observations since the last classification
    paths = write_frames(tmp_path / "f", [(200, 0)] * (B2_AUDIT_INTERVAL + 1))
    report = run_image_replay(paths, roi_config(), CountingClassifier())
    reasons = [report["frames"][i]["observations"][0]["reason"]
               for i in range(len(report["frames"]))]
    assert reasons[0] == "first_observation"
    assert reasons[1:B2_AUDIT_INTERVAL] == ["retained"] * (B2_AUDIT_INTERVAL - 1)
    assert reasons[B2_AUDIT_INTERVAL] == "periodic_audit", (
        "the audit must fire on observation %d (zero-based)" % B2_AUDIT_INTERVAL)


def test_two_independent_slots_keep_independent_state(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0), (200, 250)])
    report = run_image_replay(paths, roi_config(), CountingClassifier())
    states = report["summary"]["slot_states"]
    assert states["A1"]["observation_count"] == 3
    assert states["A2"]["observation_count"] == 3
    assert states["A1"]["state"] == 1
    assert states["A2"]["state"] == 1
    # A1 never re-invoked; A2 was invoked at first observation and on change.
    assert states["A1"]["invocation_count"] == 1
    assert states["A2"]["invocation_count"] == 2


def test_stride_cadence_limits_observations(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)] * 4)
    report = run_image_replay(paths, roi_config(), CountingClassifier(), stride=2)
    due_frames = [f["frame_index"] for f in report["frames"] if f["observations"]]
    assert due_frames == [0, 2]
    assert report["summary"]["cadence"]["mode"] == "frame_stride"


def test_frame_size_mismatch_is_rejected(tmp_path):
    import cv2
    directory = tmp_path / "small"
    os.makedirs(str(directory))
    small = os.path.join(str(directory), "small.png")
    cv2.imwrite(small, np.zeros((120, 160, 3), dtype=np.uint8))
    with pytest.raises(ImageSequenceError) as exc_info:
        run_image_replay([small], roi_config(), CountingClassifier())
    assert "does not match ROI reference" in str(exc_info.value)


def test_invalid_roi_config_is_rejected(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    bad = {
        "schema_version": 1,
        "camera_id": "c",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [{"slot_id": "A1", "polygon": [[0.1, 0.1], [0.2, 0.2]]}],
    }
    with pytest.raises(Exception) as exc_info:
        run_image_replay(paths, bad, CountingClassifier())
    assert "at least 3 vertices" in str(exc_info.value)


def test_degenerate_roi_reports_error_without_crashing(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    thin = parse_roi_config({
        "schema_version": 1,
        "camera_id": "c",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [{"slot_id": "A1",
                   "polygon": [[0.5000, 0.2], [0.5001, 0.2], [0.5001, 0.4]]}],
    })
    report = run_image_replay(paths, thin, CountingClassifier())
    assert report["summary"]["observations"] == 0
    assert "crop_geometry" in report["summary"]["errors"][0]["error"]


def test_classifier_failure_is_recorded_and_state_is_unchanged(tmp_path):
    def boom(crop):
        raise RuntimeError("classifier exploded")

    paths = write_frames(tmp_path / "f", [(200, 0)])
    report = run_image_replay(paths, roi_config(), boom)
    assert report["summary"]["observations"] == 0
    assert "classifier" in report["summary"]["errors"][0]["error"]
    assert report["summary"]["slot_states"]["A1"]["state"] is None
    assert report["summary"]["slot_states"]["A1"]["observation_count"] == 0


def test_invalid_prediction_is_rejected_by_the_controller(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    report = run_image_replay(paths, roi_config(), lambda crop: "occupied")
    assert report["summary"]["observations"] == 0
    assert "classifier" in report["summary"]["errors"][0]["error"]


def test_classifier_kind_is_explicit(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    with pytest.raises(ImageSequenceError):
        run_image_replay(paths, roi_config(), CountingClassifier(),
                         classifier_kind="mystery")
    report = run_image_replay(paths, roi_config(), CountingClassifier(),
                              classifier_kind=CLASSIFIER_TEST_DOUBLE)
    assert report["configuration"]["classifier_kind"] == CLASSIFIER_TEST_DOUBLE
    assert CLASSIFIER_ACTUAL == "actual_smallcnn"


def test_report_is_deterministic_across_runs(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0), (210, 0), (10, 10)])
    first = run_image_replay(paths, roi_config(), CountingClassifier())
    second = run_image_replay(paths, roi_config(), CountingClassifier())
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_eof_and_cleanup(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (0, 200)])
    source = ImageSequenceFrameSource(paths)
    source.open()
    frames = [frame for frame in source]
    assert len(frames) == 2
    assert source.read() is None
    source.close()
    source.close()  # idempotent


def test_timestamps_are_flagged_as_synthetic(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    report = run_image_replay(paths, roi_config(), CountingClassifier())
    assert report["summary"]["timestamps_are_synthetic"] is True
    assert report["summary"]["deterministic_replay"] is True


# --------------------------------------------------------------------- CLI


def write_manifest(tmp_path, paths):
    manifest = os.path.join(str(tmp_path), "manifest.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump([os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p)
                   for p in paths], handle)
    return manifest


def write_roi(tmp_path):
    path = os.path.join(str(tmp_path), "roi.json")
    with open(path, "w", encoding="utf-8") as handle:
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
            ],
        }, handle)
    return path


def test_cli_writes_report_and_is_reproducible(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0)])
    manifest = write_manifest(tmp_path, paths)
    roi = write_roi(tmp_path)
    out1 = os.path.join(str(tmp_path), "r1.json")
    out2 = os.path.join(str(tmp_path), "r2.json")
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--out", out1]) == 0
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--out", out2]) == 0
    with open(out1, encoding="utf-8") as handle:
        first = handle.read()
    with open(out2, encoding="utf-8") as handle:
        second = handle.read()
    assert first == second, "identical inputs must give identical reports"


def test_cli_rejects_bad_manifest_and_roi(tmp_path, capsys):
    bad_manifest = os.path.join(str(tmp_path), "m.json")
    with open(bad_manifest, "w", encoding="utf-8") as handle:
        json.dump({"not": "a list"}, handle)
    roi = write_roi(tmp_path)
    assert image_replay.main(["--manifest", bad_manifest, "--roi", roi]) == 2
    assert "array" in capsys.readouterr().err


def test_cli_rejects_missing_weights_sha(tmp_path, capsys):
    paths = write_frames(tmp_path / "f", [(200, 0)])
    manifest = write_manifest(tmp_path, paths)
    roi = write_roi(tmp_path)
    code = image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--weights", str(tmp_path / "w.pt")])
    assert code in (1, 2)
    assert "sha256" in capsys.readouterr().err.lower()


def test_cli_optional_previews_are_written_outside_the_repo(tmp_path):
    paths = write_frames(tmp_path / "f", [(200, 0), (200, 0)])
    manifest = write_manifest(tmp_path, paths)
    roi = write_roi(tmp_path)
    previews = os.path.join(str(tmp_path), "previews")
    assert image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--preview-dir", previews]) == 0
    names = sorted(os.listdir(previews))
    assert names == ["frame_000.png", "frame_001.png"]


def test_mean_intensity_test_double_is_deterministic():
    classifier = MeanIntensityTestClassifier(threshold=100.0)
    dark = np.zeros((150, 150, 3), dtype=np.uint8)
    bright = np.full((150, 150, 3), 200, dtype=np.uint8)
    assert classifier(dark) == 0
    assert classifier(bright) == 1
    assert classifier.calls == 2
