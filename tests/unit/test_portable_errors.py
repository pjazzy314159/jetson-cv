"""Portable error boundaries, descriptor completeness and event-ordinal
consistency (Phase 4.7F).

Synthetic fixtures only; nothing committed. Host only.
"""

import json
import os
import sys

import numpy as np
import pytest

from jetson_cv.runtime.events import (
    EventSchemaError,
    build_classifier_descriptor,
    compute_run_identity,
    event_problems,
    make_event,
    portable_image_ref,
    sanitize_image_ref,
    validate_classifier_descriptor,
    validate_event,
    validate_event_sequence,
)
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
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
WEIGHT_SHA = "427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc"


def make_frame(a1=200, a2=0, background=30):
    image = np.full((FRAME_H, FRAME_W, 3), background, dtype=np.uint8)
    image[40:100, 40:100] = a1
    image[40:100, 180:240] = a2
    return image


def write_frame(directory, name="frame_000.png"):
    import cv2

    os.makedirs(str(directory), exist_ok=True)
    path = os.path.join(str(directory), name)
    cv2.imwrite(path, make_frame())
    return path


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


FORBIDDEN_TOKENS = ("C:\\", "AppData", "Users", "tandu", "Temp", "phase47f",
                    "/home/", "\\\\server", "share\\")


def assert_no_local_path(text, *extra):
    for token in FORBIDDEN_TOKENS + tuple(extra):
        assert token not in text, "error text leaks %r: %s" % (token, text)


# ------------------------------------------------------- §1 portable errors


@pytest.mark.parametrize("label,secret", [
    ("C:\\Users\\tandu\\AppData\\Local\\Temp\\f.png", "tandu"),
    ("C:/Users/tandu/frames/f.png", "tandu"),
    ("/home/tandu/frames/f.png", "/home/tandu"),
    ("\\\\server\\share\\f.png", "server"),
])
def test_explicit_labels_rejected_without_echo(tmp_path, label, secret):
    path = write_frame(tmp_path / "f")
    with pytest.raises(ImageSequenceError) as exc_info:
        ImageSequenceFrameSource([path], labels=[label])
    message = str(exc_info.value)
    assert_no_local_path(message, secret, label)
    assert "image label 0" in message


def test_rejected_label_error_names_only_the_index(tmp_path):
    path = write_frame(tmp_path / "f")
    with pytest.raises(ImageSequenceError) as exc_info:
        ImageSequenceFrameSource([path], labels=["/etc/passwd"])
    message = str(exc_info.value)
    assert "image label 0" in message
    assert "passwd" not in message
    assert "/etc" not in message


@pytest.mark.parametrize("missing", [
    "C:\\Users\\tandu\\AppData\\Local\\Temp\\phase47f\\missing.png",
    "/home/tandu/phase47f/missing.png",
])
def test_missing_absolute_image_reports_portable_reference(tmp_path, missing):
    source = ImageSequenceFrameSource([missing])
    with pytest.raises(ImageSequenceError) as exc_info:
        source.open()
    message = str(exc_info.value)
    assert "manifest image(s) not found" in message
    assert "frame 0 (" in message
    assert_no_local_path(message, missing)


def test_missing_file_across_manifest_lists_indices_and_labels(tmp_path):
    present = write_frame(tmp_path / "f")
    absent = os.path.join(str(tmp_path), "fr", "absent.png")
    source = ImageSequenceFrameSource([present, absent])
    with pytest.raises(ImageSequenceError) as exc_info:
        source.open()
    message = str(exc_info.value)
    assert "frame 1 (frame_0001-absent.png)" in message
    assert str(tmp_path) not in message


def test_manifest_entry_type_error_does_not_echo_value():
    with pytest.raises(ImageSequenceError) as exc_info:
        ImageSequenceFrameSource([123])
    assert "manifest entry 0" in str(exc_info.value)
    assert "123" not in str(exc_info.value)


def test_cli_error_output_has_no_absolute_image_path(tmp_path, capsys):
    missing = os.path.join(str(tmp_path), "frames", "gone.png")
    manifest = os.path.join(str(tmp_path), "manifest.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump([missing], handle)
    roi = os.path.join(str(tmp_path), "roi.json")
    with open(roi, "w", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "camera_id": "c",
                   "reference_frame": {"width": FRAME_W, "height": FRAME_H},
                   "coordinate_convention": "normalized_topleft_xy",
                   "slots": [{"slot_id": "A1",
                              "polygon": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]]}]},
                  handle)
    code = image_replay.main(["--manifest", manifest, "--roi", roi])
    assert code == 2
    captured = capsys.readouterr()
    # The portable label may keep the basename, but never the directory root or
    # the original absolute path.
    assert "frame_0000-gone.png" in captured.err
    assert_no_local_path(captured.err, missing, str(tmp_path), "frames")


def test_corrupt_image_error_stays_portable(tmp_path):
    good = write_frame(tmp_path / "f", "a.png")
    bad = write_frame(tmp_path / "f", "b.png")
    with open(bad, "wb") as handle:
        handle.write(b"corrupt")
    report = run_image_replay([good, bad], roi_config(),
                              MeanIntensityTestClassifier())
    error = report["summary"]["errors"][0]
    assert error["category"] == "frame_read"
    assert "frame_0001-b.png" in error["error"]
    assert str(tmp_path) not in json.dumps(report, sort_keys=True)


def test_absolute_manifest_replay_still_byte_deterministic(tmp_path):
    roots = [tmp_path / "root-one", tmp_path / "root-two-deeper"]
    outputs = []
    for root in roots:
        paths = [write_frame(root / "frames", "f0.png"),
                 write_frame(root / "frames", "f1.png")]
        manifest = os.path.join(str(root), "manifest.json")
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump([str(p) for p in paths], handle)
        roi = os.path.join(str(root), "roi.json")
        with open(roi, "w", encoding="utf-8") as handle:
            json.dump(json.loads(json.dumps({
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
            })), handle)
        out = os.path.join(str(root), "report.json")
        events = os.path.join(str(root), "events.jsonl")
        code = image_replay.main(["--manifest", manifest, "--roi", roi,
                                  "--out", out, "--events-out", events])
        assert code == 0
        with open(out, "rb") as handle:
            outputs.append((handle.read(), open(events, "rb").read()))
    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1] == outputs[1][1]


# ------------------------------------------------------- §2 sanitizer edges


@pytest.mark.parametrize("label", [
    "\tframes/a.png", "frames/a.png\t", "\nframes/a.png", "frames/a.png\n",
    "\x00frames/a.png", "frames/a.png\x00", "\x0bframes/a.png",
    "frames/\x07a.png",
])
def test_control_characters_at_any_position_are_rejected(label):
    assert sanitize_image_ref(label) is None


@pytest.mark.parametrize("label,expected", [
    ("./frames/a.png", "frames/a.png"),
    ("frames\\a.png", "frames/a.png"),
    ("frames/a.png", "frames/a.png"),
    ("a-b_c.1.jpg", "a-b_c.1.jpg"),
])
def test_ordinary_relative_paths_still_normalize(label, expected):
    assert sanitize_image_ref(label) == expected


def test_surrounding_spaces_are_trimmed_not_control_chars():
    assert sanitize_image_ref("  frames/a.png  ") == "frames/a.png"


# ------------------------------------------------ §3 descriptor completeness


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_actual_descriptor_with_sha_and_device_is_reproducible(device):
    descriptor = build_classifier_descriptor(
        CLASSIFIER_ACTUAL, weight_sha256=WEIGHT_SHA, device=device)
    assert descriptor == {"kind": CLASSIFIER_ACTUAL,
                          "weight_sha256": WEIGHT_SHA, "device": device}
    identity = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor=descriptor)
    assert identity["reproducible"] is True


def test_actual_descriptor_without_device_cannot_claim_reproducibility():
    built = build_classifier_descriptor(CLASSIFIER_ACTUAL,
                                        weight_sha256=WEIGHT_SHA)
    assert built == {"kind": CLASSIFIER_ACTUAL, "opaque": True}
    identity = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor=built)
    assert identity["reproducible"] is False

    # An explicit descriptor claiming actual_smallcnn without a device is
    # malformed and must be rejected, not silently accepted.
    with pytest.raises(ValueError) as exc_info:
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "weight_sha256": WEIGHT_SHA},
            CLASSIFIER_ACTUAL)
    assert "execution device" in str(exc_info.value)


def test_actual_descriptor_without_sha_cannot_claim_reproducibility():
    built = build_classifier_descriptor(CLASSIFIER_ACTUAL, device="cpu")
    assert built == {"kind": CLASSIFIER_ACTUAL, "opaque": True}
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "device": "cpu"}, CLASSIFIER_ACTUAL)


def test_unsupported_device_still_rejected():
    with pytest.raises(ValueError) as exc_info:
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "weight_sha256": WEIGHT_SHA,
             "device": "tpu"}, CLASSIFIER_ACTUAL)
    assert "unsupported device" in str(exc_info.value)


@pytest.mark.parametrize("bad", ["ABC", "a" * 63, "g" * 64, None, 12])
def test_malformed_weight_sha_still_rejected(bad):
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_ACTUAL, "weight_sha256": bad,
             "device": "cpu"}, CLASSIFIER_ACTUAL)


def test_unknown_custom_callable_stays_opaque(tmp_path):
    path = write_frame(tmp_path / "f")
    report = run_image_replay([path], roi_config(), lambda crop: 1)
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}


def test_test_double_descriptor_must_match_actual_threshold(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier = MeanIntensityTestClassifier(threshold=140.0)
    with pytest.raises(ValueError) as exc_info:
        run_image_replay(
            [path], roi_config(), classifier,
            classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                                   "threshold": 90.0})
    assert "does not match" in str(exc_info.value)

    report = run_image_replay(
        [path], roi_config(), classifier,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 140.0})
    assert report["configuration"]["reproducible"] is True


def test_descriptor_without_inspectable_metadata_is_opaque(tmp_path):
    class NoMetadata(object):
        def __call__(self, crop):
            return 0

    path = write_frame(tmp_path / "f")
    report = run_image_replay([path], roi_config(), NoMetadata())
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"]["opaque"] is True


# ------------------------------------------- §4 strict identity/descriptor


@pytest.mark.parametrize("bad", [
    {"kind": CLASSIFIER_ACTUAL, "weight_sha256": WEIGHT_SHA},  # no device
    {"kind": CLASSIFIER_ACTUAL, "weight_sha256": "xyz", "device": "cpu"},
    {"kind": CLASSIFIER_TEST_DOUBLE},                          # no threshold
    {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": float("nan")},
    {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": float("inf")},
    {"kind": "mystery"},
    {"threshold": 127.5},
    {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5, "device": "cpu"},
])
def test_compute_run_identity_rejects_malformed_descriptors(bad):
    with pytest.raises(ValueError):
        compute_run_identity(["a" * 64], roi_config(), 1, 12.0, 8,
                             classifier_descriptor=bad)


def test_non_finite_threshold_rejected_by_validator():
    with pytest.raises(ValueError):
        validate_classifier_descriptor(
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": float("nan")},
            CLASSIFIER_TEST_DOUBLE)


def test_valid_descriptors_keep_identity_deterministic():
    first = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                               "weight_sha256": WEIGHT_SHA, "device": "cpu"})
    second = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                               "weight_sha256": WEIGHT_SHA, "device": "cpu"})
    assert first["run_fingerprint"] == second["run_fingerprint"]
    assert first["run_id"] == second["run_id"]
    assert first["reproducible"] is True


# ------------------------------------------------- §5 event ordinal integrity


def _event(**overrides):
    identity = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    values = {
        "frame_index": 2,
        "image_id": "f0002-aaaaaaaaaaaa",
    }
    values.update(overrides)
    return make_event(
        identity["run_id"], identity["run_fingerprint"], 0,
        values["frame_index"], values["image_id"], "frames/f2.png", "A1",
        "slot_state_initialized", None, 1, "first_observation", 0,
        CLASSIFIER_TEST_DOUBLE,
    )


def test_image_ordinal_matching_frame_index_passes():
    assert validate_event(_event()) is True


def test_image_ordinal_mismatch_is_rejected():
    problems = event_problems(_event(image_id="f0005-aaaaaaaaaaaa"))
    assert any("does not match frame_index" in p for p in problems)
    with pytest.raises(EventSchemaError):
        validate_event(_event(image_id="f0005-aaaaaaaaaaaa"))


def test_sequence_accepts_matching_ordinals_and_rejects_mismatch():
    good = [_event(frame_index=0, image_id="f0000-aaaaaaaaaaaa"),
            _event(frame_index=1, image_id="f0001-bbbbbbbbbbbb")]
    for index, event in enumerate(good):
        good[index] = dict(event, event_index=index)
    # rebuild ids for the new indices via make_event semantics
    identity = compute_run_identity(
        ["a" * 64], roi_config(), 1, 12.0, 8,
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                               "threshold": 127.5})
    good = [
        make_event(identity["run_id"], identity["run_fingerprint"], 0, 0,
                   "f0000-aaaaaaaaaaaa", "frames/f0.png", "A1",
                   "slot_state_initialized", None, 1, "first_observation", 0,
                   CLASSIFIER_TEST_DOUBLE),
        make_event(identity["run_id"], identity["run_fingerprint"], 1, 1,
                   "f0001-bbbbbbbbbbbb", "frames/f1.png", "A2",
                   "slot_state_initialized", None, 0, "first_observation", 0,
                   CLASSIFIER_TEST_DOUBLE),
    ]
    assert validate_event_sequence(good) is True
    bad = list(good)
    bad[1] = dict(bad[1], image_id="f0007-bbbbbbbbbbbb")
    with pytest.raises(EventSchemaError) as exc_info:
        validate_event_sequence(bad)
    assert any("does not match frame_index" in p
               for p in exc_info.value.problems)


def test_committed_prior_event_artifacts_still_validate():
    base = os.path.join(REPO_ROOT, "reports", "consolidation")
    for name in ("phase47d_replay_test_double.json",
                 "phase47d_replay_actual_smallcnn.json",
                 "phase47e_replay_relative.json",
                 "phase47e_replay_actual_smallcnn.json"):
        with open(os.path.join(base, name), encoding="utf-8") as handle:
            report = json.load(handle)
        validate_event_sequence(report["events"])
