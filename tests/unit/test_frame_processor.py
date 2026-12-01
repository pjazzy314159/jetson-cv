"""Unit, parity, in-memory, and mailbox handoff tests for FrameProcessor (Phase 4.8A)."""

import numpy as np
import pytest

from jetson_cv.runtime.events import (
    ERROR_CLASSIFIER,
    ERROR_CROP_GEOMETRY,
    ERROR_PREVIEW,
)
from jetson_cv.runtime.adapters import InMemoryFrameSource
from jetson_cv.runtime.frame_source import Frame
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_TEST_DOUBLE,
    ImageSequenceError,
    compute_run_identity,
    derive_classifier_descriptor,
    file_sha256,
    make_image_id,
    run_image_replay,
)
from jetson_cv.runtime.mailbox import LatestFrameMailbox
from jetson_cv.runtime.processor import FrameProcessor
from jetson_cv.runtime.roi import ROIConfig, ROISlot


class ThresholdClassifier(object):
    def __init__(self, threshold=127.5):
        self.threshold = float(threshold)

    def __call__(self, crop):
        return 1 if float(crop.mean()) > self.threshold else 0


def _two_slot_roi():
    return ROIConfig(
        schema_version=1,
        camera_id="test",
        coordinate_convention="normalized_top_left",
        width=200,
        height=100,
        slots=(
            ROISlot(
                slot_id="s1",
                polygon=((0.05, 0.1), (0.45, 0.1), (0.45, 0.9), (0.05, 0.9)),
                area=0.32,
            ),
            ROISlot(
                slot_id="s2",
                polygon=((0.55, 0.1), (0.95, 0.1), (0.95, 0.9), (0.55, 0.9)),
                area=0.32,
            ),
        ),
    )


def _make_frame(index, left_val, right_val, width=200, height=100):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, : width // 2, :] = int(left_val)
    img[:, width // 2 :, :] = int(right_val)
    return Frame(
        index=index,
        capture_timestamp=index * 0.033,
        image=img,
    )


def _synthetic_identity(roi_cfg, classifier, stride=1):
    desc = derive_classifier_descriptor(classifier, CLASSIFIER_TEST_DOUBLE)
    return compute_run_identity(
        ["0" * 64],
        roi_cfg,
        stride,
        12.0,
        8,
        classifier_descriptor=desc,
    )


def _make_processor(roi_cfg=None, classifier=None, stride=1, preview_writer=None):
    roi_cfg = roi_cfg or _two_slot_roi()
    classifier = classifier or ThresholdClassifier(127.5)
    ident = _synthetic_identity(roi_cfg, classifier, stride=stride)
    return FrameProcessor(
        roi_cfg,
        classifier,
        classifier_kind=CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"],
        run_fingerprint=ident["run_fingerprint"],
        stride=stride,
        preview_writer=preview_writer,
    )


# ---------------------------------------------------------------------------
# A. Direct processor tests
# ---------------------------------------------------------------------------


def test_processor_first_unchanged_change_and_audit():
    proc = _make_processor()
    # Frame 0: first observation classifies both slots.
    r0 = proc.process_frame(_make_frame(0, 200, 10), "f0000-aaaaaaaaaaaa", "f0.png")
    assert not r0.failed
    assert len(r0.observations) == 2
    assert all(o["invoked"] for o in r0.observations)
    assert [o["prediction"] for o in r0.observations] == [1, 0]
    assert len(r0.events) == 2

    # Frame 1: unchanged -> retained without classifier invocation.
    r1 = proc.process_frame(_make_frame(1, 200, 10), "f0001-bbbbbbbbbbbb", "f1.png")
    assert all(not o["invoked"] for o in r1.observations)
    assert proc.classifier_invocations == 2

    # Frame 2: s2 changes -> only s2 invoked.
    r2 = proc.process_frame(_make_frame(2, 200, 240), "f0002-cccccccccccc", "f2.png")
    assert r2.observations[0]["invoked"] is False
    assert r2.observations[1]["invoked"] is True
    assert r2.observations[1]["prediction"] == 1
    assert proc.classifier_invocations == 3

    # Frames 3..7: unchanged; s1 audits at frame 8 (8 obs since frame 0).
    for idx in range(3, 8):
        ri = proc.process_frame(_make_frame(idx, 200, 240), "f%04d-dddddddddddd" % idx, "f%d.png" % idx)
        assert all(not o["invoked"] for o in ri.observations)
    r8 = proc.process_frame(_make_frame(8, 200, 240), "f0008-eeeeeeeeeeee", "f8.png")
    assert r8.observations[0]["invoked"] is True
    assert r8.observations[1]["invoked"] is False
    assert proc.slot_states() == {"s1": 1, "s2": 1}


def test_processor_rejects_bad_metadata_and_size_and_non_monotonic():
    proc = _make_processor()
    with pytest.raises(ImageSequenceError):
        proc.process_frame(_make_frame(0, 0, 0, width=100, height=50), "f0000-aaaaaaaaaaaa", "f0.png")
    with pytest.raises(ValueError):
        proc.process_frame(_make_frame(0, 0, 0), "bad-id", "f0.png")
    with pytest.raises(ValueError):
        proc.process_frame(_make_frame(0, 0, 0), "f0000-aaaaaaaaaaaa", "/abs/path.png")
    with pytest.raises(ValueError):
        proc.process_frame(_make_frame(0, 0, 0), "f0000-aaaaaaaaaaaa", "../escape.png")

    proc.process_frame(_make_frame(0, 0, 0), "f0000-aaaaaaaaaaaa", "f0.png")
    with pytest.raises(ValueError):
        proc.process_frame(_make_frame(0, 0, 0), "f0000-aaaaaaaaaaaa", "f0.png")


def test_processor_preview_callback_and_failure():
    seen = []

    def preview(frame, cfg, obs):
        seen.append((frame.index, len(obs)))
        if frame.index == 1:
            raise RuntimeError("preview boom")

    proc = _make_processor(stride=2, preview_writer=preview)
    r0 = proc.process_frame(_make_frame(0, 200, 10), "f0000-aaaaaaaaaaaa", "f0.png")
    assert not r0.failed
    # Frame 1 has no due observations (stride=2), preview still runs and fails.
    r1 = proc.process_frame(_make_frame(1, 200, 10), "f0001-bbbbbbbbbbbb", "f1.png")
    assert r1.failed
    assert r1.observations == []
    assert r1.errors[0]["category"] == ERROR_PREVIEW
    assert seen == [(0, 2), (1, 0)]


def test_processor_partial_slot_failure_retains_successful_slot():
    class FlakyClassifier(object):
        def __init__(self):
            self.calls = 0

        def __call__(self, crop):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("s2 boom")
            return 1

    proc = _make_processor(classifier=FlakyClassifier())
    r0 = proc.process_frame(_make_frame(0, 200, 10), "f0000-aaaaaaaaaaaa", "f0.png")
    assert r0.failed
    assert r0.observations_succeeded == 1
    assert r0.observations_failed == 1
    assert r0.errors[0]["category"] == ERROR_CLASSIFIER
    assert r0.errors[0]["slot_id"] == "s2"
    assert len(r0.events) == 1
    assert proc.slot_states()["s1"] == 1
    assert proc.slot_states()["s2"] is None


# ---------------------------------------------------------------------------
# B. Replay parity tests
# ---------------------------------------------------------------------------


def test_replay_and_direct_processor_parity(tmp_path):
    cv2 = pytest.importorskip("cv2")
    roi_cfg = _two_slot_roi()
    clf = ThresholdClassifier(127.5)
    frames_data = [(200, 10), (200, 10), (10, 240)]
    paths = []
    for idx, (lval, rval) in enumerate(frames_data):
        f = _make_frame(idx, lval, rval)
        p = tmp_path / ("img_%02d.png" % idx)
        assert cv2.imwrite(str(p), f.image)
        paths.append(str(p))

    report = run_image_replay(paths, roi_cfg, clf, stride=1)

    digests = [file_sha256(p) for p in paths]
    proc = FrameProcessor(
        roi_cfg,
        ThresholdClassifier(127.5),
        classifier_kind=CLASSIFIER_TEST_DOUBLE,
        run_id=report["run_id"],
        run_fingerprint=report["run_fingerprint"],
        stride=1,
    )
    direct_frames = []
    direct_events = []
    for idx, (lval, rval) in enumerate(frames_data):
        f = _make_frame(idx, lval, rval)
        res = proc.process_frame(
            f,
            image_id=make_image_id(idx, digests[idx]),
            image_ref=report["frames"][idx]["image_ref"],
        )
        direct_frames.append(res.to_frame_record())
        direct_events.extend(res.events)

    assert direct_frames == report["frames"]
    assert len(direct_events) == 4
    assert proc.events_emitted == len(direct_events)
    assert proc.events() == report["events"] == direct_events
    assert proc.slot_states() == report["summary"]["state_snapshots"]
    assert proc.classifier_invocations == report["summary"]["classifier_invocations"]


# ---------------------------------------------------------------------------
# C. In-memory source tests
# ---------------------------------------------------------------------------


def test_in_memory_frame_source_with_processor():
    images = [_make_frame(i, 200, 10 if i < 2 else 240).image for i in range(3)]
    src = InMemoryFrameSource(images)
    proc = _make_processor()
    src.open()
    try:
        processed = []
        while True:
            frame = src.read()
            if frame is None:
                break
            res = proc.process_frame(
                frame,
                image_id="f%04d-1234567890ab" % frame.index,
                image_ref="mem_%d.png" % frame.index,
            )
            processed.append(res.frame_index)
    finally:
        src.close()
    assert processed == [0, 1, 2]
    assert proc.slot_states() == {"s1": 1, "s2": 1}


# ---------------------------------------------------------------------------
# D. Mailbox handoff compatibility test
# ---------------------------------------------------------------------------


def test_mailbox_single_consumer_handoff_and_closure():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()

    mailbox.publish(_make_frame(0, 200, 10))
    frame0 = mailbox.consume(timeout=0.1)
    assert frame0 is not None
    assert mailbox.overwritten == 0
    r0 = proc.process_frame(frame0, "f0000-1234567890ab", "live_0.png")
    assert len(r0.events) == 2

    mailbox.publish(_make_frame(1, 200, 10))
    mailbox.publish(_make_frame(2, 200, 240))
    frame2 = mailbox.consume(timeout=0.1)
    assert frame2.index == 2
    assert mailbox.overwritten == 1
    r2 = proc.process_frame(frame2, "f0002-1234567890ab", "live_2.png")
    assert r2.observations[1]["invoked"] is True

    mailbox.close()
    eof_frame = mailbox.consume(timeout=0.1)
    assert eof_frame is None


def test_processor_image_id_validation_and_no_index_advance():
    proc = _make_processor()
    bad_ids = [
        "f0001-aaaaaaaaaaaa",      # different frame index
        "f0000-",                  # empty suffix
        "f0000-zzzzzzzzzzzz",      # non-hex suffix
        "f0000-abc",               # too short
        "f0000-1234567890abcdef",  # too long
    ]
    for bad_id in bad_ids:
        with pytest.raises(ValueError):
            proc.process_frame(_make_frame(0, 200, 10), bad_id, "f0.png")

    # Failed validations must not advance _last_frame_index, so frame 0 still succeeds.
    res = proc.process_frame(_make_frame(0, 200, 10), "f0000-aaaaaaaaaaaa", "f0.png")
    assert res.frame_index == 0
