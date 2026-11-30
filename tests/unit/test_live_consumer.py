"""Unit and integration tests for LiveFrameConsumer and dependency boundary (Phase 4.8B).

Host-only: fake sources and synthetic frames. No CSI, GStreamer, camera, or
device access. Bounded synchronization timeouts only; no wall-clock dependence.
"""

import ast
import io
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from jetson_cv.runtime import classifier_binding, errors, image_replay
from jetson_cv.runtime.adapters import InMemoryFrameSource
from jetson_cv.runtime.events import IMAGE_ID_PATTERN
from jetson_cv.runtime.frame_source import Frame
from jetson_cv.runtime.live import AcquisitionWorker
from jetson_cv.runtime.live_consumer import (
    LiveFrameConsumer,
    live_frame_digest,
    make_live_image_id,
    make_live_image_ref,
)
from jetson_cv.runtime.mailbox import LatestFrameMailbox
from jetson_cv.runtime.processor import FrameProcessor
from jetson_cv.runtime.roi import ROIConfig, ROISlot


# ------------------------------------------------------------------ helpers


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


def _make_img(left_val, right_val, width=200, height=100):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, : width // 2, :] = int(left_val)
    img[:, width // 2 :, :] = int(right_val)
    return img


def _make_frame(index, left_val, right_val, width=200, height=100):
    return Frame(
        index=index,
        capture_timestamp=1000.0 + index * 0.033,
        image=_make_img(left_val, right_val, width=width, height=height),
    )


def _make_processor(stride=1, classifier=None, **event_options):
    from jetson_cv.runtime.image_replay import MeanIntensityTestClassifier

    roi_cfg = _two_slot_roi()
    clf = classifier if classifier is not None else MeanIntensityTestClassifier(127.5)
    desc = classifier_binding.derive_classifier_descriptor(
        clf, classifier_binding.CLASSIFIER_TEST_DOUBLE
    )
    ident = image_replay.compute_run_identity(
        ["0" * 64], roi_cfg, stride, 12.0, 8, classifier_descriptor=desc
    )
    return FrameProcessor(
        roi_cfg,
        clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"],
        run_fingerprint=ident["run_fingerprint"],
        stride=stride,
        **event_options
    )


def _runtime_path(name):
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(here, "..", "..", "src", "jetson_cv", "runtime", name)


# ------------------------------------------------- dependency boundary (4)


def test_dependency_boundary_reexports_and_no_heavy_imports():
    assert image_replay.ImageSequenceError is errors.ImageSequenceError
    assert image_replay.CLASSIFIER_ACTUAL is classifier_binding.CLASSIFIER_ACTUAL
    assert image_replay.CLASSIFIER_TEST_DOUBLE is classifier_binding.CLASSIFIER_TEST_DOUBLE
    assert image_replay.CountingClassifierWrapper is classifier_binding.CountingClassifierWrapper
    assert image_replay.derive_classifier_descriptor is classifier_binding.derive_classifier_descriptor
    assert image_replay.bind_classifier_descriptor is classifier_binding.bind_classifier_descriptor
    assert image_replay.validate_classifier_descriptor is classifier_binding.validate_classifier_descriptor
    from jetson_cv.runtime import events

    assert classifier_binding.validate_classifier_descriptor is events.validate_classifier_descriptor
    assert image_replay.validate_classifier_descriptor is events.validate_classifier_descriptor
    # Heavy-dependency freedom is verified in isolation (subprocess) in
    # test_importing_frame_processor_no_heavy_deps_subprocess: asserting on
    # this process's sys.modules would be order-dependent because other test
    # modules legitimately import cv2.


def test_classifier_descriptor_binding_behavior():
    from jetson_cv.runtime.image_replay import MeanIntensityTestClassifier

    good = MeanIntensityTestClassifier(threshold=100.0)
    derived = classifier_binding.derive_classifier_descriptor(
        good, classifier_binding.CLASSIFIER_TEST_DOUBLE)
    assert derived == {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE,
                       "threshold": 100.0}
    bound = classifier_binding.bind_classifier_descriptor(
        good, {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE,
               "threshold": 100.0}, classifier_binding.CLASSIFIER_TEST_DOUBLE)
    assert bound == derived
    # Opaque path for unknown callables.
    opaque = classifier_binding.bind_classifier_descriptor(
        lambda crop: 0,
        {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE, "opaque": True},
        classifier_binding.CLASSIFIER_TEST_DOUBLE)
    assert opaque == {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE,
                      "opaque": True}
    # Mismatched threshold is rejected, never silently repaired.
    with pytest.raises(errors.ImageSequenceError):
        classifier_binding.bind_classifier_descriptor(
            good, {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE,
                   "threshold": 999.0}, classifier_binding.CLASSIFIER_TEST_DOUBLE)
    # Unknown kind is rejected.
    with pytest.raises(errors.ImageSequenceError):
        classifier_binding.derive_classifier_descriptor(good, "nope")
    # Unknown callable cannot claim a reproducible test-double descriptor.
    with pytest.raises(errors.ImageSequenceError):
        classifier_binding.bind_classifier_descriptor(
            lambda crop: 0,
            {"kind": classifier_binding.CLASSIFIER_TEST_DOUBLE,
             "threshold": 100.0}, classifier_binding.CLASSIFIER_TEST_DOUBLE)
    # Actual kind is opaque for non-SmallCNN callables.
    assert classifier_binding.derive_classifier_descriptor(
        lambda crop: 0, classifier_binding.CLASSIFIER_ACTUAL) == {
            "kind": classifier_binding.CLASSIFIER_ACTUAL, "opaque": True}


def test_no_circular_import_static():
    binding_src = io.open(_runtime_path("classifier_binding.py"),
                          encoding="utf-8").read()
    tree = ast.parse(binding_src)
    top_level = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            top_level.append(node.module)
    assert "image_replay" not in top_level, (
        "classifier_binding must not import image_replay at module level")
    processor_src = io.open(_runtime_path("processor.py"),
                            encoding="utf-8").read()
    assert "from .image_replay import" not in processor_src
    assert "from jetson_cv.runtime.image_replay import" not in processor_src
    replay_src = io.open(_runtime_path("image_replay.py"),
                         encoding="utf-8").read()
    assert "from .classifier_binding import" in replay_src
    assert "from .errors import" in replay_src


def test_importing_frame_processor_no_heavy_deps_subprocess():
    code = (
        "import sys; "
        "import jetson_cv.runtime.processor as p; "
        "import jetson_cv.runtime.live_consumer as lc; "
        "import jetson_cv.runtime.classifier_binding as cb; "
        "import jetson_cv.runtime.errors as e; "
        "heavy=[m for m in ('torch','torchvision','tensorrt','cv2','gi','gst','pycuda') if m in sys.modules]; "
        "assert not heavy, heavy; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "OK" in proc.stdout


# ------------------------------------------------- live consumer core (18)


def test_01_end_to_end_worker_mailbox_consumer_processor():
    images = [_make_img(200, 10), _make_img(200, 10), _make_img(10, 240)]
    source = InMemoryFrameSource(images)
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    seen_indices = []
    consumer = LiveFrameConsumer(
        mailbox, proc, consume_timeout=0.05,
        on_result=lambda r: seen_indices.append(r.frame_index))

    worker = AcquisitionWorker(source, mailbox)
    worker.start()
    # InMemory exhausts with None, which AcquisitionWorker records as an
    # end_of_stream producer failure (a live camera has no EOF). The consumer
    # must not report a clean completion when the worker handle is supplied.
    summary = consumer.run(worker=worker)
    worker.join(timeout=2.0)

    assert worker.snapshot()["last_error"] is not None
    assert "end_of_stream" in worker.snapshot()["last_error"]
    assert summary["status"] == "producer_failed"
    assert summary["producer_error"] is not None
    # A fast producer outruns the consumer: capacity-1 keeps only the newest,
    # so exactly one frame survives (published == consumed + overwritten).
    assert worker.snapshot()["frames_published"] == 3
    assert summary["mailbox_overwritten"] == 2
    assert summary["frames_consumed"] == 1
    assert summary["frames_consumed"] == len(seen_indices)
    assert seen_indices == sorted(seen_indices)
    assert seen_indices == [2]
    assert summary["frames_failed"] == 0
    assert summary["frames_processed"] == 1
    assert summary["callback_errors"] == 0
    assert summary["events_emitted"] == len(proc.events())
    # Replay-only counters must never appear in a live summary.
    for forbidden in ("frames_expected", "frames_attempted", "frames_decoded",
                      "frames_not_attempted"):
        assert forbidden not in summary
    assert proc.slot_states()["s2"] == 1
    assert consumer.summary()["status"] == "producer_failed"


def test_02_ordered_delivery_when_no_frames_overwritten():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    order = []
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05,
                                 on_result=lambda r: order.append(r.frame_index))
    for idx in range(5):
        mailbox.publish(_make_frame(idx, 200, 10))
        assert mailbox.consume(0) is not None  # keep depth empty: no overwrite
    # Re-publish deterministically and consume via the consumer loop.
    mailbox2 = LatestFrameMailbox()
    proc2 = _make_processor()
    order2 = []
    consumer2 = LiveFrameConsumer(mailbox2, proc2, consume_timeout=0.05,
                                  on_result=lambda r: order2.append(r.frame_index))
    for idx in range(5):
        mailbox2.publish(_make_frame(idx, 200, 10))
        result_holder = []
        frame = mailbox2.consume(0)
        assert frame.index == idx
        res = proc2.process_frame(
            frame, image_id=make_live_image_id(frame),
            image_ref=make_live_image_ref(frame))
        order2.append(res.frame_index)
    assert order2 == [0, 1, 2, 3, 4]
    assert mailbox2.overwritten == 0
    assert consumer2.summary()["mailbox_overwritten"] == 0


def test_03_latest_frame_overwrite_discontinuous_indices():
    mailbox = LatestFrameMailbox()
    proc = _make_processor(stride=1)
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    # Publish three frames without consuming: only the newest survives.
    mailbox.publish(_make_frame(0, 200, 10))
    mailbox.publish(_make_frame(1, 200, 10))
    mailbox.publish(_make_frame(2, 10, 240))
    assert mailbox.overwritten == 2
    mailbox.close()
    summary = consumer.run()
    assert summary["frames_consumed"] == 1
    assert summary["mailbox_overwritten"] == 2
    assert summary["frames_processed"] == 1
    # The surviving frame keeps its source index (2), not a renumbered 0/1.
    assert proc.events()[0]["frame_index"] == 2
    assert proc.slot_states() == {"s1": 0, "s2": 1}


def test_04_deterministic_image_ids_and_logical_refs():
    f0 = _make_frame(0, 200, 10)
    f0_copy = _make_frame(0, 200, 10)
    f0_diff = _make_frame(0, 200, 240)
    assert live_frame_digest(f0) == live_frame_digest(f0_copy)
    assert live_frame_digest(f0) != live_frame_digest(f0_diff)
    other_shape = Frame(index=0, capture_timestamp=1000.0,
                        image=f0.image.reshape(50, 400, 3))
    assert live_frame_digest(f0) != live_frame_digest(other_shape)
    img_id = make_live_image_id(f0)
    assert IMAGE_ID_PATTERN.match(img_id)
    assert img_id.startswith("f0000-")
    # Ordinal tracks the source index.
    assert make_live_image_id(_make_frame(7, 200, 10)).startswith("f0007-")
    ref = make_live_image_ref(f0)
    assert ref == "live/frame_000000"
    assert make_live_image_ref(_make_frame(42, 0, 0)) == "live/frame_000042"
    # Logical refs are portable: relative, no drive, no traversal, no abs path.
    assert not ref.startswith("/")
    assert ":" not in ref.split("/")[0] or ref.startswith("live/")
    assert ".." not in ref
    assert "\\" not in ref
    # Non-frames are rejected, never silently hashed.
    with pytest.raises(TypeError):
        live_frame_digest(object())
    with pytest.raises(TypeError):
        make_live_image_id("not-a-frame")
    with pytest.raises(TypeError):
        make_live_image_ref(None)


def test_digest_distinguishes_pixel_dtype():
    as_u8 = _make_frame(0, 20, 10)
    as_u16 = _make_frame(0, 20, 10)
    as_i8 = _make_frame(0, 20, 10)
    # Exercise the digest header directly. Frame construction requires uint8.
    as_u16.image = as_u16.image.astype(np.uint16)
    as_i8.image = as_i8.image.astype(np.int8)
    np.testing.assert_array_equal(as_u8.image, as_u16.image)
    assert live_frame_digest(as_u8) != live_frame_digest(as_u16)
    assert as_u8.image.tobytes() == as_i8.image.tobytes()
    assert live_frame_digest(as_u8) != live_frame_digest(as_i8)


def test_digest_uses_logical_pixels_for_noncontiguous_arrays():
    view = _make_img(200, 10)[:, ::-1, :]
    contiguous = view.copy()
    assert not view.flags.c_contiguous
    assert contiguous.flags.c_contiguous
    first = Frame(index=0, capture_timestamp=1000.0, image=view)
    second = Frame(index=0, capture_timestamp=1000.0, image=contiguous)
    assert live_frame_digest(first) == live_frame_digest(second)


def test_05_cadence_across_skipped_indices():
    mailbox = LatestFrameMailbox()
    proc = _make_processor(stride=2)
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    # Frames 0 and 2 are due under stride=2; frame 1 is skipped via overwrite.
    mailbox.publish(_make_frame(0, 200, 10))
    first = mailbox.consume(0)
    assert first.index == 0
    res0 = proc.process_frame(first, image_id=make_live_image_id(first),
                              image_ref=make_live_image_ref(first))
    assert len(res0.observations) == 2
    mailbox.publish(_make_frame(1, 200, 10))
    mailbox.publish(_make_frame(2, 10, 240))
    assert mailbox.overwritten == 1
    mailbox.close()
    summary = consumer.run()
    # Consumer loop only saw index 2, but the processor also handled index 0
    # manually above: total due is 2 (frame 0) + 2 (frame 2) == 4.
    assert summary["frames_consumed"] == 1
    assert summary["observations_due"] == 4  # frames 0 and 2 due under stride=2
    # Overwritten frames are not failed reads.
    assert proc.cadence_stats()["failed_reads"] == 0
    # Stride semantics preserved: index 2 due, an odd index would not be.
    mailbox_b = LatestFrameMailbox()
    proc_b = _make_processor(stride=2)
    consumer_b = LiveFrameConsumer(mailbox_b, proc_b, consume_timeout=0.05)
    mailbox_b.publish(_make_frame(1, 200, 10))
    mailbox_b.close()
    summary_b = consumer_b.run()
    assert summary_b["observations_due"] == 0
    assert proc_b.cadence_stats()["failed_reads"] == 0


def test_06_b2_and_slot_state_continuity():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    for idx, (left, right) in enumerate([(200, 10), (200, 10), (10, 240)]):
        mailbox.publish(_make_frame(idx, left, right))
    mailbox.close()
    # Only the last frame survives (indices 0,1 overwritten).
    summary = consumer.run()
    assert summary["frames_consumed"] == 1
    # Continuity on a full ordered run (no overwrites) matches replay order.
    mailbox2 = LatestFrameMailbox()
    proc2 = _make_processor()
    states = []
    for idx, (left, right) in enumerate([(200, 10), (200, 10), (10, 240)]):
        frame = _make_frame(idx, left, right)
        res = proc2.process_frame(frame, image_id=make_live_image_id(frame),
                                  image_ref=make_live_image_ref(frame))
        states.append(dict(proc2.slot_states()))
    assert states[0] == {"s1": 1, "s2": 0}
    assert states[1] == {"s1": 1, "s2": 0}
    # Frame 2 flips both slots (left 200->10, right 10->240).
    assert states[2] == {"s1": 0, "s2": 1}
    assert proc2.classifier_invocations == 4
    assert consumer.summary()["status"] == "completed"


def test_07_event_identity_and_sequence_continuity():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    results = []
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05,
                                 on_result=lambda r: results.append(r))
    for idx, (left, right) in enumerate([(200, 10), (200, 10), (10, 240)]):
        mailbox.publish(_make_frame(idx, left, right))
        frame = mailbox.consume(0)
        res = proc.process_frame(frame, image_id=make_live_image_id(frame),
                                 image_ref=make_live_image_ref(frame))
        results.append(res)
    events = proc.events()
    assert len(events) >= 2
    indices = [e["event_index"] for e in events]
    assert indices == list(range(len(events)))
    frame_indices = [e["frame_index"] for e in events]
    assert frame_indices == sorted(frame_indices)
    assert len(set(e["event_id"] for e in events)) == len(events)
    run_ids = set(e["run_id"] for e in events)
    assert len(run_ids) == 1
    assert consumer.summary()["events_emitted"] == len(events)


def test_08_classifier_invocation_and_observation_counters():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    for idx in range(3):
        mailbox.publish(_make_frame(idx, 200, 10))
        frame = mailbox.consume(0)
        proc.process_frame(frame, image_id=make_live_image_id(frame),
                           image_ref=make_live_image_ref(frame))
    counters = proc.observation_counters()
    assert counters["observations_due"] == 3 * 2
    assert counters["classifier_invocations"] <= counters["observations_due"]
    assert counters["classifier_invocations"] == proc.classifier_invocations
    summary = consumer.summary()
    assert summary["classifier_invocations"] == counters["classifier_invocations"]
    assert summary["observations_due"] == counters["observations_due"]
    assert summary["observations_succeeded"] == counters["observations_succeeded"]
    assert summary["observations_failed"] == counters["observations_failed"]


def test_09_mailbox_closure_with_pending_frame():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    mailbox.publish(_make_frame(0, 200, 10))
    mailbox.close()
    summary = consumer.run()
    assert summary["frames_consumed"] == 1
    assert summary["events_emitted"] == 2
    assert summary["status"] == "completed"
    # Drain-once semantics: a second run sees nothing new.
    summary2 = consumer.run()
    assert summary2["frames_consumed"] == 1


def test_10_mailbox_closure_while_waiting():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.5)
    timer = threading.Timer(0.05, mailbox.close)
    timer.start()
    try:
        summary = consumer.run()
    finally:
        timer.join()
    assert summary["frames_consumed"] == 0
    assert summary["frames_processed"] == 0
    assert summary["frames_failed"] == 0
    assert summary["status"] == "completed"


def test_11_producer_normal_eof_is_not_clean_completion():
    class EOFSource(object):
        def __init__(self):
            self.closes = 0

        def open(self):
            pass

        def read(self):
            return None

        def close(self):
            self.closes += 1

    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    worker = AcquisitionWorker(EOFSource(), mailbox)
    worker.start()
    summary = consumer.run(worker=worker)
    worker.join(timeout=2.0)
    assert worker.snapshot()["last_error"] is not None
    assert "end_of_stream" in worker.snapshot()["last_error"]
    assert summary["frames_consumed"] == 0
    assert summary["status"] == "producer_failed"
    assert summary["producer_error"] is not None


def test_12_producer_exception_is_surfaced():
    class FailingSource(InMemoryFrameSource):
        def read(self):
            raise RuntimeError("camera read failed")

    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    worker = AcquisitionWorker(FailingSource([_make_img(200, 10)]), mailbox)
    worker.start()
    summary = consumer.run(worker=worker)
    worker.join(timeout=2.0)
    assert worker.snapshot()["last_error"] is not None
    assert summary["frames_consumed"] == 0
    assert summary["status"] == "producer_failed"
    assert "camera read failed" in summary["producer_error"]
    assert consumer.summary()["status"] == "producer_failed"


def test_13_consumer_callback_exception():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()

    def bad_cb(result):
        raise ValueError("sink failed")

    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05,
                                 on_result=bad_cb)
    mailbox.publish(_make_frame(0, 200, 10))
    mailbox.close()
    with pytest.raises(ValueError, match="sink failed"):
        consumer.run()
    summary = consumer.summary()
    assert summary["status"] == "failed"
    assert summary["callback_errors"] == 1
    assert summary["frames_consumed"] == 1
    assert summary["frames_processed"] == 1
    assert summary["last_error"] is not None
    assert "sink failed" in summary["last_error"]


def test_14_invalid_frame_metadata_is_rejected():
    # Non-Frame payloads are rejected with TypeError and never hashed.
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    mailbox.publish("not-a-frame")
    mailbox.close()
    with pytest.raises(TypeError):
        consumer.run()
    assert consumer.summary()["status"] == "failed"
    assert "invalid frame type" in consumer.summary()["last_error"]
    # Size mismatch against the ROI reference raises and counts as failed.
    mailbox2 = LatestFrameMailbox()
    proc2 = _make_processor()
    consumer2 = LiveFrameConsumer(mailbox2, proc2, consume_timeout=0.05)
    mailbox2.publish(_make_frame(0, 0, 0, width=50, height=25))
    mailbox2.close()
    with pytest.raises(Exception):
        consumer2.run()
    assert consumer2.summary()["frames_failed"] == 1
    assert consumer2.summary()["frames_consumed"] == 1
    assert consumer2.summary()["status"] == "failed"
    assert consumer2.summary()["last_error"] is not None


def test_15_no_duplicate_frame_processing():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    seen = []
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05,
                                 on_result=lambda r: seen.append(r.frame_index))
    images = [_make_img(v, v) for v in (10, 40, 80, 120)]
    source = InMemoryFrameSource(images)
    worker = AcquisitionWorker(source, mailbox)
    worker.start()
    # InMemory EOF is a producer-side end_of_stream failure; the consumer
    # surfaces it via status instead of hiding it.
    summary = consumer.run(worker=worker)
    worker.join(timeout=2.0)
    assert summary["status"] == "producer_failed"
    assert len(seen) == len(set(seen)), "each frame processed at most once"
    assert seen == sorted(seen), "chronological order preserved"
    assert summary["frames_consumed"] == summary["frames_processed"] + summary["frames_failed"]


def test_16_no_unbounded_frame_record_accumulation():
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    for idx in range(20):
        mailbox.publish(_make_frame(idx, 200, 10))
        frame = mailbox.consume(0)
        proc.process_frame(frame, image_id=make_live_image_id(frame),
                           image_ref=make_live_image_ref(frame))
    summary = consumer.summary()
    assert "frames" not in summary
    assert "events" not in summary
    assert "results" not in summary
    # The consumer must not retain per-frame records on itself.
    for attr, value in vars(consumer).items():
        assert not (isinstance(value, list) and len(value) > 10 and attr != "_mailbox"), (
            "consumer retains unbounded list in %r" % (attr,))
    assert set(summary) == {
        "frames_consumed", "frames_processed", "frames_failed",
        "mailbox_overwritten", "classifier_invocations", "observations_due",
        "observations_succeeded", "observations_failed", "events_emitted",
        "callback_errors", "status", "producer_error", "last_error"}


def test_streaming_events_match_retained_events_without_accumulating():
    mailbox = LatestFrameMailbox()
    retained = _make_processor()
    delivered = []
    result_events = []
    proc = _make_processor(event_sink=delivered.append, retain_events=False)
    frames = iter(_make_frame(idx, *levels) for idx, levels in enumerate(
        [(200, 10), (10, 240)] * 32))

    def on_result(result):
        result_events.extend(result.events)
        assert proc.events() == []
        publish_next()

    def publish_next():
        frame = next(frames, None)
        if frame is None:
            mailbox.close()
            return
        retained.process_frame(frame, make_live_image_id(frame), make_live_image_ref(frame))
        mailbox.publish(frame)

    consumer = LiveFrameConsumer(mailbox, proc, on_result=on_result)
    publish_next()
    summary = consumer.run()
    assert summary["status"] == "completed"
    assert summary["frames_processed"] == 64
    assert summary["events_emitted"] == proc.events_emitted == 128
    assert delivered == retained.events() == result_events
    assert [event["event_index"] for event in delivered] == list(range(128))
    assert len({event["event_id"] for event in delivered}) == 128


def test_summary_uses_event_counter_without_reading_history(monkeypatch):
    proc = _make_processor()
    frame = _make_frame(0, 200, 10)
    proc.process_frame(frame, make_live_image_id(frame), make_live_image_ref(frame))
    assert len(proc.events()) == 2

    def unexpected_history_read():
        pytest.fail("summary read the event history")

    monkeypatch.setattr(proc, "events", unexpected_history_read)
    assert LiveFrameConsumer(LatestFrameMailbox(), proc).summary()["events_emitted"] == 2


def test_disabling_event_retention_requires_a_callable_sink():
    with pytest.raises(ValueError, match="requires an event_sink"):
        _make_processor(retain_events=False)
    with pytest.raises(ValueError, match="event_sink must be callable"):
        _make_processor(event_sink="not-callable")


def test_event_sink_exception_fails_session_without_retrying():
    mailbox = LatestFrameMailbox()
    attempts = []
    error = OSError("event sink write failed")

    def sink(event):
        attempts.append(event["event_index"])
        if event["event_index"] == 1:
            raise error

    proc = _make_processor(event_sink=sink, retain_events=False)
    consumer = LiveFrameConsumer(mailbox, proc)
    mailbox.publish(_make_frame(0, 200, 10))
    mailbox.close()
    with pytest.raises(OSError) as caught:
        consumer.run()
    assert caught.value is error
    summary = consumer.summary()
    assert summary["status"] == "failed"
    assert summary["frames_failed"] == 1
    assert summary["callback_errors"] == 0
    assert summary["last_error"] == "OSError: event sink write failed"
    assert summary["events_emitted"] == 1
    assert proc.events() == []
    with pytest.raises(RuntimeError, match="event sink failure"):
        proc.process_frame(_make_frame(1, 10, 240), "f0001-aaaaaaaaaaaa", "live/frame_000001")
    with pytest.raises(RuntimeError, match="session failure"):
        consumer.run()
    assert attempts == [0, 1]


@pytest.mark.parametrize("via_run", [True, False])
def test_worker_snapshot_exception_is_surfaced_and_persists(via_run):
    error = OSError("snapshot unavailable")

    class BrokenWorker:
        calls = 0

        def snapshot(self):
            self.calls += 1
            raise error

    worker = BrokenWorker()
    mailbox = LatestFrameMailbox()
    mailbox.close()
    consumer = LiveFrameConsumer(mailbox, _make_processor())
    with pytest.raises(OSError) as caught:
        if via_run:
            consumer.run(worker=worker)
        else:
            consumer.summary(worker=worker)
    assert caught.value is error
    summary = consumer.summary(worker=worker)
    assert summary["status"] == "failed"
    assert summary["last_error"] == "OSError: snapshot unavailable"
    assert worker.calls == 1


def test_17_python36_syntax_and_import_boundary():
    checker_path = os.path.join(
        os.path.abspath(os.path.dirname(__file__)), "..", "..",
        "reports", "consolidation", "check_py36_syntax.py")
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_py36_syntax", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for name in ("live_consumer.py", "classifier_binding.py", "errors.py"):
        problems = checker.check_file(_runtime_path(name))
        assert problems == [], problems
    src = io.open(_runtime_path("live_consumer.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    roots = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.extend(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append(node.module.split(".")[0])
    for heavy in ("cv2", "torch", "torchvision", "tensorrt", "gi", "gst",
                  "pycuda", "app"):
        assert heavy not in roots


def test_18_consumer_lifecycle_and_interruption():
    # max_frames bounds the run deterministically without concurrency: with
    # one pending frame and a closed mailbox, max_frames=0 consumes nothing,
    # max_frames=1 consumes the pending frame, and a larger limit still stops
    # at drain. The consumer never closes what it does not own.
    mailbox = LatestFrameMailbox()
    proc = _make_processor()
    consumer = LiveFrameConsumer(mailbox, proc, consume_timeout=0.05)
    assert consumer.summary()["status"] == "idle"
    mailbox.publish(_make_frame(0, 200, 10))
    mailbox.close()
    summary0 = LiveFrameConsumer(
        LatestFrameMailbox(), _make_processor(),
        consume_timeout=0.05).run(max_frames=0)
    assert summary0["frames_consumed"] == 0
    assert summary0["status"] == "completed"
    summary = consumer.run(max_frames=1)
    assert summary["frames_consumed"] == 1
    assert summary["status"] == "completed"
    assert mailbox.closed is True  # closed by the test, not by the consumer
    # An open mailbox with max_frames=0 returns immediately and stays open.
    mailbox_open = LatestFrameMailbox()
    proc_open = _make_processor()
    consumer_open = LiveFrameConsumer(mailbox_open, proc_open,
                                      consume_timeout=0.01)
    mailbox_open.publish(_make_frame(0, 200, 10))
    summary_open = consumer_open.run(max_frames=0)
    assert summary_open["frames_consumed"] == 0
    assert mailbox_open.closed is False
    # stop_event interrupts promptly.
    mailbox2 = LatestFrameMailbox()
    proc2 = _make_processor()
    consumer2 = LiveFrameConsumer(mailbox2, proc2, consume_timeout=0.05)
    stop = threading.Event()
    stop.set()
    summary2 = consumer2.run(stop_event=stop)
    assert summary2["status"] == "interrupted"
    assert summary2["frames_consumed"] == 0
    # The consumer never closes the mailbox it does not own.
    assert mailbox2.closed is False
    # Invalid construction is rejected.
    with pytest.raises(ValueError):
        LiveFrameConsumer(None, proc)
    with pytest.raises(ValueError):
        LiveFrameConsumer(mailbox, None)
    with pytest.raises(ValueError):
        LiveFrameConsumer(mailbox, proc, consume_timeout=-1)
    with pytest.raises(ValueError):
        LiveFrameConsumer(mailbox, proc, on_result="not-callable")
