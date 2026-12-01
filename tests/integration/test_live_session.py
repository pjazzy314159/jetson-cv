"""Integration tests for LiveSession composition and the CSI adapter.

Host-only: fake frame sources, fake OpenCV capture, and synthetic frames.
No GStreamer pipeline, camera, Jetson, or external services. Synchronization
uses bounded timeouts.
"""

import ast
import io
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from jetson_cv.runtime import classifier_binding, image_replay
from jetson_cv.runtime.events import validate_event, validate_event_sequence
from jetson_cv.runtime.csi import CsiCameraFrameSource
from jetson_cv.runtime.frame_source import Frame, FrameReadError, FrameSourceError
from jetson_cv.runtime.live_session import LiveSession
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


def _make_frame(index, left_val, right_val):
    return Frame(
        index=index,
        capture_timestamp=1000.0 + index * 0.033,
        image=_make_img(left_val, right_val),
    )


def _identity(stride=1):
    from jetson_cv.runtime.image_replay import MeanIntensityTestClassifier

    roi_cfg = _two_slot_roi()
    clf = MeanIntensityTestClassifier(127.5)
    desc = classifier_binding.derive_classifier_descriptor(
        clf, classifier_binding.CLASSIFIER_TEST_DOUBLE
    )
    ident = image_replay.compute_run_identity(
        ["0" * 64], roi_cfg, stride, 12.0, 8, classifier_descriptor=desc
    )
    return roi_cfg, clf, ident


def _make_session(source, stride=1, events=None, on_result=None,
                  join_timeout=5.0, **overrides):
    roi_cfg, clf, ident = _identity(stride=stride)
    if events is None:
        events = []
    kwargs = dict(
        roi_config=roi_cfg,
        classifier=clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"],
        run_fingerprint=ident["run_fingerprint"],
        stride=stride,
        event_sink=events.append,
        on_result=on_result,
        join_timeout=join_timeout,
    )
    kwargs.update(overrides)
    return LiveSession(source, **kwargs)


def wait_until(predicate, timeout=3.0, interval=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class ScriptedSource(object):
    """Counting fake source with scripted reads and optional blocking."""

    def __init__(self, images, fail_at=None, error_cls=FrameReadError,
                 raise_at=None, raise_error=RuntimeError, none_at=None,
                 gate=None, gate_after=None, close_raises=False):
        self._images = list(images)
        self._fail_at = fail_at
        self._error_cls = error_cls
        self._raise_at = raise_at
        self._raise_error = raise_error
        self._none_at = none_at
        self._gate = gate
        self._gate_after = gate_after
        self._close_raises = close_raises
        self.opens = 0
        self.closes = 0
        self.reads = 0

    def open(self):
        self.opens += 1

    def read(self):
        index = self.reads
        self.reads += 1
        if self._gate is not None and self._gate_after is not None \
                and index >= self._gate_after:
            assert self._gate.wait(timeout=5.0), "test gate never opened"
            # Re-arm: each gated read waits for the next callback signal,
            # keeping producer/consumer in deterministic lockstep.
            self._gate.clear()
        if self._raise_at is not None and index >= self._raise_at:
            raise self._raise_error("unexpected producer failure at %d" % index)
        if self._fail_at is not None and index >= self._fail_at:
            raise self._error_cls("simulated read failure at %d" % index)
        if self._none_at is not None and index >= self._none_at:
            return None
        if index >= len(self._images):
            return None
        return Frame(index, self._images[index], 1000.0 + index * 0.033)

    def close(self):
        self.closes += 1
        if self._close_raises:
            raise RuntimeError("close exploded")


class OpenFailSource(ScriptedSource):
    def open(self):
        self.opens += 1
        raise RuntimeError("cannot open camera")


class SnapshotFailWorker(object):
    """Wraps a worker; snapshot() always raises."""

    def __init__(self, worker):
        self._worker = worker
        self.snapshot_calls = 0

    @property
    def source(self):
        return self._worker.source

    @property
    def cleanup_error(self):
        return self._worker.cleanup_error

    @property
    def mailbox(self):
        return self._worker.mailbox

    def start(self):
        return self._worker.start()

    def request_stop(self):
        return self._worker.request_stop()

    def stop(self, timeout=None):
        return self._worker.stop(timeout)

    def join(self, timeout=None):
        return self._worker.join(timeout)

    def snapshot(self):
        self.snapshot_calls += 1
        raise RuntimeError("snapshot exploded")


# ------------------------------------------------------- successful lifecycle


def test_session_full_lifecycle_lockstep():
    gate = threading.Event()
    gate.set()
    images = [_make_img(200, 10), _make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    seen = []
    delivered = []

    def on_result(result):
        seen.append(result.frame_index)
        gate.set()

    session = _make_session(source, events=delivered, on_result=on_result)
    report = session.run()

    assert source.opens == 1, "source opens exactly once"
    assert source.closes == 1, "source closes exactly once"
    assert report["status"] == "producer_failed"
    assert "end_of_stream" in (report["producer_error"] or "")
    assert report["frames_consumed"] == 3
    assert seen == [0, 1, 2] and seen == sorted(seen)
    assert report["mailbox_overwritten"] == 0
    assert report["observations_due"] == 3 * 2
    assert session.processor.cadence_stats()["failed_reads"] == 0
    assert report["worker_frames_read"] == 3
    assert report["worker_frames_published"] == 3
    assert report["shutdown_ok"] is True
    assert session.worker.running is False
    assert session.mailbox.closed is True
    # Bounded live memory: nothing retained, everything delivered once.
    assert session.processor.events() == []
    assert report["events_emitted"] == len(delivered) > 0
    assert report["events_delivered"] == report["events_emitted"]
    for event in delivered:
        validate_event(event)
    validate_event_sequence(delivered)
    indices = [event["event_index"] for event in delivered]
    assert indices == list(range(len(delivered)))
    assert session.summary() == report, "summary is stable without re-snapshot"


def test_session_summary_agrees_with_components():
    gate = threading.Event()
    gate.set()
    images = [_make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    delivered = []

    def on_result(_result):
        gate.set()

    session = _make_session(source, events=delivered, on_result=on_result)
    report = session.run()

    assert report["events_delivered"] == report["events_emitted"]
    assert report["mailbox_overwritten"] == session.mailbox.overwritten
    assert report["mailbox_closed"] == session.mailbox.closed
    counters = session.processor.observation_counters()
    assert report["observations_due"] == counters["observations_due"]
    assert report["classifier_invocations"] == counters["classifier_invocations"]
    assert report["events_emitted"] == session.processor.events_emitted
    snap = session.worker.snapshot()
    assert report["worker_frames_read"] == snap["frames_read"]
    assert report["worker_last_error"] == snap["last_error"]
    assert report["join_timed_out"] is False
    assert report["source_closed_by_session"] is False


def test_session_replay_parity_with_direct_processor():
    gate = threading.Event()
    gate.set()
    pairs = [(200, 10), (200, 10), (10, 240), (10, 240)]
    images = [_make_img(left, right) for left, right in pairs]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    results = []

    def on_result(result):
        results.append(result)
        gate.set()

    delivered = []
    session = _make_session(source, events=delivered, on_result=on_result)
    report = session.run()
    assert report["mailbox_overwritten"] == 0

    roi_cfg, clf, ident = _identity()
    direct = FrameProcessor(
        roi_cfg, clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"], run_fingerprint=ident["run_fingerprint"],
        stride=1, event_sink=lambda _e: None, retain_events=False,
    )
    # Identical frames through the shared core directly.
    frames = []
    for index, (left, right) in enumerate(pairs):
        frames.append(_make_frame(index, left, right))
    direct_results = []
    for frame in frames:
        from jetson_cv.runtime.live_consumer import (
            make_live_image_id, make_live_image_ref)
        direct_results.append(direct.process_frame(
            frame, image_id=make_live_image_id(frame),
            image_ref=make_live_image_ref(frame)))
    assert [r.frame_index for r in results] == \
        [r.frame_index for r in direct_results]
    for live_res, direct_res in zip(results, direct_results):
        assert [o["slot_id"] for o in live_res.observations] == \
            [o["slot_id"] for o in direct_res.observations]
        assert [o.get("prediction") for o in live_res.observations] == \
            [o.get("prediction") for o in direct_res.observations]
        assert [o.get("reason") for o in live_res.observations] == \
            [o.get("reason") for o in direct_res.observations]
    assert session.processor.slot_states() == direct.slot_states()
    assert session.processor.events_emitted == direct.events_emitted
    assert session.processor.observation_counters() == \
        direct.observation_counters()
    assert session.processor.classifier_invocations == \
        direct.classifier_invocations


# ------------------------------------------------------------- stop and drain


def test_session_stop_before_first_frame():
    images = [_make_img(200, 10)]
    source = ScriptedSource(images)
    session = _make_session(source, events=[])
    session.request_stop()
    report = session.run()
    assert report["status"] == "interrupted"
    assert report["frames_consumed"] == 0
    assert report["shutdown_ok"] is True
    assert session.worker.running is False
    assert source.closes == 1


def test_session_stop_during_processing():
    gate = threading.Event()
    gate.set()
    images = [_make_img(200, 10) for _ in range(6)]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    seen = []
    session_holder = {}

    def on_result(result):
        seen.append(result.frame_index)
        gate.set()
        if len(seen) == 2:
            session_holder["session"].request_stop()

    session = _make_session(source, events=[], on_result=on_result)
    session_holder["session"] = session
    report = session.run()
    assert report["status"] == "interrupted"
    assert report["frames_consumed"] == 2
    assert seen == [0, 1], "no duplicate frame processing"
    assert session.worker.running is False
    assert source.closes == 1


def test_session_stop_during_blocked_acquisition():
    gate = threading.Event()
    source = ScriptedSource([_make_img(200, 10)], gate=gate, gate_after=0)
    session = _make_session(source, events=[])

    def stop_and_release():
        session.request_stop()
        gate.set()

    timer = threading.Timer(0.05, stop_and_release)
    timer.start()
    try:
        report = session.run()
    finally:
        timer.join()
        gate.set()
    # Interruption wins over the racing end-of-stream producer failure.
    assert report["status"] == "interrupted"
    assert session.worker.running is False
    assert source.closes == 1


def test_session_pending_frame_drains_on_worker_close():
    gate = threading.Event()
    gate.set()
    images = [_make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    seen = []

    def on_result(result):
        seen.append(result.frame_index)
        gate.set()

    session = _make_session(source, events=[], on_result=on_result)
    report = session.run()
    assert report["frames_consumed"] == 2
    assert seen == [0, 1]
    assert report["status"] == "producer_failed"
    assert "end_of_stream" in (report["producer_error"] or "")
    assert session.mailbox.closed is True


def test_session_no_duplicate_frames_under_overwrite():
    images = [_make_img(value, value) for value in (10, 40, 80, 120, 160)]
    source = ScriptedSource(images)
    seen = []
    session = _make_session(
        source, events=[], on_result=lambda r: seen.append(r.frame_index))
    report = session.run()
    assert len(seen) == len(set(seen))
    assert seen == sorted(seen)
    assert report["frames_consumed"] == \
        report["frames_processed"] + report["frames_failed"]


# ------------------------------------------------------------------ failures


def test_session_source_open_failure():
    source = OpenFailSource([_make_img(200, 10)])
    session = _make_session(source, events=[])
    with pytest.raises(RuntimeError, match="cannot open camera"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["stage"] == "start"
    assert "cannot open camera" in (report["last_error"] or "")
    assert report["worker_started"] is False
    assert report["producer_error"] is None
    assert source.closes == 1, "session closes the source it opened"
    assert report["source_closed_by_session"] is True
    assert report["source_close_error"] is None
    assert report["shutdown_ok"] is True
    with pytest.raises(RuntimeError):
        session.run()


def test_session_open_failure_plus_close_failure():
    source = OpenFailSource([_make_img(200, 10)])
    source._close_raises = True
    session = _make_session(source, events=[])
    with pytest.raises(RuntimeError, match="cannot open camera"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert "cannot open camera" in (report["last_error"] or "")
    assert "close exploded" in (report["source_close_error"] or "")
    assert any("close exploded" in item
               for item in report["cleanup_errors"])
    assert report["shutdown_ok"] is False


def test_session_source_read_failure():
    images = [_make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images, fail_at=1)
    session = _make_session(source, events=[])
    report = session.run()
    assert report["status"] == "producer_failed"
    assert (report["producer_error"] or "").startswith("read:")
    assert report["worker_read_failures"] == 1
    assert report["shutdown_ok"] is True
    assert report["worker_frames_read"] == 1
    assert report["worker_frames_published"] == 1
    assert report["frames_consumed"] == 1
    assert source.closes == 1
    assert session.worker.running is False


def test_session_producer_exception():
    images = [_make_img(200, 10)]
    source = ScriptedSource(images, raise_at=0)
    session = _make_session(source, events=[])
    report = session.run()
    assert report["status"] == "producer_failed"
    assert (report["producer_error"] or "").startswith("unexpected:")
    assert "unexpected producer failure" in (report["producer_error"] or "")
    assert report["shutdown_ok"] is True
    assert report["frames_consumed"] == 0
    assert source.closes == 1


def test_session_processor_exception_is_terminal():
    images = [_make_img(200, 10), np.zeros((25, 50, 3), dtype=np.uint8)]
    source = ScriptedSource(images)
    session = _make_session(source, events=[])
    with pytest.raises(Exception, match="does not match ROI reference"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["stage"] == "consume"
    assert report["frames_failed"] >= 1
    assert report["shutdown_ok"] is True
    assert report["worker_running"] is False
    assert report["frames_consumed"] >= 1
    assert session.worker.running is False
    assert source.closes == 1
    with pytest.raises(RuntimeError, match="cannot continue"):
        session.consumer.run()


def test_session_event_sink_exception_is_terminal():
    images = [_make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images)
    calls = []

    def flaky_sink(event):
        calls.append(event["event_index"])
        if len(calls) >= 2:
            raise RuntimeError("sink exploded")

    session = _make_session(source, event_sink=flaky_sink)
    with pytest.raises(RuntimeError, match="sink exploded"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["events_emitted"] == 1, \
        "only successful sink calls count as emitted"
    assert len(calls) == 2
    assert session.processor.events() == []
    assert report["shutdown_ok"] is True
    assert report["worker_running"] is False
    assert source.closes == 1


def test_session_callback_exception_is_terminal():
    images = [_make_img(200, 10)]

    def bad_callback(_result):
        raise ValueError("callback exploded")

    source = ScriptedSource(images)
    session = _make_session(source, events=[], on_result=bad_callback)
    with pytest.raises(ValueError, match="callback exploded"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["callback_errors"] == 1
    assert report["frames_processed"] == 1


@pytest.mark.parametrize("close_raises", [False, True])
def test_session_snapshot_exception_is_terminal(close_raises):
    images = [_make_img(200, 10)]
    source = ScriptedSource(images, close_raises=close_raises)
    roi_cfg, clf, ident = _identity()
    delivered = []
    from jetson_cv.runtime.live import AcquisitionWorker
    from jetson_cv.runtime.mailbox import LatestFrameMailbox

    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox)
    wrapped_worker = SnapshotFailWorker(worker)
    session = LiveSession(
        source, roi_config=roi_cfg, classifier=clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"], run_fingerprint=ident["run_fingerprint"],
        event_sink=delivered.append, worker=wrapped_worker,
        mailbox=mailbox,
    )
    with pytest.raises(RuntimeError, match="snapshot exploded"):
        session.run()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["stage"] == "snapshot"
    assert "snapshot exploded" in (report["last_error"] or "")
    assert report["frames_consumed"] == 1
    assert report["shutdown_ok"] is (not close_raises)
    assert bool(report["worker_cleanup_error"]) is close_raises
    assert session.summary() == report
    assert wrapped_worker.snapshot_calls == 1
    worker.join(timeout=2.0)


def test_session_close_failure_worker_path():
    images = [_make_img(200, 10)]
    source = ScriptedSource(images, close_raises=True)
    session = _make_session(source, events=[])
    report = session.run()
    assert report["status"] == "producer_failed"
    assert (report["worker_last_error"] or "").startswith("end_of_stream:")
    assert report["producer_error"] == report["worker_last_error"]
    assert report["shutdown_ok"] is False
    assert "source_close" in (report["worker_cleanup_error"] or "")
    assert "close exploded" in (report["producer_error"] or "") or \
        "close exploded" in (report["worker_cleanup_error"] or "")
    assert source.closes == 1
    assert session.mailbox.closed is True


def test_session_join_timeout_is_truthful():
    blocker = threading.Event()
    images = [_make_img(200, 10)]
    source = ScriptedSource(images, gate=blocker, gate_after=0)
    session = _make_session(source, events=[], join_timeout=0.05)
    errors = []

    def target():
        try:
            session.run()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    try:
        assert wait_until(lambda: source.reads >= 1), \
            "worker must block inside read"
        session.request_stop()
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "run() must return after join timeout"
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "did not stop" in str(errors[0])
    finally:
        blocker.set()
    report = session.summary()
    assert report["status"] == "failed"
    assert report["stage"] == "shutdown"
    assert report["join_timed_out"] is True
    assert report["worker_running"] is True
    assert report["shutdown_ok"] is False
    assert wait_until(lambda: session.worker.running is False)
    assert source.closes == 1


# ------------------------------------------------- parity and architecture


def _drain_direct(frames, stride=1):
    roi_cfg, clf, ident = _identity(stride=stride)
    direct = FrameProcessor(
        roi_cfg, clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"], run_fingerprint=ident["run_fingerprint"],
        stride=stride,
    )
    from jetson_cv.runtime.live_consumer import (
        make_live_image_id, make_live_image_ref)
    out = []
    for frame in frames:
        out.append(direct.process_frame(
            frame, image_id=make_live_image_id(frame),
            image_ref=make_live_image_ref(frame)))
    return direct, out


def test_session_parity_excludes_overwritten_tail():
    gate = threading.Event()
    gate.set()
    pairs = [(200, 10), (200, 10), (10, 240)]
    images = [_make_img(left, right) for left, right in pairs]
    source = ScriptedSource(images, gate=gate, gate_after=1)
    gate.clear()
    results = []

    def on_result(result):
        results.append(result)
        gate.set()

    delivered = []
    session = _make_session(source, events=delivered, on_result=on_result)
    report = session.run()
    assert report["mailbox_overwritten"] == 0

    frames = [_make_frame(index, left, right)
              for index, (left, right) in enumerate(pairs)]
    direct, direct_results = _drain_direct(frames)
    assert [r.frame_index for r in results] == [0, 1, 2]
    for live_res, direct_res in zip(results, direct_results):
        assert live_res.failed == direct_res.failed
        assert [o.get("prediction") for o in live_res.observations] == \
            [o.get("prediction") for o in direct_res.observations]
    assert session.processor.slot_states() == direct.slot_states()
    assert session.processor.events_emitted == direct.events_emitted
    assert [e["event_id"] for e in delivered] == \
        [e["event_id"] for e in direct.events()]


def test_session_overwrite_tail_matches_replay_subsequence():
    # Fast producer: only the newest frame survives; the session must process
    # exactly the surviving subsequence with source-index cadence.
    images = [_make_img(200, 10), _make_img(200, 10), _make_img(10, 240)]
    source = ScriptedSource(images)
    seen = []
    session = _make_session(
        source, events=[], on_result=lambda r: seen.append(r.frame_index))
    report = session.run()
    assert report["frames_consumed"] == 1
    assert seen == [2], "only the latest frame survives the mailbox"
    assert report["mailbox_overwritten"] == 2
    frames = [_make_frame(index, 200 if index < 2 else 10,
                           10 if index < 2 else 240) for index in range(3)]
    direct, direct_results = _drain_direct(frames)
    survivor = direct_results[2]
    assert session.processor.slot_states()["s2"] == \
        direct.slot_states()["s2"]
    assert survivor.frame_index == 2
    assert report["observations_due"] == survivor.observations_due


def test_session_import_boundaries_and_py36():
    code = (
        "import sys; "
        "import jetson_cv.runtime.live_session as ls; "
        "heavy=[m for m in ('torch','torchvision','tensorrt','cv2','gi','gst','pycuda','cv2.gapi') if m in sys.modules]; "
        "assert not heavy, heavy; "
        "assert hasattr(ls, 'LiveSession'); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "OK" in proc.stdout

    here = os.path.abspath(os.path.dirname(__file__))
    checker_path = os.path.join(
        here, "..", "..", "reports", "consolidation", "check_py36_syntax.py")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_py36_syntax", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    runtime_dir = os.path.join(here, "..", "..", "src", "jetson_cv", "runtime")
    problems = checker.check_file(os.path.join(runtime_dir, "live_session.py"))
    assert problems == [], problems
    names = set(path.name for path in checker.runtime_sources())
    assert "live_session.py" in names


def test_session_validates_composition():
    roi_cfg, clf, ident = _identity()
    images = [_make_img(200, 10)]
    base = dict(
        roi_config=roi_cfg, classifier=clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"], run_fingerprint=ident["run_fingerprint"],
        event_sink=lambda _e: None,
    )
    with pytest.raises(ValueError):
        LiveSession(None, **base)
    with pytest.raises(ValueError):
        LiveSession(object(), **base)
    with pytest.raises(ValueError):
        LiveSession(ScriptedSource(images))
    with pytest.raises(ValueError):
        LiveSession(ScriptedSource(images), join_timeout=-1)
    with pytest.raises(ValueError):
        LiveSession(ScriptedSource(images), join_timeout=True)
    proc = _make_processor_for(roi_cfg, clf, ident,
                               retain_events=False, event_sink=lambda _e: None)
    with pytest.raises(ValueError, match="already built"):
        LiveSession(ScriptedSource(images), processor=proc,
                    event_sink=lambda _e: None)
    with pytest.raises(ValueError, match="already built"):
        LiveSession(ScriptedSource(images), processor=proc,
                    roi_config=roi_cfg)
    other_mailbox = LatestFrameMailbox()
    from jetson_cv.runtime.live import AcquisitionWorker
    with pytest.raises(ValueError, match="share the session mailbox"):
        LiveSession(ScriptedSource(images), processor=proc,
                    worker=AcquisitionWorker(
                        ScriptedSource(images), other_mailbox))
    from jetson_cv.runtime.live_consumer import LiveFrameConsumer
    with pytest.raises(ValueError, match="share the session mailbox"):
        LiveSession(ScriptedSource(images), processor=proc,
                    consumer=LiveFrameConsumer(other_mailbox, proc))
    with pytest.raises(ValueError, match="share the session processor"):
        shared_mailbox = LatestFrameMailbox()
        LiveSession(ScriptedSource(images), processor=proc,
                    mailbox=shared_mailbox,
                    consumer=LiveFrameConsumer(
                        shared_mailbox, _make_processor_for(
                            roi_cfg, clf, ident)))
    session = LiveSession(ScriptedSource(images), **base)
    session.run(max_frames=0)
    with pytest.raises(RuntimeError, match="single-use"):
        session.run()
    failing = LiveSession(OpenFailSource(images), **base)
    with pytest.raises(RuntimeError, match="cannot open"):
        failing.run()
    with pytest.raises(RuntimeError, match="cannot run after a failure"):
        failing.run()


def _make_processor_for(roi_cfg, clf, ident, **event_options):
    return FrameProcessor(
        roi_cfg, clf,
        classifier_kind=classifier_binding.CLASSIFIER_TEST_DOUBLE,
        run_id=ident["run_id"], run_fingerprint=ident["run_fingerprint"],
        **event_options
    )


def test_session_rejects_default_processor_retention_before_start():
    source = ScriptedSource([])
    processor = _make_processor_for(*_identity(), event_sink=lambda _e: None)
    assert processor.retains_events is True
    assert processor.has_event_sink is True
    with pytest.raises(ValueError, match="retains_events=False"):
        LiveSession(source, processor=processor)
    assert (source.opens, source.closes) == (0, 0)


@pytest.mark.parametrize("capabilities, expected", [
    ({}, "retains_events=False"),
    ({"retains_events": False}, "has_event_sink=True"),
    ({"retains_events": False, "has_event_sink": False}, "has_event_sink=True"),
])
def test_session_rejects_unverified_processor(capabilities, expected):
    class DuckProcessor(object):
        events_emitted = 0

        def process_frame(self, frame):
            pytest.fail("construction must not process frames")

        def observation_counters(self):
            return {}

    processor = DuckProcessor()
    for name, value in capabilities.items():
        setattr(processor, name, value)
    source = ScriptedSource([])
    with pytest.raises(ValueError, match=expected):
        LiveSession(source, processor=processor)
    assert (source.opens, source.closes) == (0, 0)


def test_session_accepts_bounded_processor_and_matching_worker():
    from jetson_cv.runtime.live import AcquisitionWorker

    gate = threading.Event()
    source = ScriptedSource([_make_img(200, 10), _make_img(10, 240)],
                            gate=gate, gate_after=1)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox)
    delivered = []
    processor = _make_processor_for(*_identity(), retain_events=False,
                                    event_sink=delivered.append)
    session = LiveSession(source, processor=processor, worker=worker,
                          mailbox=mailbox, on_result=lambda _r: gate.set())
    assert session.worker is worker
    assert session.processor is processor
    assert session.summary()["events_delivered"] is None
    report = session.run()
    assert report["frames_processed"] == 2
    assert processor.events() == []
    assert report["events_delivered"] is None
    assert report["events_emitted"] == len(delivered) > 1
    assert [event["event_index"] for event in delivered] == list(range(len(delivered)))
    validate_event_sequence(delivered)
    assert (source.opens, source.closes) == (1, 1)


def test_session_rejects_worker_with_different_source_before_start():
    from jetson_cv.runtime.live import AcquisitionWorker

    source = ScriptedSource([])
    other_source = ScriptedSource([])
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(other_source, mailbox)
    processor = _make_processor_for(*_identity(), retain_events=False,
                                    event_sink=lambda _e: None)
    with pytest.raises(ValueError, match="share the session source"):
        LiveSession(source, processor=processor, worker=worker, mailbox=mailbox)
    assert (source.opens, source.closes, other_source.opens, other_source.closes) == (0, 0, 0, 0)


def test_session_requires_callable_open():
    source = ScriptedSource([])
    source.open = None
    with pytest.raises(ValueError, match=r"provide open\(\)"):
        LiveSession(source)
    assert (source.opens, source.closes) == (0, 0)


class FakeOpenCVCsiCapture:
    """SYNTHETIC_TEST_FIXTURE with one consumer acknowledgement per read."""

    def __init__(self, images=(), open_result=True):
        self.images = iter(images)
        self.open_result = open_result
        self.next_read = threading.Semaphore(1)
        self.read_calls = 0
        self.release_calls = 0
        self.read_threads = []

    def isOpened(self):
        if isinstance(self.open_result, BaseException):
            raise self.open_result
        return self.open_result

    def read(self):
        assert self.next_read.acquire(timeout=5), "consumer did not acknowledge"
        self.read_calls += 1
        self.read_threads.append(threading.get_ident())
        image = next(self.images, None)
        return image is not None, image

    def release(self):
        self.release_calls += 1


def _fake_csi_source(monkeypatch, capture):
    import cv2

    calls = []
    backend = cv2.CAP_GSTREAMER

    def video_capture(*args):
        calls.append((args, threading.get_ident()))
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", video_capture)
    clock = iter((1.0, 1.25, 1.75))
    source = CsiCameraFrameSource(
        sensor_id=2, capture_width=640, capture_height=480,
        display_width=200, display_height=100, framerate=15,
        flip_method=3, clock=lambda: next(clock),
    )
    assert not calls and not source.is_open
    expected_pipeline = (
        "nvarguscamerasrc sensor-id=2 ! "
        "video/x-raw(memory:NVMM), width=640, height=480, framerate=15/1 ! "
        "nvvidconv flip-method=3 ! "
        "video/x-raw, width=200, height=100, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )
    return source, calls, (expected_pipeline, backend)


def test_csi_session_delivers_ordered_frames_events_and_read_failure(monkeypatch):
    class ObservedMailbox(LatestFrameMailbox):
        def __init__(self):
            super().__init__()
            self.observed_frames = []

        def publish(self, frame):
            self.observed_frames.append(frame)
            return super().publish(frame)

    images = [_make_img(200, 10), _make_img(10, 240), _make_img(200, 10)]
    images[0][0, 0] = (1, 2, 3)
    capture = FakeOpenCVCsiCapture(images)
    source, calls, expected = _fake_csi_source(monkeypatch, capture)
    results, events = [], []
    mailbox = ObservedMailbox()
    caller_thread = threading.get_ident()

    def acknowledge(result):
        assert threading.get_ident() == caller_thread
        results.append(result.frame_index)
        capture.next_read.release()

    session = _make_session(source, events=events, on_result=acknowledge,
                            mailbox=mailbox)
    assert not calls
    report = session.run()
    assert calls == [(expected, caller_thread)]
    assert len(set(capture.read_threads)) == 1
    assert capture.read_threads[0] != caller_thread
    assert results == [0, 1, 2]
    assert [frame.index for frame in mailbox.observed_frames] == results
    assert [frame.capture_timestamp for frame in mailbox.observed_frames] == [1, 1.25, 1.75]
    for frame, image in zip(mailbox.observed_frames, images):
        assert frame.source_timestamp is None
        assert frame.width == 200 and frame.height == 100
        assert frame.image.dtype == np.uint8
        np.testing.assert_array_equal(frame.image, image)
    assert report["status"] == "producer_failed"
    assert report["producer_error"].startswith("read:")
    assert report["worker_read_failures"] == 1
    assert report["worker_frames_published"] == report["frames_processed"] == 3
    assert report["mailbox_overwritten"] == 0
    assert report["events_delivered"] == report["events_emitted"] == len(events) > 1
    assert [event["event_index"] for event in events] == list(range(len(events)))
    validate_event_sequence(events)
    assert session.processor.events() == []
    assert session.summary() == report
    assert report["shutdown_ok"] is True
    source.close()
    assert capture.read_calls == 4 and capture.release_calls == 1


@pytest.mark.parametrize("open_result,error", [
    (False, FrameSourceError),
    (RuntimeError("probe failed"), FrameSourceError),
    (KeyboardInterrupt(), KeyboardInterrupt),
])
def test_csi_session_cleans_up_partial_open(monkeypatch, open_result, error):
    capture = FakeOpenCVCsiCapture(open_result=open_result)
    source, calls, expected = _fake_csi_source(monkeypatch, capture)
    session = _make_session(source)
    with pytest.raises(error) as failure:
        session.run()
    if isinstance(open_result, RuntimeError):
        assert failure.value.__cause__ is open_result
    if isinstance(open_result, KeyboardInterrupt):
        assert failure.value is open_result
    assert calls == [(expected, threading.get_ident())]
    assert capture.read_calls == 0 and capture.release_calls == 1
    assert source.is_closed
    report = session.summary()
    assert (report["status"], report["stage"]) == ("failed", "start")
    assert report["worker_started"] is False
    assert report["shutdown_ok"] is True
    source.close()
    assert capture.release_calls == 1


def test_csi_session_reports_start_and_release_errors_separately(monkeypatch):
    primary = RuntimeError("state probe failed")
    cleanup = RuntimeError("release failed")
    capture = FakeOpenCVCsiCapture(open_result=primary)

    def release():
        capture.release_calls += 1
        raise cleanup

    monkeypatch.setattr(capture, "release", release)
    source, _, _ = _fake_csi_source(monkeypatch, capture)
    session = _make_session(source)
    with pytest.raises(FrameSourceError, match="state probe failed") as result:
        session.run()
    assert result.value.__cause__ is primary
    assert result.value.cleanup_error is cleanup
    report = session.summary()
    assert (report["status"], report["stage"]) == ("failed", "start")
    assert "state probe failed" in report["last_error"]
    assert "release failed" in report["source_close_error"]
    assert report["shutdown_ok"] is False
    source.close()
    assert source.is_closed and capture.release_calls == 1


def test_csi_session_wraps_capture_construction_failure(monkeypatch):
    source, _, expected = _fake_csi_source(monkeypatch, None)
    calls = []
    original = RuntimeError("backend constructor failed")

    def create(*args):
        calls.append(args)
        raise original

    monkeypatch.setattr(sys.modules["cv2"], "VideoCapture", create)
    session = _make_session(source)
    with pytest.raises(FrameSourceError, match="could not create CSI capture") as failure:
        session.run()
    assert failure.value.__cause__ is original
    assert calls == [expected]
    assert source.is_closed and session.summary()["shutdown_ok"] is True


@pytest.mark.parametrize("image", [
    np.empty((0, 200, 3), dtype=np.uint8),
    np.zeros((100, 200), dtype=np.uint8),
    np.zeros((100, 200, 3), dtype=np.float32),
])
def test_csi_session_rejects_invalid_frames_before_mailbox(monkeypatch, image):
    capture = FakeOpenCVCsiCapture([image])
    source, _, _ = _fake_csi_source(monkeypatch, capture)
    report = _make_session(source).run()
    assert report["status"] == "producer_failed"
    assert "decoded CSI frame index 0 is invalid" in report["producer_error"]
    assert report["worker_read_failures"] == 1
    assert report["worker_frames_read"] == report["worker_frames_published"] == 0
    assert report["frames_consumed"] == report["events_delivered"] == 0
    assert report["shutdown_ok"] is True and capture.release_calls == 1


def test_csi_session_stops_after_first_frame(monkeypatch):
    capture = FakeOpenCVCsiCapture([_make_img(200, 10)])
    source, _, _ = _fake_csi_source(monkeypatch, capture)

    def stop_after_frame(_result):
        session.request_stop()
        capture.next_read.release()

    session = _make_session(source, on_result=stop_after_frame, join_timeout=2)
    report = session.run(max_frames=2)
    assert report["status"] == "interrupted"
    assert report["frames_processed"] == 1
    assert report["worker_running"] is False
    assert report["shutdown_ok"] is True and not report["join_timed_out"]
    assert capture.release_calls == 1


def test_csi_import_and_construction_start_no_capture_or_thread():
    code = """
import sys
import threading

def forbidden(*args, **kwargs):
    raise AssertionError("import or construction tried to start a thread")

threading.Thread.start = forbidden
from jetson_cv.runtime.csi import CsiCameraFrameSource
from jetson_cv.runtime.live_session import LiveSession
assert not CsiCameraFrameSource().is_open
assert not set(("cv2", "torch", "tensorrt", "gi", "pycuda")) & set(sys.modules)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
