"""Continuous acquisition worker and CLI tests (Phase 4.7A).

Fake frame sources and injected clocks only: no CSI hardware, no OpenCV, no
thread sleeps longer than a few tens of milliseconds.
"""

import json
import os
import sys
import threading
import time

import numpy as np
import pytest

from jetson_cv.runtime.frame_source import (
    Frame,
    FrameReadError,
    FrameSourceClosedError,
)
from jetson_cv.runtime.live import AcquisitionWorker, WorkerStateError
from jetson_cv.runtime.mailbox import LatestFrameMailbox

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(REPO_ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import csi_live_smoke  # noqa: E402


class FakeSource(object):
    """Scripted frame source: counts opens/closes, can block, fail or wait."""

    def __init__(self, count=5, fail_at=None, block=False,
                 error_cls=FrameReadError, none_at=None, exhaust="wait",
                 exhaust_wait=0.2, raise_at=None, raise_error=RuntimeError):
        self._count = count
        self._fail_at = fail_at
        self._block = block
        self._error_cls = error_cls
        self._none_at = none_at
        self._exhaust = exhaust
        self._exhaust_wait = exhaust_wait
        self._raise_at = raise_at
        self._raise_error = raise_error
        self.reads = 0
        self.opens = 0
        self.closes = 0
        self.release_event = threading.Event()

    def open(self):
        self.opens += 1

    def read(self):
        index = self.reads
        self.reads += 1
        if self._raise_at is not None and index >= self._raise_at:
            raise self._raise_error("unexpected producer failure at %d" % index)
        if self._fail_at is not None and index >= self._fail_at:
            raise self._error_cls("simulated read failure at %d" % index)
        if self._none_at is not None and index == self._none_at:
            return None
        if self._block:
            self.release_event.wait(0.5)
        if self._count is not None and index >= self._count:
            if self._exhaust == "raise":
                raise FrameReadError("end of scripted frames")
            # Model a live camera: block briefly, then report the read as
            # aborted. The worker treats this as shutdown, not a fault.
            self.release_event.wait(self._exhaust_wait)
            raise FrameReadError("read released at shutdown")
        image = np.full((3, 4, 3), index % 256, dtype=np.uint8)
        return Frame(index, image, 1000.0 + index * 0.1)

    def close(self):
        self.closes += 1
        self.release_event.set()


def wait_until(predicate, timeout=3.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


# ------------------------------------------------------------------ worker


def test_start_opens_source_exactly_once_and_reads_sequential_frames():
    source = FakeSource(count=6)
    worker = AcquisitionWorker(source)
    worker.start()
    assert source.opens == 1
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 6)
    worker.request_stop()
    source.release_event.set()
    assert worker.stop(timeout=3.0) is True
    assert source.closes == 1

    indices = []
    while True:
        frame = worker.mailbox.consume(0)
        if frame is None:
            break
        indices.append(frame.index)
    assert indices == sorted(indices)


def test_stop_releases_source_and_reports_stopped_state():
    source = FakeSource(count=1000, block=False)
    worker = AcquisitionWorker(source)
    worker.start()
    assert worker.running is True
    assert worker.stop(timeout=3.0) is True
    assert worker.running is False
    assert worker.snapshot()["running"] is False
    assert worker.snapshot()["stop_timed_out"] is False
    assert source.closes == 1


def test_read_failure_is_propagated_and_no_stale_frame_is_published():
    source = FakeSource(count=10, fail_at=2)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["read_failures"] == 1)
    assert worker.stop(timeout=2.0) is True

    snapshot = worker.snapshot()
    assert snapshot["frames_read"] == 2
    assert snapshot["read_failures"] == 1
    assert "read:" in snapshot["last_error"]
    # Only the two good frames were ever published; nothing after the failure.
    assert snapshot["frames_published"] == 2
    assert snapshot["last_frame_index"] == 1
    assert source.closes == 1


def test_none_frame_is_treated_as_a_failure_not_an_end():
    source = FakeSource(count=10, none_at=1)
    worker = AcquisitionWorker(source)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["read_failures"] == 1)
    worker.stop(timeout=2.0)
    assert worker.snapshot()["frames_read"] == 1
    assert "end_of_stream" in worker.snapshot()["last_error"]


def test_closed_source_error_stops_the_worker_cleanly():
    source = FakeSource(count=10, fail_at=1, error_cls=FrameSourceClosedError)
    worker = AcquisitionWorker(source)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["read_failures"] == 1)
    worker.stop(timeout=2.0)
    assert "closed_source" in worker.snapshot()["last_error"]


def test_restart_is_rejected_and_source_opens_once():
    source = FakeSource(count=5)
    worker = AcquisitionWorker(source)
    worker.start()
    with pytest.raises(WorkerStateError):
        worker.start()
    worker.stop(timeout=2.0)
    with pytest.raises(WorkerStateError):
        worker.start()
    assert source.opens == 1


def test_open_failure_is_raised_and_worker_never_starts():
    class BrokenSource(FakeSource):
        def open(self):
            raise RuntimeError("cannot open camera")

    source = BrokenSource()
    worker = AcquisitionWorker(source)
    with pytest.raises(RuntimeError):
        worker.start()
    assert worker.running is False
    assert worker.snapshot()["frames_read"] == 0
    with pytest.raises(WorkerStateError):
        worker.start()


def test_stop_timeout_is_reported_honestly():
    source = FakeSource(count=10**6, block=True)
    worker = AcquisitionWorker(source)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 1)
    assert worker.stop(timeout=0.05) is False, "a blocked read cannot be joined"
    snapshot = worker.snapshot()
    assert snapshot["stop_timed_out"] is True
    assert snapshot["running"] is True
    source.release_event.set()
    assert wait_until(lambda: worker.running is False, timeout=3.0)


def test_telemetry_counters_and_interval_stats():
    source = FakeSource(count=4)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 4)
    worker.request_stop()
    source.release_event.set()
    assert worker.stop(timeout=3.0) is True

    snapshot = worker.snapshot()
    assert snapshot["frames_read"] == 4
    assert snapshot["frames_published"] == 4
    assert snapshot["frames_consumed"] == 0
    assert snapshot["buffer_depth"] == 1
    assert snapshot["buffer_max_depth"] == 1
    assert snapshot["frames_overwritten"] == 3
    assert snapshot["read_failures"] == 0, "a shutdown-aborted read is not a fault"
    assert snapshot["last_frame_index"] == 3
    assert snapshot["last_capture_timestamp"] == pytest.approx(1000.3)
    # Intervals come from capture timestamps (0.1 s apart), not from a config.
    assert snapshot["capture_interval_count"] == 3
    assert snapshot["capture_interval_mean"] == pytest.approx(0.1, abs=1e-9)
    assert snapshot["capture_interval_min"] == pytest.approx(0.1, abs=1e-9)
    assert snapshot["capture_interval_max"] == pytest.approx(0.1, abs=1e-9)
    assert snapshot["elapsed_seconds"] is not None
    assert snapshot["elapsed_seconds"] >= 0.0


def test_snapshot_reports_no_invented_values_before_start():
    worker = AcquisitionWorker(FakeSource(count=1))
    snapshot = worker.snapshot()
    assert snapshot["frames_read"] == 0
    assert snapshot["last_frame_index"] is None
    assert snapshot["last_capture_timestamp"] is None
    assert snapshot["capture_interval_mean"] is None
    assert snapshot["elapsed_seconds"] is None
    assert snapshot["running"] is False


def test_worker_requires_a_source_with_read_and_close():
    with pytest.raises(ValueError):
        AcquisitionWorker(None)
    with pytest.raises(ValueError):
        AcquisitionWorker(object())


# ------------------------------------------- mailbox lifecycle on termination


def blocked_consumer(mailbox, timeout=None, hold=3.0):
    """Start a consumer that blocks until the mailbox closes or times out."""
    result = {}
    finished = threading.Event()

    def run():
        result["frame"] = mailbox.consume(timeout)
        finished.set()

    thread = threading.Thread(target=run)
    thread.daemon = True
    thread.start()
    return thread, result, finished


def test_blocked_consumer_wakes_on_normal_stop():
    # block=True makes each read take ~0.5 s, leaving a window where the
    # mailbox is empty and the consumer really blocks.
    source = FakeSource(count=10**6, block=True)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 1)
    while mailbox.consume(0) is not None:
        pass  # drain so the consumer has nothing to take immediately
    thread, result, finished = blocked_consumer(mailbox, None)
    assert not finished.wait(0.05), "consumer should still be blocked"
    worker.request_stop()
    source.release_event.set()
    assert worker.stop(timeout=3.0) is True
    assert finished.wait(2.0), "mailbox must be closed when the worker stops"
    assert thread.is_alive() is False


@pytest.mark.parametrize("kwargs,label", [
    ({"count": 10, "fail_at": 1}, "read_failure"),
    ({"count": 10, "none_at": 1}, "end_of_stream"),
    ({"count": 10, "raise_at": 1}, "unexpected_exception"),
])
def test_blocked_consumer_wakes_on_every_termination_path(kwargs, label):
    source = FakeSource(**kwargs)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    thread, result, finished = blocked_consumer(mailbox, None)
    assert finished.wait(3.0), "consumer must be released by %s" % (label,)
    assert worker.stop(timeout=2.0) is True
    assert mailbox.closed is True
    assert worker.snapshot()["running"] is False


def test_pending_frame_drains_once_after_worker_termination():
    source = FakeSource(count=3)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 3)
    worker.request_stop()
    source.release_event.set()
    assert worker.stop(timeout=3.0) is True
    assert mailbox.closed is True

    drained = []
    while True:
        frame = mailbox.consume(0)
        if frame is None:
            break
        drained.append(frame.index)
    assert len(drained) <= 1, "at most one pending frame survives closure"
    assert mailbox.consume(0) is None


def test_source_cleanup_exception_still_closes_mailbox_and_marks_stopped():
    class ExplodingClose(FakeSource):
        def close(self):
            FakeSource.close(self)
            raise RuntimeError("release failed")

    source = ExplodingClose(count=2)
    mailbox = LatestFrameMailbox()
    worker = AcquisitionWorker(source, mailbox=mailbox)
    worker.start()
    assert wait_until(lambda: worker.snapshot()["frames_read"] >= 2)
    worker.request_stop()
    source.release_event.set()
    worker.join(3.0)
    assert mailbox.closed is True, "mailbox closes even if source.close() raises"
    assert worker.running is False
    assert "release failed" in (worker.snapshot()["cleanup_error"] or "")


# --------------------------------------------------------------------- CLI


def make_args(**overrides):
    args = csi_live_smoke.build_parser().parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_cli_defaults_are_bounded():
    args = csi_live_smoke.build_parser().parse_args([])
    assert args.frames == 300
    assert args.consumer_delay_ms == 0
    assert 0 < args.max_seconds <= 300
    assert args.join_timeout > 0


@pytest.mark.parametrize("overrides", [
    {"frames": 0},
    {"frames": -3},
    {"consumer_delay_ms": -1},
    {"max_seconds": 0},
    {"join_timeout": 0},
])
def test_cli_rejects_invalid_arguments(overrides):
    args = make_args(**overrides)
    with pytest.raises(ValueError):
        csi_live_smoke._validate(args)


def test_cli_runs_bounded_and_reports_structured_telemetry():
    exit_code, report = csi_live_smoke.run_smoke(
        make_args(frames=5), source_factory=lambda args: FakeSource(count=5)
    )
    assert exit_code == 0
    assert report["status"] == "PASS"
    assert report["frames_acquired"] == 5
    assert report["frames_consumed"] >= 1
    assert report["stopped_cleanly"] is True
    assert report["stop_timed_out"] is False
    assert report["error"] is None
    assert report["capture_interval_count"] == 4
    assert report["elapsed_seconds"] >= 0.0
    assert report["buffer_max_depth"] == 1


def test_cli_non_zero_exit_when_source_cannot_open():
    class BrokenSource(FakeSource):
        def open(self):
            raise RuntimeError("camera busy")

    exit_code, report = csi_live_smoke.run_smoke(
        make_args(frames=3), source_factory=lambda args: BrokenSource()
    )
    assert exit_code == 1
    assert report["status"] == "FAIL"
    assert "source_open" in report["error"]
    assert report["frames_acquired"] == 0


def test_cli_non_zero_exit_on_read_failure():
    exit_code, report = csi_live_smoke.run_smoke(
        make_args(frames=5), source_factory=lambda args: FakeSource(count=10, fail_at=2)
    )
    assert exit_code == 1
    assert report["status"] == "FAIL"
    assert report["read_failures"] == 1
    assert report["frames_acquired"] == 2
    assert "acquired 2 of 5" in (report["error"] or "") or "read:" in (report["error"] or "")


def test_cli_slow_consumer_measures_overwrites():
    exit_code, report = csi_live_smoke.run_smoke(
        make_args(frames=20, consumer_delay_ms=5),
        source_factory=lambda args: FakeSource(count=20),
    )
    assert exit_code == 0
    assert report["status"] == "PASS"
    assert report["frames_acquired"] == 20
    assert report["frames_overwritten"] >= 1, "a slow consumer must lose frames"
    assert report["frames_consumed"] + report["frames_overwritten"] + (
        0 if report["buffer_depth"] == 0 else 1
    ) == report["frames_acquired"]


def test_cli_cleans_up_source_on_success():
    source = FakeSource(count=4)
    exit_code, _report = csi_live_smoke.run_smoke(
        make_args(frames=4), source_factory=lambda args: source
    )
    assert exit_code == 0
    assert source.opens == 1
    assert source.closes == 1


def test_cli_main_prints_json(capsys):
    exit_code = csi_live_smoke.main(["--frames", "0"])
    assert exit_code == 2
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["status"] == "NOT_RUN"
