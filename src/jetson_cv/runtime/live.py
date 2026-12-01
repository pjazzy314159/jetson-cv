"""Continuous CSI acquisition worker with bounded frame handoff (Phase 4.7A).

Flow::

    CsiCameraFrameSource -> AcquisitionWorker (producer thread)
                         -> LatestFrameMailbox (capacity 1)
                         -> consumer / runtime loop

Lifecycle
---------
- ``start()`` opens the frame source **once, in the calling thread**, so an
  open failure is reported synchronously, then starts exactly one producer
  thread.
- The producer thread performs blocking ``read()`` calls and publishes each
  decoded frame to the mailbox. It never replays a previous frame.
- A read failure (``FrameReadError``) is recorded, the loop stops, and the
  source is closed in the producer thread — the same thread that reads, so the
  capture is never closed concurrently from another thread. There is **no
  silent reconnect and no automatic retry**.
- ``stop(timeout)`` sets the stop flag and joins the thread with a bounded
  timeout. A blocking camera read cannot be interrupted from another thread, so
  if the join times out the worker reports ``stop_timed_out=True`` and
  ``running=True`` rather than claiming a clean shutdown. The frame source is
  released when the read finally returns and the loop exits.
- A worker is single-use: after ``stop()`` it cannot be restarted; create a new
  worker (and a new frame source) instead.

Telemetry
---------
:meth:`AcquisitionWorker.snapshot` reports deliberately distinct counters:
frames read, frames published, mailbox overwrites, frames consumed, current and
maximum buffer depth, read failures, running state, last frame index, last
capture timestamp, and elapsed runtime. Interval statistics are derived from the
source-assigned monotonic ``capture_timestamp`` values only — never from the
nominal GStreamer framerate.

Python 3.6 compatible; ``threading`` and stdlib only. No OpenCV import here.
"""

import threading
import time

from .frame_source import FrameReadError, FrameSourceClosedError
from .mailbox import LatestFrameMailbox


class WorkerStateError(RuntimeError):
    """Raised for invalid lifecycle transitions (double start, restart, ...)."""


class AcquisitionWorker(object):
    """Read frames continuously and publish them to a latest-frame mailbox."""

    def __init__(self, source, mailbox=None, clock=None, thread_name="csi-acquire"):
        if source is None:
            raise ValueError("a frame source is required")
        for attribute in ("read", "close"):
            if not hasattr(source, attribute):
                raise ValueError("frame source must provide %s()" % (attribute,))
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        self._source = source
        self._mailbox = mailbox if mailbox is not None else LatestFrameMailbox()
        self._clock = time.monotonic if clock is None else clock
        self._thread = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

        self._running = False
        self._ever_started = False
        self._stop_timed_out = False
        self._frames_read = 0
        self._frames_published = 0
        self._read_failures = 0
        self._last_error = None
        self._cleanup_error = None
        self._last_frame_index = None
        self._last_capture_timestamp = None
        self._started_at = None
        self._stopped_at = None
        self._interval_sum = 0.0
        self._interval_count = 0
        self._interval_min = None
        self._interval_max = None
        self._previous_timestamp = None
        self._thread_name = thread_name

    # ------------------------------------------------------------- lifecycle

    @property
    def source(self):
        """The frame source owned by this worker."""
        return self._source

    @property
    def mailbox(self):
        return self._mailbox

    @property
    def running(self):
        with self._state_lock:
            return self._running

    @property
    def cleanup_error(self):
        """Source close error, if any, independently of telemetry snapshots."""
        with self._state_lock:
            return self._cleanup_error

    def start(self):
        """Open the source once and start the producer thread."""
        with self._state_lock:
            if self._ever_started:
                raise WorkerStateError(
                    "worker cannot be restarted; create a new worker and source"
                )
            if self._running:
                raise WorkerStateError("worker is already running")
            self._ever_started = True
        open_source = getattr(self._source, "open", None)
        if open_source is not None:
            try:
                open_source()
            except BaseException:
                with self._state_lock:
                    self._ever_started = True
                raise
        with self._state_lock:
            self._started_at = self._clock()
            self._running = True
        self._thread = threading.Thread(
            target=self._run, name=self._thread_name
        )
        self._thread.daemon = True
        self._thread.start()
        return self

    def request_stop(self):
        """Ask the producer to stop without waiting (non-blocking)."""
        self._stop_event.set()

    def stop(self, timeout=5.0):
        """Signal the producer to stop and join it within ``timeout`` seconds.

        Returns ``True`` only when the thread really finished.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be None or >= 0")
        thread = self._thread
        self.request_stop()
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        with self._state_lock:
            alive = bool(thread is not None and thread.is_alive())
            self._stop_timed_out = alive
            if not alive:
                self._running = False
                if self._stopped_at is None:
                    self._stopped_at = self._clock()
        return not alive

    def join(self, timeout=None):
        """Join the producer thread without signalling stop."""
        if self._thread is not None:
            self._thread.join(timeout)

    # -------------------------------------------------------------- producer

    def _run(self):
        try:
            while not self._stop_event.is_set():
                try:
                    frame = self._source.read()
                except FrameReadError as exc:
                    if self._stop_event.is_set():
                        # A read aborted by our own shutdown is not a camera
                        # fault; record nothing and exit cleanly.
                        break
                    self._record_failure("read", exc)
                    break
                except FrameSourceClosedError as exc:
                    if self._stop_event.is_set():
                        break
                    self._record_failure("closed_source", exc)
                    break
                except BaseException as exc:
                    self._record_failure("unexpected", exc)
                    break
                if frame is None:
                    # A live camera has no end of stream; treat it as a stop.
                    self._record_failure(
                        "end_of_stream", RuntimeError("source returned None")
                    )
                    break
                with self._state_lock:
                    self._frames_read += 1
                    self._last_frame_index = int(frame.index)
                    self._last_capture_timestamp = float(frame.capture_timestamp)
                    self._record_interval(frame.capture_timestamp)
                self._mailbox.publish(frame)
                with self._state_lock:
                    self._frames_published += 1
        finally:
            try:
                try:
                    self._source.close()
                except BaseException as exc:
                    # Never let a cleanup failure escape the thread; record it
                    # so shutdown is still reported honestly.
                    with self._state_lock:
                        self._cleanup_error = "source_close: %s" % (exc,)
            finally:
                # Always release consumers: a blocked consume(None) would
                # otherwise wait forever after a failure or normal shutdown.
                # Closing is idempotent and preserves a pending frame for one
                # final drain.
                try:
                    self._mailbox.close()
                finally:
                    with self._state_lock:
                        self._running = False
                        if self._stopped_at is None:
                            self._stopped_at = self._clock()

    def _record_interval(self, timestamp):
        """Track capture-timestamp deltas; caller holds the state lock."""
        if self._previous_timestamp is not None:
            delta = float(timestamp) - self._previous_timestamp
            if delta >= 0:
                self._interval_sum += delta
                self._interval_count += 1
                if self._interval_min is None or delta < self._interval_min:
                    self._interval_min = delta
                if self._interval_max is None or delta > self._interval_max:
                    self._interval_max = delta
        self._previous_timestamp = float(timestamp)

    def _record_failure(self, stage, exc):
        with self._state_lock:
            self._read_failures += 1
            self._last_error = "%s: %s" % (stage, exc)

    # ------------------------------------------------------------- telemetry

    def snapshot(self):
        """Return a structured telemetry snapshot (no fabricated FPS)."""
        mailbox = self._mailbox.stats()
        with self._state_lock:
            running = self._running
            started = self._started_at
            stopped = self._stopped_at
            end = stopped if stopped is not None else (
                self._clock() if started is not None else None
            )
            elapsed = None if started is None else max(0.0, float(end) - float(started))
            mean_interval = (
                self._interval_sum / self._interval_count
                if self._interval_count
                else None
            )
            return {
                "frames_read": self._frames_read,
                "frames_published": self._frames_published,
                "frames_overwritten": mailbox["overwritten"],
                "frames_consumed": mailbox["consumed"],
                "buffer_depth": mailbox["depth"],
                "buffer_max_depth": mailbox["max_depth"],
                "read_failures": self._read_failures,
                "running": running,
                "stop_timed_out": self._stop_timed_out,
                "last_frame_index": self._last_frame_index,
                "last_capture_timestamp": self._last_capture_timestamp,
                "elapsed_seconds": elapsed,
                "capture_interval_mean": mean_interval,
                "capture_interval_min": self._interval_min,
                "capture_interval_max": self._interval_max,
                "capture_interval_count": self._interval_count,
                "last_error": self._last_error,
                "cleanup_error": self._cleanup_error,
                "mailbox_capacity": mailbox["capacity"],
                "mailbox_closed": mailbox["closed"],
            }
