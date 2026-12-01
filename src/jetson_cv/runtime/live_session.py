"""Host-testable live acquisition session (Phase 4.8C).

Composition::

    source -> AcquisitionWorker (producer thread) -> LatestFrameMailbox (cap 1)
                                                  -> LiveFrameConsumer (calling thread)
                                                  -> FrameProcessor -> event_sink

Ownership
---------
- The caller owns the source object, the ROI configuration, the classifier
  object, the event sink callable, and the result callback. The caller must
  supply a validated ROI configuration; this module never invents one.
- The session owns composition wiring and the coordinated start/stop/cleanup
  sequence. It creates (unless explicitly supplied) the mailbox, the
  processor, the worker, the consumer, and the stop event.
- ``AcquisitionWorker`` owns the producer thread, the single source ``open``
  (in the starting thread), the source ``close`` (in the worker thread), the
  mailbox ``close`` (on every termination path), and acquisition telemetry.
- ``LiveFrameConsumer`` owns only its counters; it borrows the mailbox and
  the processor, runs on the calling thread, and never closes the mailbox.
- ``FrameProcessor`` owns ROI/crop/cadence/B2/classifier/state/event
  delivery. It never sees cameras, threads, or mailboxes.
- ``LatestFrameMailbox`` owns the single pending slot and overwrite
  accounting.

Lifecycle sequence (``run()``)
------------------------------
1. Construct the session (dependencies validated, nothing started).
2. ``start()`` opens the source exactly once (worker ``start()``, caller
   thread) and starts exactly one producer thread. An open failure records
   a ``failed``/``start`` session, closes the source once (the worker never
   took ownership), and re-raises the original error.
3. The consumer loop runs on the calling thread; surviving frames are
   processed in source order (mailbox order); overwrite accounting is
   preserved; overwritten indices are never failed reads.
4. On stop (event, frame limit, or mailbox closure) the session requests
   producer shutdown.
5. The mailbox is closed by the worker per its contract; the session never
   closes it. A pending frame drains once, per the mailbox contract.
6. The worker is joined with a bounded timeout; a timeout is reported
   truthfully (``join_timed_out``, ``failed``/``shutdown``) instead of
   claimed clean.
7. The source is closed exactly once: by the worker when its thread ran, by
   the session only when ``start()`` failed before thread creation (never
   concurrently with a live worker thread).
8. Exactly one worker snapshot is taken and stored; ``summary()`` never
   re-snapshots. The final summary is assembled from the consumer counters,
   the stored snapshot, mailbox stats, and the sink delivery count.

Failure semantics
-----------------
- Source open failure: ``failed``/``start``; source closed once by session.
- Source read failure / producer exception / end of stream: worker records
  ``read:`` / ``unexpected:`` / ``end_of_stream:``; session reports
  ``producer_failed``. ``end_of_stream`` keeps its worker meaning (finite
  sources only; a live camera has no EOF) and is never reinterpreted as
  clean completion. A separate finite-source completion semantic is future
  work, not this phase.
- Processor, event-sink, result-callback, or invalid-frame errors: the
  consumer goes terminal (Phase 4.8B contract); the session shuts down
  (bounded join), reports ``failed``/``consume``, and re-raises the
  original. A cleanup failure is recorded alongside — never over — the
  original error.
- Worker snapshot errors: recorded and re-raised (``failed``/``snapshot``);
  later ``summary()`` calls do not retry the broken snapshot.
- Stop during acquisition/processing: ``interrupted``. Precedence:
  consumer failure > interruption > producer failure.
- Join timeout: ``failed``/``shutdown`` with ``join_timed_out`` set and the
  worker still marked running; the thread is left to finish (never closed
  around).

Event delivery and memory
-------------------------
Live sessions require a configured sink and disabled event retention.
Delivery is synchronous and sequential with no retry. For a session-built
processor, only sink calls that return count toward ``events_delivered``.
For a supplied processor this count is unknown (``None``).
A sink failure is terminal for
the session. A slow synchronous sink back-pressures the consumer thread
and increases mailbox overwrites; the sink is not performance-neutral.

``shutdown_ok`` reports confirmed teardown independently of session status.
A supplied worker can expose ``cleanup_error`` separately from ``snapshot()``
so teardown can still be verified if the snapshot fails.

Python 3.6 compatible; ``threading`` plus the runtime package only. No
module-level camera, OpenCV, torch, TensorRT, GStreamer, or CUDA imports.
Importing this module opens no camera, initializes no CUDA, and loads no
model.
"""

import threading

from .classifier_binding import CLASSIFIER_TEST_DOUBLE
from .frame_source import Frame  # noqa: F401  (re-exported for callers/tests)
from .live import AcquisitionWorker
from .live_consumer import LiveFrameConsumer
from .mailbox import LatestFrameMailbox
from .processor import FrameProcessor


class _CountingSink(object):
    """Count successful sink deliveries; let exceptions propagate."""

    def __init__(self, sink):
        if not callable(sink):
            raise ValueError("event_sink must be callable")
        self._sink = sink
        self.delivered = 0

    def __call__(self, event):
        self._sink(event)
        self.delivered += 1


class _AnyStop(object):
    """Duck-typed stop event that fires when any wrapped event fires."""

    def __init__(self, *events):
        self._events = [event for event in events if event is not None]

    def is_set(self):
        for event in self._events:
            if event.is_set():
                return True
        return False


def _producer_error_text(snapshot):
    """Return worker failure text from a snapshot dict, or None."""
    last_error = snapshot.get("last_error")
    if last_error:
        return str(last_error)
    cleanup_error = snapshot.get("cleanup_error")
    if cleanup_error:
        return str(cleanup_error)
    if snapshot.get("read_failures", 0) or 0:
        return "producer read failures: %r" % (snapshot.get("read_failures"),)
    return None


class LiveSession(object):
    """Compose source -> worker -> mailbox -> consumer -> processor -> sink.

    All dependencies are explicit and injectable. When ``processor`` is
    omitted the session builds one with the supplied ``event_sink`` and
    ``retain_events=False``. A caller-supplied processor must expose
    ``retains_events is False`` and ``has_event_sink is True``.
    A supplied worker must share the session source and mailbox, and a supplied
    consumer must share the session mailbox and processor.
    """

    def __init__(self, source, processor=None, roi_config=None, classifier=None,
                 classifier_kind=CLASSIFIER_TEST_DOUBLE, classifier_descriptor=None,
                 run_id=None, run_fingerprint=None, stride=1, preview_writer=None,
                 event_sink=None, mailbox=None, worker=None, consumer=None,
                 consume_timeout=0.05, on_result=None, join_timeout=5.0):
        if source is None:
            raise ValueError("a frame source is required")
        for attribute in ("open", "read", "close"):
            if not callable(getattr(source, attribute, None)):
                raise ValueError("frame source must provide %s()" % (attribute,))
        if processor is not None:
            build_parts = {
                "roi_config": roi_config,
                "classifier": classifier,
                "classifier_descriptor": classifier_descriptor,
                "run_id": run_id,
                "run_fingerprint": run_fingerprint,
                "preview_writer": preview_writer,
                "event_sink": event_sink,
            }
            if stride != 1:
                build_parts["stride"] = stride
            supplied = sorted(
                name for name, value in build_parts.items() if value is not None
            )
            if supplied:
                raise ValueError(
                    "processor is already built; do not also supply %s"
                    % (", ".join(supplied),)
                )
            for attribute in ("process_frame", "observation_counters",
                              "events_emitted"):
                if not hasattr(processor, attribute):
                    raise ValueError(
                        "processor must provide %s" % (attribute,))
            if getattr(processor, "retains_events", None) is not False:
                raise ValueError("live processor must declare retains_events=False")
            if getattr(processor, "has_event_sink", None) is not True:
                raise ValueError("live processor must declare has_event_sink=True")
        else:
            if roi_config is None:
                raise ValueError(
                    "roi_config is required to build a processor; "
                    "the session never invents one"
                )
            if classifier is None:
                raise ValueError("a classifier is required to build a processor")
            if event_sink is None:
                raise ValueError(
                    "event_sink is required to build a live processor "
                    "(retain_events=False needs a sink)"
                )
        if mailbox is None:
            mailbox = LatestFrameMailbox()
        for attribute in ("consume", "closed", "overwritten"):
            if not hasattr(mailbox, attribute):
                raise ValueError("mailbox must provide %s()" % (attribute,))
        if worker is None:
            worker = AcquisitionWorker(source, mailbox)
        else:
            if getattr(worker, "mailbox", None) is not mailbox:
                raise ValueError("supplied worker must share the session mailbox")
            if getattr(worker, "source", None) is not source:
                raise ValueError("supplied worker must share the session source")
            for attribute in ("start", "request_stop", "stop", "snapshot"):
                if not hasattr(worker, attribute):
                    raise ValueError(
                        "worker must provide %s()" % (attribute,))
        if join_timeout is not None:
            if isinstance(join_timeout, bool):
                raise ValueError("join_timeout must be None or >= 0")
            try:
                join_value = float(join_timeout)
            except (TypeError, ValueError):
                raise ValueError("join_timeout must be None or >= 0")
            if not join_value >= 0:
                raise ValueError("join_timeout must be None or >= 0")

        self._source = source
        self._mailbox = mailbox
        self._worker = worker
        self._join_timeout = join_timeout
        self._stop_event = threading.Event()
        self._counting_sink = None

        if processor is None:
            self._counting_sink = _CountingSink(event_sink)
            processor = FrameProcessor(
                roi_config, classifier, classifier_kind=classifier_kind,
                classifier_descriptor=classifier_descriptor,
                run_id=run_id, run_fingerprint=run_fingerprint,
                stride=stride, preview_writer=preview_writer,
                event_sink=self._counting_sink, retain_events=False,
            )
        self._processor = processor
        if consumer is None:
            consumer = LiveFrameConsumer(
                mailbox, processor,
                consume_timeout=consume_timeout, on_result=on_result,
            )
        else:
            if getattr(consumer, "mailbox", None) is not mailbox:
                raise ValueError(
                    "supplied consumer must share the session mailbox")
            if getattr(consumer, "processor", None) is not processor:
                raise ValueError(
                    "supplied consumer must share the session processor")
        self._consumer = consumer

        self._status = "initialized"
        self._stage = None
        self._ran = False
        self._running = False
        self._worker_started = False
        self._snapshot = None
        self._producer_error = None
        self._last_error = None
        self._worker_joined = False
        self._stop_error = False
        self._join_timed_out = False
        self._source_closed_by_session = False
        self._source_close_error = None
        self._secondary_errors = []
        self._final = None

    # ------------------------------------------------------------ properties

    @property
    def source(self):
        return self._source

    @property
    def mailbox(self):
        return self._mailbox

    @property
    def worker(self):
        return self._worker

    @property
    def consumer(self):
        return self._consumer

    @property
    def processor(self):
        return self._processor

    @property
    def stop_event(self):
        """Session stop event; safe to set from any thread."""
        return self._stop_event

    def request_stop(self):
        """Ask the session (and its worker/consumer loop) to stop."""
        self._stop_event.set()
        self._worker.request_stop()

    # ------------------------------------------------------------- lifecycle

    def start(self):
        """Open the source once and start exactly one producer thread."""
        if self._status == "failed":
            raise RuntimeError("session cannot start after a failure")
        if self._worker_started or self._running:
            raise RuntimeError("session is already started")
        try:
            self._worker.start()
        except BaseException as exc:
            self._record_failure(exc, stage="start")
            self._close_source_once()
            self._store_final()
            raise
        self._worker_started = True
        self._status = "running"
        return self

    def run(self, stop_event=None, max_frames=None):
        """Run the full session: start, consume, shut down, summarize.

        The consumer loop executes on the calling thread. Returns the final
        session summary dict. Re-raises the primary failure (if any); the
        stored summary remains available via :meth:`summary`.
        """
        if self._status == "failed":
            raise RuntimeError("session cannot run after a failure")
        if self._ran:
            raise RuntimeError("session run() is single-use")
        self._ran = True
        try:
            if not self._worker_started:
                self.start()
            self._running = True
            effective_stop = _AnyStop(self._stop_event, stop_event)
            try:
                consumed = self._consumer.run(
                    stop_event=effective_stop, max_frames=max_frames,
                    worker=None,
                )
            except BaseException as exc:
                self._shutdown_after_failure(exc, stage="consume")
                raise
            self._shutdown_clean(consumed)
            return self._final
        finally:
            self._running = False

    def summary(self):
        """Return the stored final summary, or a provisional pre-run view.

        Never calls ``worker.snapshot()``: after ``run()`` the stored
        snapshot is reused; before ``run()`` only consumer counters (zeros)
        are reported with a ``None`` producer error.
        """
        if self._final is not None:
            return dict(self._final)
        base = self._consumer.summary()
        base["status"] = self._status
        base["stage"] = self._stage
        base["producer_error"] = self._producer_error
        base["events_delivered"] = self._delivered_count()
        base["mailbox_closed"] = bool(
            getattr(self._mailbox, "closed", False))
        base["worker_started"] = self._worker_started
        base["worker_running"] = None
        base["worker_frames_read"] = None
        base["worker_frames_published"] = None
        base["worker_read_failures"] = None
        base["worker_last_error"] = None
        base["worker_cleanup_error"] = None
        base["join_timed_out"] = self._join_timed_out
        base["source_closed_by_session"] = self._source_closed_by_session
        base["source_close_error"] = self._source_close_error
        base["cleanup_errors"] = list(self._secondary_errors)
        base["shutdown_ok"] = False
        return base

    # -------------------------------------------------------------- shutdown

    def _shutdown_after_failure(self, primary, stage):
        self._record_failure(primary, stage=stage)
        self._request_stop_and_join()
        self._snapshot_once()
        self._store_final()

    def _shutdown_clean(self, consumed):
        self._request_stop_and_join()
        try:
            self._snapshot_once()
        except BaseException as exc:
            self._record_failure(exc, stage="snapshot")
            self._store_final(consumer_summary=consumed)
            raise
        if self._join_timed_out:
            self._record_failure(
                RuntimeError(
                    "worker did not stop within %r seconds"
                    % (self._join_timeout,)),
                stage="shutdown",
            )
            self._store_final(consumer_summary=consumed)
            raise RuntimeError(self._last_error)
        producer_error = _producer_error_text(self._snapshot)
        if producer_error is not None:
            self._producer_error = producer_error
        if consumed["status"] == "interrupted":
            self._status = "interrupted"
        elif producer_error is not None:
            self._status = "producer_failed"
        else:
            self._status = "completed"
        self._store_final(consumer_summary=consumed)

    def _request_stop_and_join(self):
        try:
            self._worker.request_stop()
        except BaseException as exc:
            self._stop_error = True
            self._secondary_errors.append("request_stop: %s: %s"
                                         % (type(exc).__name__, exc))
        try:
            joined = self._worker.stop(self._join_timeout)
        except BaseException as exc:
            self._secondary_errors.append("worker stop: %s: %s"
                                         % (type(exc).__name__, exc))
            joined = False
        self._worker_joined = joined is True
        if not joined:
            self._join_timed_out = True

    def _snapshot_once(self):
        if self._snapshot is not None or not self._worker_started:
            return
        try:
            snapshot = self._worker.snapshot()
            if not isinstance(snapshot, dict):
                raise TypeError("worker.snapshot() must return a dict")
        except BaseException as exc:
            if self._status == "failed":
                self._secondary_errors.append("snapshot: %s: %s"
                                              % (type(exc).__name__, exc))
                return
            raise
        self._snapshot = snapshot

    # ---------------------------------------------------------------- helpers

    def _record_failure(self, exc, stage):
        self._status = "failed"
        self._stage = stage
        self._last_error = "%s: %s" % (type(exc).__name__, exc)

    def _close_source_once(self):
        if self._source_closed_by_session:
            return
        try:
            self._source.close()
        except BaseException as exc:
            self._source_close_error = "%s: %s" % (type(exc).__name__, exc)
        finally:
            self._source_closed_by_session = True

    def _delivered_count(self):
        if self._counting_sink is not None:
            return self._counting_sink.delivered
        return None

    def _worker_cleanup_outcome(self, snapshot):
        if "cleanup_error" in snapshot:
            return True, snapshot["cleanup_error"]
        if self._worker_joined:
            unknown = object()
            try:
                error = getattr(self._worker, "cleanup_error", unknown)
            except BaseException as exc:
                self._secondary_errors.append("worker cleanup outcome: %s: %s"
                                              % (type(exc).__name__, exc))
            else:
                if error is not unknown:
                    return True, error
        return False, None

    def _store_final(self, consumer_summary=None):
        try:
            base = (consumer_summary if consumer_summary is not None
                    else self._consumer.summary())
        except BaseException:
            base = {
                "frames_consumed": 0, "frames_processed": 0, "frames_failed": 0,
                "mailbox_overwritten": 0, "classifier_invocations": 0,
                "observations_due": 0, "observations_succeeded": 0,
                "observations_failed": 0, "events_emitted": 0,
                "callback_errors": 0, "last_error": self._last_error,
            }
        snapshot = self._snapshot or {}
        cleanup_known, worker_cleanup_error = self._worker_cleanup_outcome(snapshot)
        if self._worker_started:
            shutdown_ok = (
                self._worker_joined and not self._stop_error
                and not snapshot.get("running")
                and cleanup_known and worker_cleanup_error is None
            )
        else:
            shutdown_ok = (self._source_closed_by_session
                           and self._source_close_error is None)
        secondary = list(self._secondary_errors)
        if self._source_close_error is not None:
            secondary.append("source close: %s" % (self._source_close_error,))
        status = self._status
        if status == "completed" and self._producer_error is not None:
            status = "producer_failed"
        self._final = {
            "status": status,
            "stage": self._stage,
            "frames_consumed": base.get("frames_consumed", 0),
            "frames_processed": base.get("frames_processed", 0),
            "frames_failed": base.get("frames_failed", 0),
            "mailbox_overwritten": self._mailbox.overwritten,
            "mailbox_closed": bool(getattr(self._mailbox, "closed", False)),
            "observations_due": base.get("observations_due", 0),
            "observations_succeeded": base.get("observations_succeeded", 0),
            "observations_failed": base.get("observations_failed", 0),
            "classifier_invocations": base.get("classifier_invocations", 0),
            "events_emitted": base.get("events_emitted", 0),
            "events_delivered": self._delivered_count(),
            "callback_errors": base.get("callback_errors", 0),
            "producer_error": self._producer_error,
            "last_error": self._last_error or base.get("last_error"),
            "worker_started": self._worker_started,
            "worker_running": snapshot.get("running"),
            "worker_frames_read": snapshot.get("frames_read"),
            "worker_frames_published": snapshot.get("frames_published"),
            "worker_read_failures": snapshot.get("read_failures"),
            "worker_last_error": snapshot.get("last_error"),
            "worker_cleanup_error": worker_cleanup_error,
            "join_timed_out": self._join_timed_out,
            "source_closed_by_session": self._source_closed_by_session,
            "source_close_error": self._source_close_error,
            "cleanup_errors": secondary,
            "shutdown_ok": shutdown_ok,
        }
