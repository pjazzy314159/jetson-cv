"""Host-testable live-frame consumer (Phase 4.8B).

Wiring::

    AcquisitionWorker (producer thread) -> LatestFrameMailbox (capacity 1)
                                        -> LiveFrameConsumer (this module)
                                        -> FrameProcessor.process_frame()

Ownership (explicit)
--------------------
The application (or test) owns the producer worker, the mailbox, the
``FrameProcessor``, and the ``LiveFrameConsumer`` lifecycle. The consumer:

- does **not** open a CSI camera,
- does **not** own, start, stop, or join the ``AcquisitionWorker``,
- does **not** own or close the mailbox,
- does **not** read image files or manifests,
- does **not** reimplement ROI, B2, classifier, state, or event logic,
- creates **no** hidden worker threads.

``run()`` is a synchronous single-consumer loop executed by the calling
thread. ``AcquisitionWorker`` remains the only producer thread.

Frame identity and provenance
-----------------------------
Live frames have no file path, so the consumer never fabricates one. For each
accepted :class:`~jetson_cv.runtime.frame_source.Frame`:

- ``image_id`` is the canonical ``f<ordinal>-<12 hex>`` identity from
  :func:`jetson_cv.runtime.events.image_id`, keyed by the source-assigned
  ``frame.index`` and a deterministic SHA-256 digest of the frame content,
  shape, and dtype (:func:`live_frame_digest`);
- ``image_ref`` is a portable logical reference
  ``live/frame_<zero-padded index>`` (for example ``live/frame_000042``). It
  is a relative, portable reference -- never an absolute path, never a
  filesystem location, and never implying persistence.

The digest covers pixel bytes **plus** the array shape and dtype strings, so
identical pixel bytes with different shapes or dtypes yield different IDs.
Frames that are not :class:`Frame` instances are rejected with ``TypeError``;
incorrect frame metadata (for example a size mismatch against the ROI
reference, or a non-monotonic index) is rejected by ``FrameProcessor`` and is
never silently repaired.

Cadence and overwritten-frame policy
-------------------------------------
``LatestFrameMailbox`` keeps exactly one pending frame: when the consumer is
slower than the producer, an intermediate frame is overwritten and only the
newest survives. An overwritten frame is **not** a corrupt decode or a failed
image read:

- the ``ObservationCadenceSampler`` inside ``FrameProcessor`` advances on the
  **source frame index** (``frame_stride`` emits for ``index % stride == 0``),
  not on the number of consumed frames;
- the consumer never calls ``note_failed_read()`` for skipped indices --
  that counter is reserved for genuine source decode failures (as in replay);
- skipped indices simply never produce an observation; chronological order is
  preserved (the mailbox delivers surviving frames in publish order and
  ``FrameProcessor`` enforces strictly increasing indices), no observation is
  duplicated, and stride semantics are identical to replay evaluated on the
  same subsequence of indices.

No sampler API addition is needed: ``note_failed_read()`` keeps its replay
meaning and no ``note_skipped`` hook is introduced.

Run reporting and error handling
---------------------------------
``summary()`` returns bounded live-session counters only -- no per-frame
records are retained and no replay-only ``expected/attempted/not_attempted``
counters are reported:

- ``frames_consumed``: valid frames taken from the mailbox and handed to the
  processor exactly once;
- ``frames_processed``: consumed frames whose result was not failed;
- ``frames_failed``: consumed frames whose result failed **or** whose
  ``process_frame`` call raised;
- ``mailbox_overwritten``: ``mailbox.overwritten`` at summary time;
- ``classifier_invocations``, ``observations_due``, ``observations_succeeded``,
  ``observations_failed``: from ``FrameProcessor.observation_counters()``;
- ``events_emitted``: the processor's total successfully emitted events,
  independent of retained history;
- ``callback_errors``: ``on_result`` callbacks that raised;
- ``status``: ``idle`` before the first run, ``running`` during the loop,
  ``completed`` after a drain or frame limit, ``interrupted`` after a stop
  request, ``producer_failed`` for a reported worker
  failure, or ``failed`` when a consumer operation or worker snapshot raises;
- ``producer_error``: observed worker failure text, including end of stream;
- ``last_error``: exception text for a failed consumer session.

Behaviour:

- a per-frame B2/classifier/crop/preview failure is a failed
  ``FrameProcessResult``: it increments ``frames_failed``, is forwarded to
  ``on_result``, and the loop continues;
- a ``process_frame`` exception (invalid size, non-monotonic index, invalid
  metadata) increments ``frames_failed``, records ``last_error``, and is
  re-raised -- the caller sees the rejection and ``summary()`` still reflects
  the counted failure;
- an ``on_result`` exception increments ``callback_errors``, records
  ``last_error``, and is re-raised -- the frame was already counted;
- a worker snapshot exception is recorded and re-raised; subsequent summaries
  can inspect the failed session without calling the broken snapshot again;
- mailbox closure: a pending frame still drains once, then ``consume()``
  returns ``None`` with ``mailbox.closed`` set and the loop ends;
- producer failure: pass the worker as ``run(worker=...)``; when its snapshot
  reports ``last_error``/``read_failures``/``cleanup_error`` the summary
  reports ``status="producer_failed"`` with ``producer_error`` set -- a clean
  ``completed`` is never reported when the producer failed;
- a consumer failure is terminal and takes precedence over interruption;
  interruption takes precedence over a reported producer failure;
- consumer interruption (``stop_event`` set) ends the loop promptly with
  ``status="interrupted"``.

Python 3.6 compatible; stdlib plus numpy (via ``Frame``) only. No module-level
torch, cv2, TensorRT, or camera imports.
"""

import hashlib

from .events import image_id as make_image_id
from .frame_source import Frame


def live_frame_digest(frame):
    """Return a deterministic SHA-256 hex digest for ``frame``.

    The digest covers the array shape, dtype name, and raw pixel bytes, so it
    is stable for identical content and distinct across shapes or dtypes even
    when the raw bytes coincide.
    """
    if not isinstance(frame, Frame):
        raise TypeError(
            "frame must be a Frame instance, got %r" % (type(frame).__name__,))
    hasher = hashlib.sha256()
    shape_str = ",".join(str(d) for d in frame.image.shape)
    header = "%s|%s|" % (shape_str, str(frame.image.dtype))
    hasher.update(header.encode("ascii"))
    hasher.update(frame.image.tobytes())
    return hasher.hexdigest()


def make_live_image_id(frame):
    """Build a canonical ``f<ordinal>-<12 hex chars>`` image_id for a frame."""
    if not isinstance(frame, Frame):
        raise TypeError(
            "frame must be a Frame instance, got %r" % (type(frame).__name__,))
    return make_image_id(frame.index, live_frame_digest(frame))


def make_live_image_ref(frame):
    """Build a portable logical reference for a live frame.

    The reference is ``live/frame_<zero-padded index>`` (for example
    ``live/frame_000042``): a relative, portable logical identifier, never a
    filesystem path and never implying the frame was persisted.
    """
    if not isinstance(frame, Frame):
        raise TypeError(
            "frame must be a Frame instance, got %r" % (type(frame).__name__,))
    return "live/frame_%06d" % (int(frame.index),)


def _worker_error_text(worker):
    """Return a producer error string from a worker snapshot, or None."""
    snapshot = worker.snapshot()
    if not isinstance(snapshot, dict):
        raise TypeError("worker.snapshot() must return a dict")
    last_error = snapshot.get("last_error")
    if last_error:
        return str(last_error)
    cleanup_error = snapshot.get("cleanup_error")
    if cleanup_error:
        return str(cleanup_error)
    read_failures = snapshot.get("read_failures", 0) or 0
    if read_failures:
        return "producer read failures: %r" % (read_failures,)
    return None


class LiveFrameConsumer(object):
    """Single-consumer synchronous loop draining a mailbox into a processor.

    The caller owns the producer worker, mailbox, processor, and this consumer.
    This object owns no threads and never closes the mailbox.
    """

    def __init__(self, mailbox, processor, consume_timeout=0.05, on_result=None):
        if mailbox is None:
            raise ValueError("mailbox is required")
        if processor is None:
            raise ValueError("processor is required")
        for attribute in ("consume", "closed", "overwritten"):
            if not hasattr(mailbox, attribute):
                raise ValueError(
                    "mailbox must provide %s()" % (attribute,))
        for attribute in ("process_frame", "observation_counters", "events_emitted"):
            if not hasattr(processor, attribute):
                raise ValueError(
                    "processor must provide %s" % (attribute,))
        if consume_timeout is not None:
            if isinstance(consume_timeout, bool):
                raise ValueError("consume_timeout must be None or >= 0")
            try:
                timeout_value = float(consume_timeout)
            except (TypeError, ValueError):
                raise ValueError("consume_timeout must be None or >= 0")
            if not timeout_value >= 0:
                raise ValueError("consume_timeout must be None or >= 0")
        if on_result is not None and not callable(on_result):
            raise ValueError("on_result must be callable")
        self._mailbox = mailbox
        self._processor = processor
        self._consume_timeout = consume_timeout
        self._on_result = on_result

        self._frames_consumed = 0
        self._frames_processed = 0
        self._frames_failed = 0
        self._callback_errors = 0
        self._last_error = None
        self._status = "idle"
        self._producer_error = None

    @property
    def mailbox(self):
        return self._mailbox

    @property
    def processor(self):
        return self._processor

    def run(self, stop_event=None, max_frames=None, worker=None):
        """Consume frames until the mailbox closes and drains.

        :param stop_event: optional object with ``is_set()``; when set the
            loop ends promptly with ``status="interrupted"``.
        :param max_frames: optional non-negative int bounding consumed frames.
        :param worker: optional ``AcquisitionWorker`` (or duck-typed object
            with ``snapshot()``) used only to detect producer failure for
            status reporting; it is never started, stopped, or joined here.
        :returns: :meth:`summary` dict.
        """
        if max_frames is not None:
            if isinstance(max_frames, bool) or not isinstance(max_frames, int):
                raise ValueError("max_frames must be a non-negative int or None")
            if max_frames < 0:
                raise ValueError("max_frames must be a non-negative int or None")
        if stop_event is not None and not hasattr(stop_event, "is_set"):
            raise ValueError("stop_event must provide is_set() or be None")
        if self._status == "failed":
            raise RuntimeError("consumer cannot continue after a session failure")
        self._status = "running"
        try:
            self._status = self._consume_frames(stop_event, max_frames)
        except BaseException as exc:
            self._record_failure(exc)
            raise
        return self.summary(worker=worker)

    def _record_failure(self, exc):
        self._status = "failed"
        self._last_error = "%s: %s" % (type(exc).__name__, exc)

    def _consume_frames(self, stop_event, max_frames):
        while True:
            if stop_event is not None and stop_event.is_set():
                return "interrupted"
            if max_frames is not None and self._frames_consumed >= max_frames:
                return "completed"
            frame = self._mailbox.consume(timeout=self._consume_timeout)
            if frame is None:
                if getattr(self._mailbox, "closed", False):
                    return "completed"
                continue
            if not isinstance(frame, Frame):
                raise TypeError(
                    "invalid frame type %r; expected Frame"
                    % (type(frame).__name__,))
            self._frames_consumed += 1
            try:
                result = self._processor.process_frame(
                    frame, image_id=make_live_image_id(frame),
                    image_ref=make_live_image_ref(frame)
                )
            except BaseException:
                self._frames_failed += 1
                raise
            if result.failed:
                self._frames_failed += 1
            else:
                self._frames_processed += 1
            if self._on_result is not None:
                try:
                    self._on_result(result)
                except BaseException:
                    self._callback_errors += 1
                    raise

    def summary(self, worker=None):
        """Return bounded live-session counters without retaining results."""
        if worker is not None and self._status != "failed":
            try:
                producer_error = _worker_error_text(worker)
            except BaseException as exc:
                self._record_failure(exc)
                raise
            if producer_error is not None:
                self._producer_error = producer_error
        obs = self._processor.observation_counters()
        status = self._status
        if self._producer_error is not None and status not in ("failed", "interrupted"):
            status = "producer_failed"
        return {
            "frames_consumed": self._frames_consumed,
            "frames_processed": self._frames_processed,
            "frames_failed": self._frames_failed,
            "mailbox_overwritten": self._mailbox.overwritten,
            "classifier_invocations": obs["classifier_invocations"],
            "observations_due": obs["observations_due"],
            "observations_succeeded": obs["observations_succeeded"],
            "observations_failed": obs["observations_failed"],
            "events_emitted": self._processor.events_emitted,
            "callback_errors": self._callback_errors,
            "status": status,
            "producer_error": self._producer_error,
            "last_error": self._last_error,
        }
