"""Bounded latest-frame mailbox for the live runtime (Phase 4.7A).

A camera producer runs at its own pace; a consumer may be slower. Buffering
every frame would build a queue of stale images, so the runtime keeps exactly
**one** pending frame: a newer publication replaces the pending one and the
replacement is counted.

Semantics
---------
- capacity is exactly one frame (no FIFO, no unbounded growth);
- :meth:`LatestFrameMailbox.publish` overwrites a pending frame and increments
  ``overwritten``;
- :meth:`consume` waits on a condition variable (no busy-spin polling) and
  returns each frame at most once — a frame is never delivered twice;
- after :meth:`close`, waiting consumers wake up: a frame already pending is
  still delivered once, then ``consume`` returns ``None``;
- the original ``Frame`` object is stored unchanged, so the producer-assigned
  ``index``, ``capture_timestamp`` and ``source_timestamp`` are preserved. No
  timestamp or index is invented.

Ownership
---------
The producer hands over the frame object it read; it must not keep mutating
that image afterwards (the CSI source returns a fresh array per read). A
consumer that needs to retain a frame beyond the next publication, or to modify
it, must copy it itself — the mailbox does not copy and does not protect
against mutation of the shared array.

Python 3.6 compatible; stdlib only (``threading``).
"""

import threading
import time

#: The mailbox holds exactly one pending frame; this is not configurable.
MAILBOX_CAPACITY = 1


class LatestFrameMailbox(object):
    """Thread-safe single-slot frame handoff with overwrite accounting."""

    def __init__(self):
        self._condition = threading.Condition(threading.Lock())
        self._pending = None
        self._closed = False
        self._published = 0
        self._consumed = 0
        self._overwritten = 0
        self._max_depth = 0

    # ------------------------------------------------------------ producer

    def publish(self, frame):
        """Store ``frame`` as the pending frame; return True if one was replaced."""
        if frame is None:
            raise ValueError("cannot publish None; the mailbox holds frames only")
        with self._condition:
            if self._closed:
                raise MailboxClosedError("cannot publish to a closed mailbox")
            replaced = self._pending is not None
            if replaced:
                self._overwritten += 1
            self._pending = frame
            self._published += 1
            depth = 1
            if depth > self._max_depth:
                self._max_depth = depth
            self._condition.notify()
            return replaced

    # ------------------------------------------------------------ consumer

    def consume(self, timeout=None):
        """Return the pending frame, waiting up to ``timeout`` seconds.

        ``timeout=None`` waits until a frame arrives or the mailbox closes;
        ``timeout=0`` never waits. The wait runs in a predicate loop with a
        monotonic deadline, so spurious condition notifications cannot end the
        wait early and a finite timeout stays bounded no matter how often the
        condition is notified. Returns ``None`` on timeout or when the mailbox
        is closed and drained. A frame is returned at most once.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be None or >= 0")
        with self._condition:
            if self._pending is None and not self._closed:
                if timeout is None:
                    while self._pending is None and not self._closed:
                        self._condition.wait()
                elif timeout > 0:
                    deadline = time.monotonic() + timeout
                    while self._pending is None and not self._closed:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
            if self._pending is None:
                return None
            frame = self._pending
            self._pending = None
            self._consumed += 1
            return frame

    def try_consume(self):
        """Non-blocking :meth:`consume`."""
        return self.consume(0)

    # ------------------------------------------------------------- control

    def close(self):
        """Wake waiting consumers; pending frames drain once, then ``None``."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self):
        return self._closed

    @property
    def depth(self):
        with self._condition:
            return 0 if self._pending is None else 1

    @property
    def published(self):
        with self._condition:
            return self._published

    @property
    def consumed(self):
        with self._condition:
            return self._consumed

    @property
    def overwritten(self):
        with self._condition:
            return self._overwritten

    @property
    def max_depth(self):
        with self._condition:
            return self._max_depth

    def stats(self):
        """Return a snapshot of the mailbox counters."""
        with self._condition:
            return {
                "capacity": MAILBOX_CAPACITY,
                "depth": 0 if self._pending is None else 1,
                "max_depth": self._max_depth,
                "published": self._published,
                "consumed": self._consumed,
                "overwritten": self._overwritten,
                "closed": self._closed,
            }


class MailboxClosedError(RuntimeError):
    """Raised when publishing to a mailbox that has been closed."""
