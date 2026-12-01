"""Latest-frame mailbox tests (Phase 4.7A). Synthetic frames only."""

import threading
import time

import numpy as np
import pytest

from jetson_cv.runtime.frame_source import Frame
from jetson_cv.runtime.mailbox import (
    MAILBOX_CAPACITY,
    LatestFrameMailbox,
    MailboxClosedError,
)


def make_frame(index=0, value=0, timestamp=None):
    """SYNTHETIC_TEST_FIXTURE frame with a deterministic pixel value."""
    image = np.full((4, 5, 3), value, dtype=np.uint8)
    return Frame(index, image, 100.0 + index if timestamp is None else timestamp)


def test_capacity_is_one_and_not_configurable():
    mailbox = LatestFrameMailbox()
    assert MAILBOX_CAPACITY == 1
    assert mailbox.stats()["capacity"] == 1
    assert mailbox.depth == 0


def test_empty_consume_returns_none_without_waiting():
    mailbox = LatestFrameMailbox()
    assert mailbox.consume(0) is None
    assert mailbox.try_consume() is None
    assert mailbox.consumed == 0


def test_publish_then_consume_returns_the_frame_once():
    mailbox = LatestFrameMailbox()
    frame = make_frame(3, 7)
    assert mailbox.publish(frame) is False
    assert mailbox.depth == 1
    assert mailbox.consume(0) is frame
    assert mailbox.depth == 0
    # The same frame is never delivered twice.
    assert mailbox.consume(0) is None
    assert mailbox.published == 1
    assert mailbox.consumed == 1


def test_publish_preserves_index_and_timestamps():
    mailbox = LatestFrameMailbox()
    frame = make_frame(11, 9, timestamp=4242.5)
    mailbox.publish(frame)
    received = mailbox.consume(0)
    assert received is frame
    assert received.index == 11
    assert received.capture_timestamp == pytest.approx(4242.5)
    assert received.source_timestamp is None


def test_new_publication_replaces_pending_frame_and_counts_it():
    mailbox = LatestFrameMailbox()
    first = make_frame(0, 1)
    second = make_frame(1, 2)
    assert mailbox.publish(first) is False
    assert mailbox.publish(second) is True
    assert mailbox.overwritten == 1
    assert mailbox.depth == 1
    received = mailbox.consume(0)
    assert received is second, "the newest frame must win"
    assert mailbox.consumed == 1


def test_many_publications_keep_depth_one():
    mailbox = LatestFrameMailbox()
    for index in range(50):
        mailbox.publish(make_frame(index, index % 256))
        assert mailbox.depth == 1
    assert mailbox.stats()["max_depth"] == 1
    assert mailbox.overwritten == 49
    assert mailbox.published == 50


def test_consume_blocks_until_publish():
    mailbox = LatestFrameMailbox()
    frame = make_frame(5, 3)
    result = {}

    def consumer():
        result["frame"] = mailbox.consume(2.0)

    thread = threading.Thread(target=consumer)
    thread.start()
    threading.Event().wait(0.05)
    mailbox.publish(frame)
    thread.join(2.0)
    assert result["frame"] is frame


def test_close_wakes_waiting_consumer_with_none():
    mailbox = LatestFrameMailbox()
    result = {}

    def consumer():
        result["frame"] = mailbox.consume(5.0)

    thread = threading.Thread(target=consumer)
    thread.start()
    threading.Event().wait(0.05)
    mailbox.close()
    thread.join(2.0)
    assert result["frame"] is None


def test_close_is_idempotent():
    mailbox = LatestFrameMailbox()
    mailbox.close()
    mailbox.close()
    mailbox.close()
    assert mailbox.closed is True
    assert mailbox.consume(0) is None


def test_spurious_notification_does_not_end_an_indefinite_wait():
    mailbox = LatestFrameMailbox()
    result = {}
    mailbox._condition.acquire()
    try:
        thread = threading.Thread(
            target=lambda: result.update(frame=mailbox.consume(None))
        )
        thread.start()
        threading.Event().wait(0.05)
        # Notify without publishing anything: a naive single wait() would
        # return here and wrongly report end-of-stream.
        mailbox._condition.notify_all()
        mailbox._condition.notify_all()
        threading.Event().wait(0.1)
        assert "frame" not in result, "spurious wake-up must not end the wait"
        mailbox._pending = make_frame(1, 1)
        mailbox._condition.notify_all()
    finally:
        mailbox._condition.release()
    thread.join(2.0)
    assert result["frame"].index == 1


def test_finite_timeout_stays_bounded_under_repeated_notifications():
    mailbox = LatestFrameMailbox()
    mailbox._condition.acquire()
    try:
        thread = threading.Thread(target=lambda: mailbox.consume(0.15))
        start = time.monotonic()
        thread.start()
        # Hammer the condition; the predicate loop must still respect the
        # monotonic deadline rather than restarting the timeout.
        for _ in range(20):
            mailbox._condition.notify_all()
            threading.Event().wait(0.01)
    finally:
        mailbox._condition.release()
    thread.join(3.0)
    elapsed = time.monotonic() - start
    assert not thread.is_alive()
    assert 0.1 <= elapsed < 1.0


def test_pending_frame_drains_once_after_close():
    mailbox = LatestFrameMailbox()
    frame = make_frame(1, 1)
    mailbox.publish(frame)
    mailbox.close()
    assert mailbox.consume(0) is frame
    assert mailbox.consume(0) is None


def test_publish_after_close_is_rejected():
    mailbox = LatestFrameMailbox()
    mailbox.close()
    with pytest.raises(MailboxClosedError):
        mailbox.publish(make_frame())


def test_publish_none_is_rejected():
    mailbox = LatestFrameMailbox()
    with pytest.raises(ValueError):
        mailbox.publish(None)


def test_negative_timeout_is_rejected():
    mailbox = LatestFrameMailbox()
    with pytest.raises(ValueError):
        mailbox.consume(-1)


def test_concurrent_publish_and_consume_never_duplicates():
    mailbox = LatestFrameMailbox()
    produced = 400
    seen = []
    seen_lock = threading.Lock()
    done = threading.Event()

    def producer():
        for index in range(produced):
            mailbox.publish(make_frame(index, index % 256))
        done.set()

    def consumer():
        while True:
            frame = mailbox.consume(0.05)
            if frame is not None:
                with seen_lock:
                    seen.append(frame.index)
            elif done.is_set() and mailbox.depth == 0:
                return

    threads = [threading.Thread(target=producer),
               threading.Thread(target=consumer),
               threading.Thread(target=consumer)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
        assert not thread.is_alive()

    stats = mailbox.stats()
    assert stats["published"] == produced
    assert len(seen) == len(set(seen)), "a frame must never be consumed twice"
    assert stats["consumed"] == len(seen)
    assert stats["published"] == stats["consumed"] + stats["overwritten"] + (
        0 if stats["depth"] == 0 else 1
    )
