"""Frame contract and in-memory source tests.

All arrays here are SYNTHETIC_TEST_FIXTURE data; no camera or dataset frame is
used.
"""

import numpy as np
import pytest

from jetson_cv.runtime.adapters import InMemoryFrameSource
from jetson_cv.runtime.frame_source import (
    Frame,
    FrameReadError,
    FrameSource,
    FrameSourceClosedError,
    FrameValidationError,
)


def bgr(value=0, height=4, width=5):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame."""
    return np.full((height, width, 3), value, dtype=np.uint8)


class StepClock(object):
    def __init__(self, start=100.0, step=0.5):
        self.value = start
        self.step = step

    def __call__(self):
        current = self.value
        self.value += self.step
        return current


class TrackingSource(FrameSource):
    def __init__(self):
        FrameSource.__init__(self)
        self.release_calls = 0
        self.frames = [Frame(0, bgr(1), 0.0)]
        self.position = 0

    def read(self):
        self._ensure_open()
        if self.position >= len(self.frames):
            return None
        frame = self.frames[self.position]
        self.position += 1
        return frame

    def _release(self):
        self.release_calls += 1


@pytest.mark.synthetic
def test_in_memory_emits_frames_in_order_with_indices():
    source = InMemoryFrameSource([bgr(10), bgr(20), bgr(30)])
    frames = [frame for frame in source]
    assert [frame.index for frame in frames] == [0, 1, 2]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [10, 20, 30]
    assert all(frame.width == 5 and frame.height == 4 for frame in frames)


@pytest.mark.synthetic
def test_in_memory_eof_returns_none_repeatedly():
    source = InMemoryFrameSource([bgr()])
    assert source.read() is not None
    assert source.read() is None
    assert source.read() is None


@pytest.mark.synthetic
def test_in_memory_capture_timestamps_come_from_injected_clock():
    source = InMemoryFrameSource([bgr(), bgr()], clock=StepClock(10.0, 0.25))
    first = source.read()
    second = source.read()
    assert first.capture_timestamp == pytest.approx(10.0)
    assert second.capture_timestamp == pytest.approx(10.25)


@pytest.mark.synthetic
def test_in_memory_carries_optional_source_timestamps():
    source = InMemoryFrameSource([bgr(), bgr()], source_timestamps=[1.5, None])
    assert source.read().source_timestamp == pytest.approx(1.5)
    assert source.read().source_timestamp is None


@pytest.mark.synthetic
def test_in_memory_rejects_timestamp_length_mismatch():
    with pytest.raises(ValueError):
        InMemoryFrameSource([bgr()], source_timestamps=[1.0, 2.0])


@pytest.mark.synthetic
def test_in_memory_rejects_invalid_image_at_construction():
    with pytest.raises(FrameValidationError):
        InMemoryFrameSource([np.zeros((4, 4), dtype=np.uint8)])


@pytest.mark.synthetic
def test_in_memory_snapshots_input_images():
    """Caller mutation after construction must not change replay data."""
    first = bgr(10)
    second = bgr(20)
    source = InMemoryFrameSource([first, second])

    first[0, 0, 0] = 99
    second[:] = 77

    assert int(source.read().image[0, 0, 0]) == 10
    assert int(source.read().image[0, 0, 0]) == 20


@pytest.mark.synthetic
def test_in_memory_copies_source_timestamps():
    timestamps = [1.0, 2.0]
    source = InMemoryFrameSource([bgr(), bgr()], source_timestamps=timestamps)
    timestamps[0] = 99.0
    assert source.read().source_timestamp == pytest.approx(1.0)


def test_in_memory_default_clock_is_monotonic():
    source = InMemoryFrameSource([bgr() for _ in range(20)])
    timestamps = [frame.capture_timestamp for frame in source]
    assert timestamps == sorted(timestamps)
    assert all(isinstance(value, float) for value in timestamps)


@pytest.mark.synthetic
def test_in_memory_close_is_idempotent_and_blocks_reads():
    source = InMemoryFrameSource([bgr()])
    source.close()
    source.close()
    assert source.is_closed
    with pytest.raises(FrameSourceClosedError):
        source.read()


@pytest.mark.synthetic
def test_source_close_calls_release_once():
    source = TrackingSource()
    source.close()
    source.close()
    assert source.release_calls == 1


@pytest.mark.synthetic
def test_context_manager_closes_source():
    with InMemoryFrameSource([bgr()]) as source:
        assert not source.is_closed
    assert source.is_closed


@pytest.mark.synthetic
def test_frame_width_and_height_are_explicit():
    frame = Frame(0, bgr(height=7, width=9), 0.0)
    assert frame.height == 7
    assert frame.width == 9


@pytest.mark.synthetic
@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 5), dtype=np.uint8),
        np.zeros((4, 5, 4), dtype=np.uint8),
        np.zeros((0, 5, 3), dtype=np.uint8),
        np.zeros((4, 5, 3), dtype=np.float32),
        np.zeros((4, 5, 3), dtype=np.int16),
    ],
)
def test_frame_rejects_invalid_shape_or_dtype(image):
    with pytest.raises(FrameValidationError):
        Frame(0, image, 0.0)


@pytest.mark.synthetic
@pytest.mark.parametrize("index", [-1, 1.0, True, "0"])
def test_frame_rejects_invalid_index(index):
    with pytest.raises(FrameValidationError):
        Frame(index, bgr(), 0.0)


@pytest.mark.synthetic
@pytest.mark.parametrize("timestamp", [None, "1.0", float("nan"), float("inf")])
def test_frame_rejects_invalid_capture_timestamp(timestamp):
    with pytest.raises(FrameValidationError):
        Frame(0, bgr(), timestamp)


@pytest.mark.synthetic
def test_frame_rejects_invalid_source_timestamp():
    with pytest.raises(FrameValidationError):
        Frame(0, bgr(), 0.0, source_timestamp=float("nan"))


def test_clock_must_be_callable():
    with pytest.raises(TypeError):
        InMemoryFrameSource([], clock=1.0)


def test_read_errors_are_frame_source_errors():
    assert issubclass(FrameReadError, Exception)


@pytest.mark.synthetic
def test_failed_source_never_repeats_previous_frame():
    """A read failure must propagate; the caller sees no stale frame."""

    class FailingSource(FrameSource):
        def __init__(self):
            FrameSource.__init__(self)
            self.calls = 0

        def read(self):
            self._ensure_open()
            self.calls += 1
            if self.calls == 1:
                return Frame(0, bgr(), 0.0)
            raise FrameReadError("simulated decode failure")

    source = FailingSource()
    first = source.read()
    assert first.index == 0
    with pytest.raises(FrameReadError):
        source.read()
    with pytest.raises(FrameReadError):
        source.read()
