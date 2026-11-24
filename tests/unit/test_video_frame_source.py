"""Video-file adapter tests using a mocked ``VideoCapture``.

No OpenCV video file, codec, camera, or hardware is required. Images are
SYNTHETIC_TEST_FIXTURE arrays.
"""

import numpy as np
import pytest

from jetson_cv.runtime.adapters import VideoFileFrameSource
from jetson_cv.runtime.frame_source import (
    FrameReadError,
    FrameSourceClosedError,
    FrameSourceError,
    FrameSourceNotOpenError,
)

_CAP_PROP_POS_MSEC = 0
_CAP_PROP_FPS = 5
_CAP_PROP_FRAME_COUNT = 7


def bgr(value=0, height=4, width=5):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame."""
    return np.full((height, width, 3), value, dtype=np.uint8)


class FakeCapture(object):
    """Minimal grab/retrieve capture with configurable metadata."""

    def __init__(
        self,
        images,
        opened=True,
        fps=0.0,
        frame_count=0.0,
        pos_msec=None,
        fail_retrieve_at=None,
    ):
        self.images = list(images)
        self._opened = opened
        self.position = 0
        self.release_calls = 0
        self.grab_calls = 0
        self.retrieve_calls = 0
        self._fps = fps
        self._frame_count = frame_count
        self._pos_msec = pos_msec
        self.fail_retrieve_at = fail_retrieve_at

    def isOpened(self):
        return self._opened and self.release_calls == 0

    def grab(self):
        self.grab_calls += 1
        return self.position < len(self.images)

    def retrieve(self):
        self.retrieve_calls += 1
        if self.fail_retrieve_at is not None and self.position == self.fail_retrieve_at:
            return False, None
        if self.position >= len(self.images):
            return False, None
        image = self.images[self.position]
        self.position += 1
        return True, image

    def get(self, prop):
        if prop == _CAP_PROP_POS_MSEC and self._pos_msec is not None:
            index = min(max(self.position - 1, 0), len(self._pos_msec) - 1)
            return self._pos_msec[index]
        if prop == _CAP_PROP_FPS:
            return self._fps
        if prop == _CAP_PROP_FRAME_COUNT:
            return self._frame_count
        return 0.0

    def release(self):
        self.release_calls += 1


def factory_for(capture, calls=None):
    def factory(path):
        if calls is not None:
            calls.append(path)
        return capture

    return factory


def test_read_before_open_raises_not_open():
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(FakeCapture([])))
    with pytest.raises(FrameSourceNotOpenError):
        source.read()
    source.close()


@pytest.mark.synthetic
def test_video_adapter_opens_with_path_and_reads_in_order():
    capture = FakeCapture([bgr(5), bgr(6), bgr(7)])
    calls = []
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture, calls))
    source.open()
    assert calls == ["clip.avi"]
    assert source.is_open
    frames = [frame for frame in source]
    assert [frame.index for frame in frames] == [0, 1, 2]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [5, 6, 7]


@pytest.mark.synthetic
def test_video_adapter_eof_returns_none_releases_and_stays_eof():
    capture = FakeCapture([bgr()])
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    assert source.read() is not None
    assert source.read() is None
    assert capture.release_calls == 1
    # EOF is not an error: repeated reads keep returning None.
    assert source.read() is None


@pytest.mark.synthetic
def test_video_adapter_retrieve_failure_raises_and_releases():
    capture = FakeCapture([bgr(1), bgr(2)], fail_retrieve_at=1)
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    assert source.read() is not None
    with pytest.raises(FrameReadError):
        source.read()
    assert capture.release_calls == 1
    with pytest.raises(FrameSourceClosedError):
        source.read()


@pytest.mark.synthetic
def test_video_adapter_invalid_decoded_frame_raises_and_releases():
    capture = FakeCapture([np.zeros((4, 5, 3), dtype=np.float32)])
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    with pytest.raises(FrameReadError):
        source.read()
    assert capture.release_calls == 1


def test_video_adapter_open_failure_raises_and_releases():
    capture = FakeCapture([], opened=False)
    source = VideoFileFrameSource("missing.avi", capture_factory=factory_for(capture))
    with pytest.raises(FrameSourceError):
        source.open()
    assert capture.release_calls == 1
    assert not source.is_open


def test_video_adapter_rejects_none_capture():
    source = VideoFileFrameSource("clip.avi", capture_factory=lambda path: None)
    with pytest.raises(FrameSourceError):
        source.open()


def test_video_adapter_close_is_idempotent():
    capture = FakeCapture([bgr()])
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    source.close()
    source.close()
    assert capture.release_calls == 1
    assert source.is_closed


def test_video_adapter_context_manager_opens_and_closes():
    capture = FakeCapture([bgr()])
    with VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture)) as source:
        assert source.is_open
        assert source.read() is not None
    assert capture.release_calls == 1
    assert source.is_closed


def test_video_adapter_metadata_missing_is_none_not_invented():
    source = VideoFileFrameSource(
        "clip.avi", capture_factory=factory_for(FakeCapture([]))
    )
    assert source.metadata() == {"frame_count": None, "fps": None}
    source.open()
    assert source.metadata() == {"frame_count": None, "fps": None}


def test_video_adapter_metadata_reports_available_values():
    capture = FakeCapture([bgr()], fps=25.0, frame_count=3.0)
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    assert source.metadata() == {"frame_count": 3, "fps": 25.0}


def test_video_adapter_does_not_trust_fractional_frame_count():
    capture = FakeCapture([bgr()], frame_count=2.5)
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    assert source.metadata()["frame_count"] is None


@pytest.mark.synthetic
def test_video_adapter_source_timestamps_only_when_positive():
    capture = FakeCapture(
        [bgr(), bgr(), bgr()], pos_msec=[0.0, 40.0, 80.0]
    )
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    frames = [frame for frame in source]
    assert frames[0].source_timestamp is None
    assert frames[1].source_timestamp == pytest.approx(0.04)
    assert frames[2].source_timestamp == pytest.approx(0.08)
    assert [frame.capture_timestamp for frame in frames] == sorted(
        frame.capture_timestamp for frame in frames
    )


@pytest.mark.synthetic
def test_video_adapter_indices_are_decode_order_not_metadata():
    capture = FakeCapture([bgr() for _ in range(3)], frame_count=99.0)
    source = VideoFileFrameSource("clip.avi", capture_factory=factory_for(capture))
    source.open()
    assert [frame.index for frame in source] == [0, 1, 2]
