"""CSI/GStreamer adapter tests using a mocked capture object.

No CSI camera, GStreamer pipeline, Jetson packages, or physical hardware is
required. Images are SYNTHETIC_TEST_FIXTURE arrays.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jetson_cv.runtime.csi import (
    CsiCameraFrameSource,
    build_csi_pipeline,
)
from jetson_cv.runtime.frame_source import (
    FrameReadError,
    FrameSourceClosedError,
    FrameSourceError,
    FrameSourceNotOpenError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_DEFAULT_PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv flip-method=0 ! "
    "video/x-raw, width=1280, height=720, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "appsink max-buffers=1 drop=true sync=false"
)


def bgr(value=0, height=4, width=5):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame."""
    return np.full((height, width, 3), value, dtype=np.uint8)


class FakeCapture(object):
    """Minimal read()-based capture with scripted failure modes."""

    def __init__(
        self,
        images,
        opened=True,
        fail_read_at=None,
        raise_at=None,
        invalid_at=None,
    ):
        self.images = list(images)
        self._opened = opened
        self.position = 0
        self.release_calls = 0
        self.read_calls = 0
        self.fail_read_at = fail_read_at
        self.raise_at = raise_at
        self.invalid_at = invalid_at

    def isOpened(self):
        return self._opened and self.release_calls == 0

    def read(self):
        self.read_calls += 1
        if self.raise_at is not None and self.position == self.raise_at:
            raise RuntimeError("simulated capture fault")
        if self.fail_read_at is not None and self.position >= self.fail_read_at:
            return False, None
        if self.position >= len(self.images):
            return False, None
        if self.invalid_at is not None and self.position == self.invalid_at:
            image = np.zeros((2, 2, 3), dtype=np.float32)
        else:
            image = self.images[self.position]
        self.position += 1
        return True, image

    def release(self):
        self.release_calls += 1


def factory_for(capture, pipelines=None):
    def factory(pipeline):
        if pipelines is not None:
            pipelines.append(pipeline)
        return capture

    return factory


def test_pipeline_defaults_match_known_good_jetson_pipeline():
    assert build_csi_pipeline() == EXPECTED_DEFAULT_PIPELINE


def test_pipeline_custom_configuration_is_rendered():
    pipeline = build_csi_pipeline(
        sensor_id=1,
        capture_width=640,
        capture_height=480,
        display_width=320,
        display_height=240,
        framerate=15,
        flip_method=2,
    )
    assert "sensor-id=1" in pipeline
    assert "width=640, height=480, framerate=15/1" in pipeline
    assert "flip-method=2" in pipeline
    assert "width=320, height=240, format=BGRx" in pipeline
    assert "format=BGR ! appsink max-buffers=1 drop=true sync=false" in pipeline


@pytest.mark.parametrize("name,value", [
    ("sensor_id", -1),
    ("sensor_id", True),
    ("sensor_id", "0"),
    ("capture_width", 0),
    ("capture_height", 0),
    ("display_width", 0),
    ("display_height", -3),
    ("framerate", 0),
    ("framerate", 121),
    ("flip_method", -1),
    ("flip_method", 8),
    ("flip_method", 1.5),
])
def test_pipeline_rejects_invalid_configuration(name, value):
    kwargs = {
        "sensor_id": 0,
        "capture_width": 1280,
        "capture_height": 720,
        "display_width": 640,
        "display_height": 480,
        "framerate": 30,
        "flip_method": 0,
    }
    kwargs[name] = value
    with pytest.raises(ValueError):
        build_csi_pipeline(**kwargs)


def test_constructor_validates_eagerly_and_rejects_bad_factory():
    with pytest.raises(ValueError):
        CsiCameraFrameSource(sensor_id=-1)
    with pytest.raises(TypeError):
        CsiCameraFrameSource(capture_factory="not-callable")


def test_construction_does_not_open_camera():
    pipelines = []
    source = CsiCameraFrameSource(capture_factory=factory_for(
        FakeCapture([bgr()]), pipelines))
    assert pipelines == []
    assert not source.is_open
    source.close()


def test_import_does_not_require_opencv():
    script = (
        "import sys; sys.modules['cv2'] = None;"
        "from jetson_cv.runtime import csi;"
        "assert sys.modules.get('cv2') is None;"
        "print(csi.build_csi_pipeline(sensor_id=0)[:20])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "nvarguscamerasrc" in completed.stdout


def test_open_uses_pipeline_and_repeated_open_is_noop():
    capture = FakeCapture([bgr()])
    pipelines = []
    source = CsiCameraFrameSource(
        display_width=640,
        display_height=480,
        capture_factory=factory_for(capture, pipelines),
    )
    source.open()
    source.open()
    assert pipelines == [source.pipeline]
    assert pipelines[0] == build_csi_pipeline(
        display_width=640, display_height=480
    )
    assert source.is_open
    source.close()


def test_open_failure_raises_and_releases():
    capture = FakeCapture([], opened=False)
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    with pytest.raises(FrameSourceError):
        source.open()
    assert capture.release_calls == 1
    assert not source.is_open
    source.close()


def test_open_rejects_none_capture():
    source = CsiCameraFrameSource(capture_factory=lambda pipeline: None)
    with pytest.raises(FrameSourceError):
        source.open()


def test_read_before_open_raises_not_open():
    source = CsiCameraFrameSource(
        capture_factory=factory_for(FakeCapture([bgr()]))
    )
    with pytest.raises(FrameSourceNotOpenError):
        source.read()
    source.close()


@pytest.mark.synthetic
def test_successful_reads_have_dimensions_dtype_order_and_timestamps():
    images = [bgr(5, height=6, width=7), bgr(6, height=6, width=7)]
    clock = iter([10.0, 10.25])
    source = CsiCameraFrameSource(
        display_width=7,
        display_height=6,
        capture_factory=factory_for(FakeCapture(images)),
        clock=lambda: next(clock),
    )
    source.open()
    first = source.read()
    second = source.read()
    assert (first.height, first.width) == (6, 7)
    assert first.image.dtype == np.uint8
    assert [first.index, second.index] == [0, 1]
    assert int(first.image[0, 0, 0]) == 5
    assert int(second.image[0, 0, 0]) == 6
    assert first.capture_timestamp == pytest.approx(10.0)
    assert second.capture_timestamp == pytest.approx(10.25)
    assert first.source_timestamp is None
    assert second.source_timestamp is None
    source.close()


@pytest.mark.synthetic
def test_capture_timestamps_are_monotonic_by_default():
    capture = FakeCapture([bgr(), bgr(), bgr()])
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    stamps = [source.read().capture_timestamp for _ in range(3)]
    assert stamps == sorted(stamps)
    assert all(np.isfinite(stamps))
    source.close()


def test_failed_read_raises_no_stale_frame_and_closes():
    capture = FakeCapture([bgr(1)], fail_read_at=1)
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    assert source.read() is not None
    with pytest.raises(FrameReadError):
        source.read()
    assert capture.release_calls == 1
    # No stale-frame fallback: the failed read raised, and the closed
    # source refuses further reads instead of repeating the first frame.
    with pytest.raises(FrameSourceClosedError):
        source.read()


def test_invalid_decoded_frame_raises_and_releases():
    capture = FakeCapture([bgr()], invalid_at=0)
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    with pytest.raises(FrameReadError):
        source.read()
    assert capture.release_calls == 1
    assert source.is_closed


def test_unexpected_capture_exception_becomes_frame_read_error():
    capture = FakeCapture([bgr()], raise_at=0)
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    with pytest.raises(FrameReadError) as exc_info:
        source.read()
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert capture.release_calls == 1
    assert source.is_closed
    with pytest.raises(FrameSourceClosedError):
        source.read()


def test_open_releases_capture_when_is_opened_raises():
    capture = FakeCapture([bgr()])
    def bad_is_opened():
        raise RuntimeError("state query fault")
    capture.isOpened = bad_is_opened
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    with pytest.raises(FrameSourceError) as exc_info:
        source.open()
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert capture.release_calls == 1
    assert not source.is_open
    source.close()


@pytest.mark.parametrize("probe_error", [None, RuntimeError, KeyboardInterrupt, SystemExit])
def test_open_preserves_primary_error_when_release_fails(probe_error):
    capture = FakeCapture([], opened=False)
    primary = probe_error("probe failed") if probe_error else None
    cleanup = RuntimeError("release failed")

    def is_opened():
        if primary is not None:
            raise primary
        return False

    def release():
        capture.release_calls += 1
        raise cleanup

    capture.isOpened = is_opened
    capture.release = release
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    expected = probe_error if probe_error in (KeyboardInterrupt, SystemExit) else FrameSourceError
    with pytest.raises(expected) as result:
        source.open()
    if expected is FrameSourceError:
        assert result.value.__cause__ is primary
    else:
        assert result.value is primary
    assert result.value.cleanup_error is cleanup
    assert not source.is_open
    with pytest.raises(FrameSourceError, match="failed startup cleanup"):
        source.open()
    with pytest.raises(RuntimeError, match="release failed") as close:
        source.close()
    assert close.value is cleanup
    source.close()
    assert capture.release_calls == 1
    assert source.is_closed


def test_read_after_close_raises_closed():
    capture = FakeCapture([bgr()])
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    source.close()
    with pytest.raises(FrameSourceClosedError):
        source.read()


def test_reopen_after_close_is_refused():
    capture = FakeCapture([bgr()])
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    source.close()
    with pytest.raises(FrameSourceClosedError):
        source.open()
    assert capture.release_calls == 1


def test_close_is_idempotent():
    capture = FakeCapture([bgr()])
    source = CsiCameraFrameSource(capture_factory=factory_for(capture))
    source.open()
    source.close()
    source.close()
    assert capture.release_calls == 1
    assert source.is_closed


def test_context_manager_opens_and_closes():
    capture = FakeCapture([bgr()])
    with CsiCameraFrameSource(
        capture_factory=factory_for(capture)
    ) as source:
        assert source.is_open
        assert source.read() is not None
    assert capture.release_calls == 1
    assert source.is_closed


def test_sensor_id_is_reported():
    source = CsiCameraFrameSource(
        sensor_id=2, capture_factory=factory_for(FakeCapture([bgr()]))
    )
    assert source.sensor_id == 2
    assert "sensor-id=2" in source.pipeline
    source.close()
