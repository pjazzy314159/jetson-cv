"""CSI/GStreamer camera adapter for the Jetson Nano (Phase 4.5A).

``CsiCameraFrameSource`` is a :class:`FrameSource` that reads BGR ``uint8``
frames from a Jetson CSI camera through ``nvarguscamerasrc``. It follows the
same lifecycle and error contract as
:class:`jetson_cv.runtime.adapters.VideoFileFrameSource` with one deliberate
difference: a live camera has no end of stream, so a failed read is always a
:class:`FrameReadError` (never ``None``), the capture is released, and the
source is closed. There is no silent reconnect and no silent retry; the
caller reopens the camera by constructing a new source.

GStreamer queueing is bounded in the pipeline itself
(``appsink max-buffers=1 drop=true sync=false``) so no stale frame can
accumulate in the sink. No Python producer thread or extra queue is used;
downstream scheduling stays a separate milestone.

OpenCV is imported lazily inside :meth:`CsiCameraFrameSource.open` only, so
importing this module never needs OpenCV and never opens a camera. Tests
inject a ``capture_factory`` and never touch Jetson hardware.

Python 3.6 compatible on purpose: no dataclasses, ``typing.Protocol``,
walrus expressions, f-strings, or ``from __future__ import annotations``.
"""

from .frame_source import (
    Frame,
    FrameReadError,
    FrameSource,
    FrameSourceClosedError,
    FrameSourceError,
    FrameSourceNotOpenError,
    FrameValidationError,
)

_DEFAULT_SENSOR_ID = 0
_DEFAULT_CAPTURE_WIDTH = 1280
_DEFAULT_CAPTURE_HEIGHT = 720
_DEFAULT_DISPLAY_WIDTH = 1280
_DEFAULT_DISPLAY_HEIGHT = 720
_DEFAULT_FRAMERATE = 30
_DEFAULT_FLIP_METHOD = 0

_MAX_DIMENSION = 8192
_MAX_FRAMERATE = 120
_MAX_FLIP_METHOD = 7


def _validate_int(name, value, minimum, maximum):
    """Return ``value`` after strict integer range validation."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "%s must be an integer in [%d, %d], got %r"
            % (name, minimum, maximum, value)
        )
    if value < minimum or value > maximum:
        raise ValueError(
            "%s must be an integer in [%d, %d], got %r"
            % (name, minimum, maximum, value)
        )
    return value


def build_csi_pipeline(
    sensor_id=_DEFAULT_SENSOR_ID,
    capture_width=_DEFAULT_CAPTURE_WIDTH,
    capture_height=_DEFAULT_CAPTURE_HEIGHT,
    display_width=_DEFAULT_DISPLAY_WIDTH,
    display_height=_DEFAULT_DISPLAY_HEIGHT,
    framerate=_DEFAULT_FRAMERATE,
    flip_method=_DEFAULT_FLIP_METHOD,
):
    """Build a Jetson CSI ``nvarguscamerasrc`` pipeline string.

    All arguments are validated strictly; any out-of-range value raises
    :class:`ValueError`. The appsink is bounded (``max-buffers=1``,
    ``drop=true``, ``sync=false``) so a slow reader drops stale frames in
    GStreamer instead of accumulating a queue. Output is BGR ``uint8``.
    """
    sensor_id = _validate_int("sensor_id", sensor_id, 0, 255)
    capture_width = _validate_int(
        "capture_width", capture_width, 1, _MAX_DIMENSION
    )
    capture_height = _validate_int(
        "capture_height", capture_height, 1, _MAX_DIMENSION
    )
    display_width = _validate_int(
        "display_width", display_width, 1, _MAX_DIMENSION
    )
    display_height = _validate_int(
        "display_height", display_height, 1, _MAX_DIMENSION
    )
    framerate = _validate_int("framerate", framerate, 1, _MAX_FRAMERATE)
    flip_method = _validate_int("flip_method", flip_method, 0, _MAX_FLIP_METHOD)
    return (
        "nvarguscamerasrc sensor-id=%d ! "
        "video/x-raw(memory:NVMM), width=%d, height=%d, framerate=%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=%d, height=%d, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
        % (
            sensor_id,
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )


class CsiCameraFrameSource(FrameSource):
    """CSI camera source with explicit ``open()``/``close()``.

    Configuration is validated eagerly in the constructor. ``open()`` builds
    the pipeline with :func:`build_csi_pipeline` and creates the capture via
    ``capture_factory(pipeline)`` when supplied (used by tests), otherwise via
    ``cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)`` imported lazily at that
    moment. The GStreamer backend flag is mandatory for pipeline strings;
    the factory seam receives only the pipeline string.

    Read semantics: there is no EOF on a live camera. ``read()`` returns the
    next :class:`Frame` with a source-owned monotonically increasing index
    and a monotonic ``capture_timestamp``; ``source_timestamp`` is always
    ``None`` (no source timestamps are fabricated). A failed or invalid read
    raises :class:`FrameReadError`, releases the capture, and closes the
    source; an ordinary exception raised by the capture is converted to
    :class:`FrameReadError` with the original chained as the cause
    (``KeyboardInterrupt``/``SystemExit`` still propagate unchanged after
    cleanup). The previous frame is never returned. Reading before ``open()``
    raises :class:`FrameSourceNotOpenError`; reading after ``close()`` raises
    :class:`FrameSourceClosedError`. ``open()`` on an already-open source is
    a no-op (the factory is called once); reopening a closed source requires
    a new instance.
    """

    def __init__(
        self,
        sensor_id=_DEFAULT_SENSOR_ID,
        capture_width=_DEFAULT_CAPTURE_WIDTH,
        capture_height=_DEFAULT_CAPTURE_HEIGHT,
        display_width=_DEFAULT_DISPLAY_WIDTH,
        display_height=_DEFAULT_DISPLAY_HEIGHT,
        framerate=_DEFAULT_FRAMERATE,
        flip_method=_DEFAULT_FLIP_METHOD,
        capture_factory=None,
        clock=None,
    ):
        FrameSource.__init__(self, clock=clock)
        if capture_factory is not None and not callable(capture_factory):
            raise TypeError("capture_factory must be callable or None")
        self._sensor_id = _validate_int("sensor_id", sensor_id, 0, 255)
        self._capture_width = _validate_int(
            "capture_width", capture_width, 1, _MAX_DIMENSION
        )
        self._capture_height = _validate_int(
            "capture_height", capture_height, 1, _MAX_DIMENSION
        )
        self._display_width = _validate_int(
            "display_width", display_width, 1, _MAX_DIMENSION
        )
        self._display_height = _validate_int(
            "display_height", display_height, 1, _MAX_DIMENSION
        )
        self._framerate = _validate_int(
            "framerate", framerate, 1, _MAX_FRAMERATE
        )
        self._flip_method = _validate_int(
            "flip_method", flip_method, 0, _MAX_FLIP_METHOD
        )
        self._capture_factory = capture_factory
        self._pipeline = build_csi_pipeline(
            sensor_id=self._sensor_id,
            capture_width=self._capture_width,
            capture_height=self._capture_height,
            display_width=self._display_width,
            display_height=self._display_height,
            framerate=self._framerate,
            flip_method=self._flip_method,
        )
        self._capture = None
        self._open_cleanup_error = None
        self._next_index = 0

    @property
    def is_open(self):
        return self._capture is not None

    @property
    def pipeline(self):
        return self._pipeline

    @property
    def sensor_id(self):
        return self._sensor_id

    @property
    def display_size(self):
        return (self._display_width, self._display_height)

    def open(self):
        self._ensure_open()
        if self._open_cleanup_error is not None:
            raise FrameSourceError(
                "cannot reopen CSI source after failed startup cleanup"
            ) from self._open_cleanup_error
        if self._capture is not None:
            return
        try:
            if self._capture_factory is None:
                import cv2
                capture = cv2.VideoCapture(self._pipeline, cv2.CAP_GSTREAMER)
            else:
                capture = self._capture_factory(self._pipeline)
        except FrameSourceError:
            raise
        except Exception as exc:
            raise FrameSourceError(
                "could not create CSI capture (sensor %d): %s"
                % (self._sensor_id, exc)
            ) from exc
        if capture is None:
            raise FrameSourceError(
                "CSI capture factory returned None for sensor %d"
                % (self._sensor_id,)
            )
        try:
            try:
                is_opened = getattr(capture, "isOpened", None)
                opened = is_opened is None or bool(is_opened())
            except Exception as exc:
                raise FrameSourceError(
                    "could not query CSI camera state (sensor %d): %s"
                    % (self._sensor_id, exc)
                ) from exc
            if not opened:
                raise FrameSourceError(
                    "could not open CSI camera (sensor %d)" % (self._sensor_id,)
                )
        except BaseException as primary:
            try:
                release = getattr(capture, "release", None)
                if release is not None:
                    release()
            except BaseException as cleanup:
                primary.cleanup_error = cleanup
                self._open_cleanup_error = cleanup
            raise
        self._capture = capture

    def read(self):
        self._ensure_open()
        if self._capture is None:
            raise FrameSourceNotOpenError(
                "CSI camera is not open; call open() before read()"
            )
        capture = self._capture
        try:
            try:
                ok, image = capture.read()
            except FrameReadError:
                raise
            except Exception as exc:
                raise FrameReadError(
                    "failed to read frame index %d from CSI sensor %d: %s"
                    % (self._next_index, self._sensor_id, exc)
                ) from exc
            if not ok or image is None:
                raise FrameReadError(
                    "failed to read frame index %d from CSI sensor %d"
                    % (self._next_index, self._sensor_id)
                )
            try:
                frame = Frame(
                    self._next_index, image, self._capture_time(), None
                )
            except FrameValidationError as exc:
                raise FrameReadError(
                    "decoded CSI frame index %d is invalid: %s"
                    % (self._next_index, exc)
                )
            self._next_index += 1
            return frame
        except BaseException:
            self.close()
            raise

    def _release(self):
        if self._open_cleanup_error is not None:
            # Report the failed release to the lifecycle owner without retrying it.
            cleanup = self._open_cleanup_error
            self._open_cleanup_error = None
            raise cleanup
        capture = self._capture
        self._capture = None
        if capture is not None:
            release = getattr(capture, "release", None)
            if release is not None:
                release()
