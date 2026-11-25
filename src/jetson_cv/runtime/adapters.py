"""Deterministic non-camera frame-source adapters.

``InMemoryFrameSource`` serves a fixed sequence of BGR arrays and is intended
for unit tests and replay-style experiments. ``VideoFileFrameSource`` decodes
a video file with OpenCV, importing ``cv2`` lazily inside :meth:`open` so that
importing this module never needs OpenCV.

The Jetson CSI/GStreamer camera adapter lives in
``jetson_cv.runtime.csi`` (``CsiCameraFrameSource``); this module stays
camera-free. No timestamps or frame rates are
invented: when OpenCV does not report usable metadata, the corresponding value
is ``None``.
"""

import math

from .frame_source import (
    Frame,
    FrameReadError,
    FrameSource,
    FrameSourceClosedError,
    FrameSourceError,
    FrameSourceNotOpenError,
    FrameValidationError,
    validate_frame_image,
)

# OpenCV property ids (stable public values). They are duplicated here so a
# mocked capture can be used without importing cv2. The lazy import in
# ``VideoFileFrameSource.open`` still uses the real library.
_CAP_PROP_POS_MSEC = 0
_CAP_PROP_FPS = 5
_CAP_PROP_FRAME_COUNT = 7
_PROPERTY_IDS = {
    "pos_msec": _CAP_PROP_POS_MSEC,
    "fps": _CAP_PROP_FPS,
    "frame_count": _CAP_PROP_FRAME_COUNT,
}


class InMemoryFrameSource(FrameSource):
    """Serve a fixed sequence of BGR uint8 arrays in order.

    Indices are owned by the source and start at 0. Optional
    ``source_timestamps`` (seconds) are carried per frame; ``None`` entries mean
    "no source timestamp". ``clock`` is injectable for deterministic capture
    timestamps in tests.

    The sequence is materialized, validated, and **snapshotted** eagerly, so an
    invalid image fails at construction and later caller mutation of an input
    array cannot change replay data. Indices are owned by the source and start
    at 0. Optional ``source_timestamps`` (seconds) are copied and carried per
    frame; ``None`` entries mean "no source timestamp". ``clock`` is injectable
    for deterministic capture timestamps in tests.
    """

    def __init__(self, images, source_timestamps=None, clock=None):
        FrameSource.__init__(self, clock=clock)
        self._images = [
            validate_frame_image(image).copy() for image in images
        ]
        if source_timestamps is None:
            self._source_timestamps = [None] * len(self._images)
        else:
            timestamps = list(source_timestamps)
            if len(timestamps) != len(self._images):
                raise ValueError(
                    "source_timestamps length %d does not match image count %d"
                    % (len(timestamps), len(self._images))
                )
            self._source_timestamps = timestamps
        self._position = 0

    def __len__(self):
        return len(self._images)

    def read(self):
        self._ensure_open()
        if self._position >= len(self._images):
            return None
        index = self._position
        frame = Frame(
            index,
            self._images[index],
            self._capture_time(),
            self._source_timestamps[index],
        )
        self._position += 1
        return frame


def _finite_float(value):
    """Return ``value`` as a finite float, or ``None`` when unusable."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


class VideoFileFrameSource(FrameSource):
    """OpenCV video-file adapter with explicit ``open``/``close``.

    ``open()`` is required before the first read. The capture is created by
    ``capture_factory(path)`` when supplied (used by tests), otherwise by
    ``cv2.VideoCapture(str(path))`` imported lazily at that moment.

    Decoding uses ``grab()`` then ``retrieve()`` so failure modes are explicit:

    - ``grab()`` returning false means end of stream: :meth:`read` returns
      ``None`` and releases the capture.
    - ``retrieve()`` failing (or returning a non-BGR image) raises
      :class:`FrameReadError`; the capture is released and no stale frame is
      returned.
    - Any other exception during a read also releases the capture.

    ``source_timestamp`` is derived from ``CAP_PROP_POS_MSEC`` only when the
    value is positive and finite; otherwise it is ``None``. Frame indices are
    assigned by this adapter in decode order, never from file metadata.
    """

    def __init__(self, path, capture_factory=None, clock=None):
        FrameSource.__init__(self, clock=clock)
        if capture_factory is not None and not callable(capture_factory):
            raise TypeError("capture_factory must be callable or None")
        self._path = path
        self._capture_factory = capture_factory
        self._capture = None
        self._next_index = 0
        self._eof = False
        self._metadata = {"frame_count": None, "fps": None}

    @property
    def is_open(self):
        return self._capture is not None

    @property
    def path(self):
        return self._path

    def open(self):
        self._ensure_open()
        if self._capture is not None:
            return
        if self._capture_factory is None:
            try:
                import cv2
            except ImportError as exc:
                raise FrameSourceError(
                    "OpenCV is required to read video files: %s" % (exc,)
                )
            capture = cv2.VideoCapture(str(self._path))
        else:
            capture = self._capture_factory(str(self._path))
        if capture is None:
            raise FrameSourceError(
                "video capture factory returned None for %r" % (self._path,)
            )
        is_opened = getattr(capture, "isOpened", None)
        opened = True if is_opened is None else bool(is_opened())
        if not opened:
            release = getattr(capture, "release", None)
            if release is not None:
                release()
            raise FrameSourceError(
                "could not open video source %r" % (self._path,)
            )
        self._capture = capture
        self._metadata = {
            "frame_count": self._read_frame_count(capture),
            "fps": self._read_fps(capture),
        }

    def read(self):
        if self._eof:
            return None
        self._ensure_open()
        if self._capture is None:
            raise FrameSourceNotOpenError(
                "video source is not open; call open() before read()"
            )
        capture = self._capture
        try:
            if not capture.grab():
                self._eof = True
                self.close()
                return None
            ok, image = capture.retrieve()
            if not ok or image is None:
                raise FrameReadError(
                    "failed to decode frame index %d from %r"
                    % (self._next_index, self._path)
                )
            try:
                frame = Frame(
                    self._next_index,
                    image,
                    self._capture_time(),
                    self._read_source_timestamp(capture),
                )
            except FrameValidationError as exc:
                raise FrameReadError(
                    "decoded frame index %d is invalid: %s"
                    % (self._next_index, exc)
                )
            self._next_index += 1
            return frame
        except BaseException:
            self.close()
            raise

    def metadata(self):
        """Return reported metadata; ``None`` values mean "not available"."""
        return dict(self._metadata)

    def _release(self):
        capture = self._capture
        self._capture = None
        if capture is not None:
            release = getattr(capture, "release", None)
            if release is not None:
                release()

    def _get_property(self, capture, name):
        get = getattr(capture, "get", None)
        if get is None:
            return None
        try:
            return get(_PROPERTY_IDS[name])
        except Exception:
            return None

    def _read_frame_count(self, capture):
        value = _finite_float(self._get_property(capture, "frame_count"))
        if value is None or value <= 0 or not value.is_integer():
            return None
        return int(value)

    def _read_fps(self, capture):
        value = _finite_float(self._get_property(capture, "fps"))
        if value is None or value <= 0:
            return None
        return value

    def _read_source_timestamp(self, capture):
        value = _finite_float(self._get_property(capture, "pos_msec"))
        if value is None or value <= 0:
            return None
        return value / 1000.0
