"""Frame-source contract for the live runtime foundation.

A frame source yields :class:`Frame` objects in source order. Every frame has:

- a monotonically increasing zero-based ``index`` assigned by the source,
- a BGR ``uint8`` image of shape ``(height, width, 3)``,
- a monotonic ``capture_timestamp`` (seconds, from :func:`time.monotonic` by
  default) for runtime telemetry,
- an optional ``source_timestamp`` (seconds) carried from the source. It is
  *descriptive only*: it is not trusted for ordering or cadence decisions.

Explicit EOF and error behavior
-------------------------------
``FrameSource.read()`` returns a :class:`Frame` or ``None`` at end of stream.
A failed read raises :class:`FrameReadError`; it never returns a previous
frame. Reading after :meth:`FrameSource.close` raises
:class:`FrameSourceClosedError` (a source that has reached EOF may keep
returning ``None``). Sources are context managers and ``close()`` is
idempotent, so resources are released deterministically.

Python 3.6 compatible on purpose: no dataclasses, ``typing.Protocol``, walrus
expressions, or ``from __future__ import annotations``. Keep camera-specific
imports out of this module.
"""

import math
import time

import numpy as np


class FrameSourceError(Exception):
    """Base class for frame-source failures."""


class FrameSourceClosedError(FrameSourceError):
    """Raised when reading a source that was explicitly closed."""


class FrameSourceNotOpenError(FrameSourceError):
    """Raised when reading an adapter that requires an explicit ``open()``."""


class FrameReadError(FrameSourceError):
    """Raised when a frame could not be read or decoded.

    The source must not return a stale/previous frame in this case.
    """


class FrameValidationError(ValueError):
    """Raised when an object is not a valid BGR ``uint8`` frame image."""


def validate_frame_image(image):
    """Return ``image`` as an ndarray after validating the BGR uint8 contract.

    Accepted shape is ``(height, width, 3)`` with positive dimensions and
    ``numpy.uint8`` dtype. No channel conversion or copy is performed.
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise FrameValidationError(
            "frame image must have shape (height, width, 3), got %r"
            % (arr.shape,)
        )
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise FrameValidationError(
            "frame width and height must be positive, got %dx%d"
            % (arr.shape[1], arr.shape[0])
        )
    if arr.dtype != np.uint8:
        raise FrameValidationError(
            "frame image dtype must be uint8, got %r" % (arr.dtype,)
        )
    return arr


def _as_finite_timestamp(value, name, error_type):
    if isinstance(value, bool) or isinstance(value, (str, bytes)):
        raise error_type(
            "%s must be a finite number, got %r" % (name, value)
        )
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise error_type(
            "%s must be a finite number, got %r" % (name, value)
        )
    if not math.isfinite(number):
        raise error_type("%s must be finite, got %r" % (name, value))
    return number


class Frame(object):
    """One decoded frame plus provenance timestamps.

    ``capture_timestamp`` is assigned by the source when the frame is read and
    is monotonic within a source. ``source_timestamp`` may be ``None`` when the
    source has no usable timestamp metadata; when present it is carried as-is
    and must not be assumed monotonic or accurate.
    """

    __slots__ = ("index", "image", "capture_timestamp", "source_timestamp")

    def __init__(self, index, image, capture_timestamp, source_timestamp=None):
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise FrameValidationError(
                "frame index must be a non-negative int, got %r" % (index,)
            )
        self.index = index
        self.image = validate_frame_image(image)
        self.capture_timestamp = _as_finite_timestamp(
            capture_timestamp, "capture_timestamp", FrameValidationError
        )
        if source_timestamp is None:
            self.source_timestamp = None
        else:
            self.source_timestamp = _as_finite_timestamp(
                source_timestamp, "source_timestamp", FrameValidationError
            )

    @property
    def width(self):
        return int(self.image.shape[1])

    @property
    def height(self):
        return int(self.image.shape[0])

    def __repr__(self):
        return (
            "Frame(index=%d, height=%d, width=%d, capture_timestamp=%r, "
            "source_timestamp=%r)"
            % (
                self.index,
                self.height,
                self.width,
                self.capture_timestamp,
                self.source_timestamp,
            )
        )


class FrameSource(object):
    """Abstract frame source with an explicit lifecycle.

    Subclasses implement :meth:`read` and release resources in
    :meth:`_release`. ``read`` must return ``None`` at EOF, raise
    :class:`FrameReadError` on failure, and never repeat a previous frame.
    """

    def __init__(self, clock=None):
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        self._clock = time.monotonic if clock is None else clock
        self._closed = False

    @property
    def is_closed(self):
        return self._closed

    def open(self):
        """Validate the source is usable; adapters with resources override this."""
        self._ensure_open()

    def read(self):
        """Return the next :class:`Frame`, ``None`` at EOF, or raise."""
        raise NotImplementedError("FrameSource.read() must be implemented")

    def close(self):
        """Release resources. Safe to call more than once."""
        if not self._closed:
            self._closed = True
            self._release()

    def _release(self):
        """Hook for subclasses; called exactly once by :meth:`close`."""

    def _ensure_open(self):
        if self._closed:
            raise FrameSourceClosedError("frame source is closed")

    def _capture_time(self):
        return _as_finite_timestamp(
            self._clock(), "capture_timestamp", FrameSourceError
        )

    def __iter__(self):
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
