"""Shared runtime exception definitions (neutral module).

``ImageSequenceError`` was historically defined in
``jetson_cv.runtime.image_replay``. It now lives here so that both
``image_replay`` (replay orchestration) and ``processor`` (shared per-frame
core) can import it without creating a replay-named dependency from the core.
The exception type, base class, and message contract are unchanged; the
``image_replay.ImageSequenceError`` import path is preserved as a
compatibility re-export.
"""

from .frame_source import FrameSourceError


class ImageSequenceError(FrameSourceError):
    """Raised when an image manifest or runtime configuration is invalid."""
