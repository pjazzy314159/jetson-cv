"""Launch the local ROI annotation tool (Phase 4.6C; hardened in 4.6C.1).

Usage:

    .venv\\Scripts\\python.exe tools\\roi_annotator\\run.py --image path\\to\\reference.jpg

The service binds to the loopback address **only**. There is deliberately no
``--host`` option: this is a local desktop utility, so exposing it on a LAN or
public interface is not supported. No camera access, no file writes, no debug
mode, and no auto-reloader. The reference image is decoded once at startup.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from annotator import LOOPBACK_HOST, ReferenceImageError, create_app  # noqa: E402


def build_parser():
    """Return the CLI parser. It intentionally offers no host override."""
    parser = argparse.ArgumentParser(
        description=(
            "Local parking-space ROI annotation tool (reference image only, "
            "binds to 127.0.0.1)."
        )
    )
    parser.add_argument(
        "--image",
        required=True,
        help="path to the reference frame image (read-only; never modified)",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="loopback port (default 8765)"
    )
    parser.add_argument(
        "--camera-id",
        default="",
        help="optional camera id prefilled in the form (never auto-applied)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        app = create_app(args.image, camera_id_hint=args.camera_id)
    except ReferenceImageError as exc:
        sys.stderr.write("error: %s\n" % (exc,))
        return 2
    metadata = app.config["ROI_METADATA"]
    sys.stdout.write(
        "ROI annotator: %s (%dx%d)\nhttp://%s:%d/ (loopback only)\n"
        % (
            metadata["filename"],
            metadata["width"],
            metadata["height"],
            LOOPBACK_HOST,
            args.port,
        )
    )
    sys.stdout.flush()
    app.run(host=LOOPBACK_HOST, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
