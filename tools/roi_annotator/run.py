"""Launch the local ROI annotation tool (Phase 4.6C).

Usage:

    .venv\\Scripts\\python.exe tools\\roi_annotator\\run.py --image path\\to\\reference.jpg

Binds to 127.0.0.1 only. No camera, no file writes, no debug mode, no
auto-reloader. The reference image is decoded once at startup.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from annotator import ReferenceImageError, create_app  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(
        description="Local parking-space ROI annotation tool (reference image only)."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="path to the reference frame image (read-only; never modified)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (default 127.0.0.1; keep it local)",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="bind port (default 8765)"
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
        "ROI annotator: %s (%dx%d)\nhttp://%s:%d/\n"
        % (
            metadata["filename"],
            metadata["width"],
            metadata["height"],
            args.host,
            args.port,
        )
    )
    sys.stdout.flush()
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
