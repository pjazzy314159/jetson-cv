"""Host-only image-sequence replay CLI (Phase 4.7B).

Replays an ordered image manifest through the runtime pipeline::

    frame source -> ROI validation -> ROI crop -> frame_stride cadence
                 -> B2 controller per slot -> classifier -> JSON report

No camera, no Jetson, no SSH. The classifier is the real SmallCNN only when
``--weights`` and ``--weights-sha256`` are supplied and verify; otherwise a
deterministic test double is used and labelled as such in the report.

Usage::

    .venv\\Scripts\\python.exe tools\\image_replay.py \
        --manifest manifest.json --roi roi.json --stride 1 --out report.json

Manifest format: a JSON array of image paths, in the intended order, e.g.
``["frames/f00.png", "frames/f01.png"]`` (relative paths resolve against the
manifest file's directory).

Optional annotated previews are written only where ``--preview-dir`` points;
the tool never writes into the repository unless asked.
"""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jetson_cv.runtime.events import (  # noqa: E402
    build_classifier_descriptor,
    portable_image_ref,
    write_jsonl,
)
from jetson_cv.runtime.frame_source import FrameReadError  # noqa: E402
from jetson_cv.runtime.image_replay import (  # noqa: E402
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
    ImageSequenceError,
    MeanIntensityTestClassifier,
    replay_exit_code,
    run_image_replay,
)
from jetson_cv.runtime.roi import ROIConfigError, load_roi_config  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(
        description="Host-only ordered image-sequence replay (no camera)."
    )
    parser.add_argument("--manifest", required=True,
                        help="JSON array of image paths in replay order")
    parser.add_argument("--roi", required=True,
                        help="ROI schema v1 JSON file")
    parser.add_argument("--stride", type=int, default=1,
                        help="frame_stride cadence (default 1: every frame)")
    parser.add_argument("--out", default="",
                        help="write the JSON report here (default: stdout)")
    parser.add_argument("--weights", default="",
                        help="optional SmallCNN weights; requires --weights-sha256")
    parser.add_argument("--weights-sha256", default="",
                        help="expected SHA-256 of the weights file")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                        help="device for the real SmallCNN (default cpu)")
    parser.add_argument("--threshold", type=float, default=127.5,
                        help="test-double mean-intensity threshold (default 127.5)")
    parser.add_argument("--preview-dir", default="",
                        help="optional directory for annotated preview PNGs")
    parser.add_argument("--events-out", default="",
                        help="optional JSONL path for structured state events")
    return parser


def load_manifest(path):
    """Return ``(resolved_paths, portable_labels)`` from a manifest file.

    ``portable_labels`` are the manifest entries exactly as authored (usually
    relative), so reports and events never contain absolute local paths.
    """
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("manifest must be a JSON array of image paths")
    if not data:
        raise ValueError("manifest is empty: at least one image path is required")
    base = os.path.dirname(os.path.abspath(path))
    resolved = []
    labels = []
    for index, entry in enumerate(data):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(
                "manifest entry %d must be a non-empty string" % (index,)
            )
        # Absolute entries are allowed as *inputs* but never become labels:
        # they are replaced by a portable ordinal + basename reference.
        labels.append(portable_image_ref(entry, index))
        resolved.append(entry if os.path.isabs(entry)
                        else os.path.join(base, entry))
    return resolved, labels


def build_classifier(args):
    """Return ``(classifier, kind, descriptor)`` for the replay.

    The real model is used only when weights verify; otherwise the
    deterministic test double is returned, and every behaviour-affecting
    parameter is recorded in the descriptor that feeds run identity.
    """
    if not args.weights:
        classifier = MeanIntensityTestClassifier(args.threshold)
        descriptor = build_classifier_descriptor(
            CLASSIFIER_TEST_DOUBLE, classifier=classifier,
            threshold=args.threshold,
        )
        return classifier, CLASSIFIER_TEST_DOUBLE, descriptor
    if not args.weights_sha256:
        raise ValueError("--weights requires --weights-sha256")
    from jetson_cv.runtime.smallcnn import load_smallcnn_classifier

    classifier = load_smallcnn_classifier(
        args.weights, args.weights_sha256, device=args.device
    )
    descriptor = build_classifier_descriptor(
        CLASSIFIER_ACTUAL, weight_sha256=args.weights_sha256,
        device=args.device,
    )
    return classifier, CLASSIFIER_ACTUAL, descriptor


def make_preview_writer(directory):
    """Return a callback that writes one annotated PNG per frame, or None."""
    if not directory:
        return None
    os.makedirs(directory, exist_ok=True)

    def write(frame, config, observations):
        import cv2
        import numpy as np

        canvas = np.array(frame.image, copy=True)
        for slot in config.slots:
            points = np.array(
                [[int(round(x * config.width)), int(round(y * config.height))]
                 for x, y in slot.polygon], dtype=np.int32)
            cv2.polylines(canvas, [points], True, (0, 255, 0), 2)
            label_x, label_y = points[0]
            cv2.putText(canvas, slot.slot_id, (int(label_x), int(label_y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                        cv2.LINE_AA)
        for observation in observations:
            bounds = observation.get("roi_bounds")
            if bounds:
                cv2.rectangle(canvas, (bounds[0], bounds[1]),
                              (bounds[2], bounds[3]), (0, 200, 255), 1)
        name = "frame_%03d.png" % (frame.index,)
        cv2.imwrite(os.path.join(directory, name), canvas)

    return write


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.stride <= 0:
            raise ValueError("--stride must be a positive integer")
        paths, labels = load_manifest(args.manifest)
        roi = load_roi_config(args.roi)
        classifier, kind, descriptor = build_classifier(args)
        report = run_image_replay(
            paths, roi, classifier,
            stride=args.stride,
            classifier_kind=kind,
            preview_writer=make_preview_writer(args.preview_dir),
            image_labels=labels,
            classifier_descriptor=descriptor,
        )
    except FrameReadError:
        # A read failure during setup is a runtime execution failure, not an
        # input-validation error (it should not be reported as exit 2).
        sys.stderr.write("error: replay could not start\n")
        return 1
    except (ValueError, ROIConfigError, OSError, ImageSequenceError) as exc:
        # Manifest shape/entries, ROI, stride, missing files: input errors.
        sys.stderr.write("error: %s\n" % (exc,))
        return 2
    except Exception as exc:  # runtime failure before any result exists
        sys.stderr.write("error: %s: %s\n" % (type(exc).__name__, exc))
        return 1

    # A partial or failed run still writes its report: earlier successful
    # observations must not be discarded just because a later image failed.
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    if args.events_out:
        write_jsonl(args.events_out, report["events"])
    return replay_exit_code(report["status"])


if __name__ == "__main__":
    sys.exit(main())
