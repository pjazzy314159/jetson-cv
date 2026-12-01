"""Bounded continuous-CSI smoke test (Phase 4.7A). Runs on the Nano only.

Exercises the continuous acquisition path end to end::

    CsiCameraFrameSource -> AcquisitionWorker -> LatestFrameMailbox (cap 1)
                         -> consumer loop (this process)

It acquires a bounded number of frames, consumes them through the mailbox
(optionally with a deliberate consumer delay so overwrite behaviour is
measurable), prints one JSON telemetry object to stdout, and exits non-zero on
camera open failure, read failure, or an unclean shutdown.

It never writes image frames, never creates ROI configuration, and never runs
SmallCNN or B2 inference.

Usage on the Nano::

    PYTHONPATH=<repo>/src python3.6 tools/csi_live_smoke.py --frames 300

Exit codes: 0 = all requested frames acquired and clean shutdown; 1 = runtime
failure (open/read/lifecycle); 2 = invalid arguments.
"""

import argparse
import json
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jetson_cv.runtime.live import AcquisitionWorker  # noqa: E402
from jetson_cv.runtime.mailbox import LatestFrameMailbox  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(
        description="Bounded continuous CSI acquisition smoke test (Nano only)."
    )
    parser.add_argument("--frames", type=int, default=300,
                        help="frames to acquire before stopping (default 300)")
    parser.add_argument("--consumer-delay-ms", type=int, default=0,
                        help="sleep after each consumed frame to force mailbox "
                             "overwrites (default 0)")
    parser.add_argument("--max-seconds", type=float, default=120.0,
                        help="wall-clock safety bound for the whole run")
    parser.add_argument("--join-timeout", type=float, default=10.0,
                        help="seconds to wait for the producer to stop")
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--capture-width", type=int, default=1280)
    parser.add_argument("--capture-height", type=int, default=720)
    parser.add_argument("--framerate", type=int, default=30)
    parser.add_argument("--flip-method", type=int, default=0)
    return parser


def _validate(args):
    if args.frames <= 0:
        raise ValueError("--frames must be a positive integer")
    if args.consumer_delay_ms < 0:
        raise ValueError("--consumer-delay-ms must be >= 0")
    if args.max_seconds <= 0:
        raise ValueError("--max-seconds must be > 0")
    if args.join_timeout <= 0:
        raise ValueError("--join-timeout must be > 0")


def default_source_factory(args):
    from jetson_cv.runtime.csi import CsiCameraFrameSource

    return CsiCameraFrameSource(
        sensor_id=args.sensor_id,
        capture_width=args.capture_width,
        capture_height=args.capture_height,
        display_width=args.capture_width,
        display_height=args.capture_height,
        framerate=args.framerate,
        flip_method=args.flip_method,
    )


def run_smoke(args, source_factory=None):
    """Run the bounded acquisition/consumption loop.

    Returns ``(exit_code, report_dict)``. ``source_factory`` is injectable so
    host tests can drive the loop with a fake source.
    """
    _validate(args)
    factory = source_factory or default_source_factory
    mailbox = LatestFrameMailbox()
    report = {
        "target_frames": args.frames,
        "consumer_delay_ms": args.consumer_delay_ms,
        "frames_acquired": 0,
        "frames_consumed": 0,
        "frames_overwritten": 0,
        "buffer_depth": 0,
        "buffer_max_depth": 0,
        "read_failures": 0,
        "elapsed_seconds": None,
        "capture_interval_mean": None,
        "capture_interval_min": None,
        "capture_interval_max": None,
        "capture_interval_count": 0,
        "last_frame_index": None,
        "last_capture_timestamp": None,
        "stop_timed_out": False,
        "stopped_cleanly": False,
        "error": None,
        "status": "NOT_RUN",
    }

    worker = None
    source = None
    started = time.monotonic()
    try:
        try:
            source = factory(args)
        except Exception as exc:
            report["error"] = "source_create: %s" % (exc,)
            report["status"] = "FAIL"
            return 1, report
        worker = AcquisitionWorker(source, mailbox=mailbox)
        try:
            worker.start()
        except Exception as exc:
            report["error"] = "source_open: %s" % (exc,)
            report["status"] = "FAIL"
            return 1, report

        deadline = started + args.max_seconds
        delay = args.consumer_delay_ms / 1000.0
        while time.monotonic() < deadline:
            frame = mailbox.consume(0.05)
            if frame is not None:
                # Touch the image so a broken buffer cannot go unnoticed.
                if frame.image.shape[0] <= 0 or frame.image.shape[1] <= 0:
                    report["error"] = "invalid frame shape"
                    report["status"] = "FAIL"
                    return 1, report
                if delay:
                    time.sleep(delay)
            snap = worker.snapshot()
            if snap["frames_read"] >= args.frames:
                break
            if not snap["running"]:
                break
        else:
            report["error"] = "max_seconds exceeded before target frames"

        stopped_cleanly = worker.stop(timeout=args.join_timeout)
        # Drain one pending frame so consumption accounting is complete.
        drained = mailbox.consume(0)
        if drained is not None:
            report["drained_pending_frame"] = True

        snap = worker.snapshot()
        report.update({
            "frames_acquired": snap["frames_read"],
            "frames_consumed": snap["frames_consumed"],
            "frames_overwritten": snap["frames_overwritten"],
            "buffer_depth": snap["buffer_depth"],
            "buffer_max_depth": snap["buffer_max_depth"],
            "read_failures": snap["read_failures"],
            "elapsed_seconds": time.monotonic() - started,
            "capture_interval_mean": snap["capture_interval_mean"],
            "capture_interval_min": snap["capture_interval_min"],
            "capture_interval_max": snap["capture_interval_max"],
            "capture_interval_count": snap["capture_interval_count"],
            "last_frame_index": snap["last_frame_index"],
            "last_capture_timestamp": snap["last_capture_timestamp"],
            "stop_timed_out": snap["stop_timed_out"],
            "stopped_cleanly": bool(stopped_cleanly),
            "worker_elapsed_seconds": snap["elapsed_seconds"],
        })
        if snap["last_error"]:
            report["error"] = snap["last_error"]
        if not stopped_cleanly:
            if not report["error"]:
                report["error"] = "producer did not stop within %.1fs" % (
                    args.join_timeout,)
        if report["frames_acquired"] < args.frames:
            report["status"] = "FAIL"
            if not report["error"]:
                report["error"] = (
                    "acquired %d of %d requested frames"
                    % (report["frames_acquired"], args.frames)
                )
            return 1, report
        if report["read_failures"] or not stopped_cleanly:
            report["status"] = "FAIL"
            return 1, report
        report["status"] = "PASS"
        return 0, report
    finally:
        if worker is not None and worker.running:
            worker.stop(timeout=args.join_timeout)


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        _validate(args)
    except SystemExit:
        # argparse already explained the problem on stderr (exit code 2).
        raise
    except ValueError as exc:
        report = {
            "status": "NOT_RUN",
            "error": "arguments: %s" % (exc,),
            "frames_acquired": 0,
            "frames_consumed": 0,
            "frames_overwritten": 0,
            "read_failures": 0,
        }
        json.dump(report, sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write("\n")
        return 2
    exit_code, report = run_smoke(args)
    json.dump(report, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
