"""Bounded Nano offline conformance for Phase 4.3 (RUN ON NANO ONLY).

Status: PREDECLARED, NOT RUN. Jetson was unreachable from the Windows dev host
(Tailscale starting, SSH to jetson-ts and jetson-home timed out), so no Nano
execution has occurred. This script records the exact procedure and sample
selection to be executed when access is restored. Do not edit the selection
after the first run; record any deviation as a protocol violation.

What it does (read-only except for stdout JSON):
  1. Records board identity, Python, torch/CUDA, cv2, numpy versions.
  2. Verifies SHA-256 of /home/pjazzy/cls_full.pt and /home/pjazzy/nano_replay.py.
  3. Verifies the frozen B2 configuration (thr 12.0, audit 8).
  4. Loads /home/pjazzy/full_days.json + /home/pjazzy/frozen_full.json.
  5. Selects a small deterministic sample (see SAMPLE_SELECTION below).
  6. For each selected per-slot sequence, runs reference nano_replay.run_policy
     (B2) and the new runtime (smallcnn adapter + B2SlotController) on identical
     chronological crops, comparing signals, tensors, predictions, invocation
     decisions, states, change scores, reasons, and audit counters.
  7. Runs a deterministic audit-control sequence (one repeated crop) through
     both implementations to guarantee periodic-audit coverage.
  8. Prints a JSON report to stdout. No accuracy/F1/benchmark is computed.

Failure semantics: ``--limit`` must be a positive integer; empty selections,
empty sequences, mismatched path/label counts, missing crops, hash mismatches,
or unexpected B2 configuration never produce PASS. ``status`` is one of:

- ``PASS``: at least one observation comparison executed, every required
  comparison passed, and all prerequisites passed.
- ``FAIL``: any selected sample could not be read, any reference/runtime
  execution failed after the comparison process started, any field mismatched,
  or an audit-control comparison failed. A recorded execution failure stays
  FAIL even when zero observations were successfully compared.
- ``NOT_RUN``: prerequisites prevented the comparison process from starting
  (hash mismatch, missing files, invalid frozen config, invalid/empty
  selection, or unavailable required CUDA before inference).

``match`` is true only for PASS. Both FAIL and NOT_RUN return non-zero.

Comparison accounting: ``total_selected_observations`` counts the predeclared
dataset selection. ``dataset_compared_observations`` and
``audit_control_compared_observations`` count observations for which a
comparison result was actually produced
(``total_compared_observations`` is their sum). ``dataset_failed_observations``
and ``audit_control_failed_observations`` count observations whose comparison
failed plus observations that raised before any comparison could be produced
(failed observations are never counted as successful comparisons).
Sequence-level errors (unreadable crop, reference failure) count that
sequence's selected observations as failed.

Constraints: no installs, no weight/dataset copies, no camera, no services,
no retraining, no threshold tuning. Python 3.6 compatible (no dataclasses,
walrus, Protocol, or future-annotations).

Usage on Nano (read-only-safe):
  PYTHONPATH=/path/to/jetson-cv/src python3 \\
      reports/consolidation/phase43_nano_conformance.py --limit 9
"""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import sys

# Predeclared sample selection (fixed before any execution):
# - Sort manifest top-level keys lexicographically.
# - Take the first key, then its first 2 segments in stored order.
# - Use the full stored observation order per segment, truncated to --limit
#   observations (default 9: covers first classification + audit at 8).
# - Sequence boundaries are never concatenated; each segment is compared
#   observation-by-observation.
SAMPLE_SELECTION = (
    "sorted(manifest.keys())[0], first 2 segments in stored order, "
    "first --limit observations per segment (default 9)"
)
WEIGHT_PATH = "/home/pjazzy/cls_full.pt"
WEIGHT_SHA256 = (
    "427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc"
)
REFERENCE_PATH = "/home/pjazzy/nano_replay.py"
REFERENCE_SHA256 = (
    "897edc49034cd4a3fbd73ca8030d8ec5bf5478526e098394861ddf007e363303"
)
MANIFEST_PATH = "/home/pjazzy/full_days.json"
CONFIG_PATH = "/home/pjazzy/frozen_full.json"
SPOT_DIR = os.environ.get("SPOT", "/home/pjazzy/spotfull")

FROZEN_THRESHOLD = 12.0
FROZEN_AUDIT_INTERVAL = 8
AUDIT_CONTROL_LENGTH = 10
CHANGE_TOLERANCE = 1e-6

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_RUN = "NOT_RUN"


def parse_limit(value):
    """Validate --limit as a strictly positive integer."""
    if isinstance(value, bool):
        raise ValueError("--limit must be a positive integer, got bool")
    if not isinstance(value, int):
        raise ValueError("--limit must be a positive integer, got %r" % (value,))
    if value <= 0:
        raise ValueError("--limit must be a positive integer, got %r" % (value,))
    return value


def validate_frozen_config(config):
    """Verify the frozen B2 configuration (thr 12.0, audit 8)."""
    if not isinstance(config, dict):
        raise ValueError("frozen config must be an object")
    try:
        threshold = float(config["thr"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("frozen config is missing numeric 'thr'")
    try:
        audit = config["audit"]
    except KeyError:
        raise ValueError("frozen config is missing 'audit'")
    if isinstance(audit, bool) or not isinstance(audit, int):
        raise ValueError("frozen config 'audit' must be an integer")
    if threshold != FROZEN_THRESHOLD:
        raise ValueError(
            "unexpected frozen 'thr' %r (expected %r)"
            % (config.get("thr"), FROZEN_THRESHOLD)
        )
    if audit != FROZEN_AUDIT_INTERVAL:
        raise ValueError(
            "unexpected frozen 'audit' %r (expected %r)"
            % (config.get("audit"), FROZEN_AUDIT_INTERVAL)
        )
    return True


def select_samples(manifest, limit):
    """Select the predeclared deterministic dataset sample.

    Returns a list of ``{"manifest_key", "segment_index", "rel_paths",
    "labels", "observation_count"}``. Raises :class:`ValueError` for any
    invalid selection, including empty sequences after truncation.
    """
    limit = parse_limit(limit)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    keys = sorted(manifest.keys())
    if not keys:
        raise ValueError("manifest has no keys")
    key = keys[0]
    segments = manifest[key]
    if not isinstance(segments, list) or len(segments) < 2:
        raise ValueError("not enough segments for conformance sample")
    selected = []
    for seg_index in (0, 1):
        segment = segments[seg_index]
        if not isinstance(segment, list) or not segment:
            raise ValueError(
                "segment %d of %r is empty" % (seg_index, key)
            )
        truncated = list(segment[:limit])
        if not truncated:
            raise ValueError(
                "selected sequence %d of %r is empty" % (seg_index, key)
            )
        rel_paths = []
        labels = []
        for position, entry in enumerate(truncated):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(
                    "segment %d entry %d of %r is not a [rel, label] pair"
                    % (seg_index, position, key)
                )
            rel, lab = entry
            if not isinstance(rel, str) or not rel.strip():
                raise ValueError(
                    "segment %d entry %d of %r has an invalid rel path"
                    % (seg_index, position, key)
                )
            rel_paths.append(rel)
            labels.append(lab)
        if len(rel_paths) != len(labels):
            raise ValueError(
                "segment %d of %r has mismatched path/label counts"
                % (seg_index, key)
            )
        if not rel_paths:
            raise ValueError(
                "selected sequence %d of %r has no observations"
                % (seg_index, key)
            )
        selected.append(
            {
                "manifest_key": key,
                "segment_index": seg_index,
                "rel_paths": rel_paths,
                "labels": labels,
                "observation_count": len(rel_paths),
            }
        )
    validate_selection(selected)
    return selected


def validate_selection(selected):
    """Ensure a selection is non-empty and internally consistent."""
    if not isinstance(selected, list) or not selected:
        raise ValueError("selection is empty")
    total = 0
    for item in selected:
        if not isinstance(item, dict):
            raise ValueError("selection entry must be an object")
        rel_paths = item.get("rel_paths")
        labels = item.get("labels")
        if not isinstance(rel_paths, list) or not rel_paths:
            raise ValueError("selected sequence has no crop paths")
        if not isinstance(labels, list) or not labels:
            raise ValueError("selected sequence has no labels")
        if len(rel_paths) != len(labels):
            raise ValueError("selected sequence has mismatched counts")
        total += len(rel_paths)
    if total <= 0:
        raise ValueError("selection has no observations")
    return total


def count_selected_observations(selected):
    return sum(len(item["rel_paths"]) for item in selected)


def _mean_abs_diff(first, second):
    """Mean absolute difference, working with numpy arrays or sequences."""
    try:
        import numpy as _np

        first_arr = _np.asarray(first, dtype=_np.float64)
        second_arr = _np.asarray(second, dtype=_np.float64)
        return float(_np.abs(first_arr - second_arr).mean())
    except ImportError:
        pass
    total = 0.0
    count = 0
    for row_a, row_b in zip(first, second):
        for value_a, value_b in zip(row_a, row_b):
            total += abs(float(value_a) - float(value_b))
            count += 1
    if count == 0:
        raise ValueError("cannot compare empty signals")
    return total / count


def reconstruct_reference_diagnostics(signals, ref_recs, threshold=None,
                                      audit_interval=None):
    """Reconstruct per-observation reason/since counters from reference data.

    ``signals`` is the chronological list of 32x32 reference signals.
    ``ref_recs`` is the chronological list of reference records with
    ``invoked``/``state`` fields. Returns a list of ``{"change_score",
    "reason", "observations_since_classification"}`` using exact B2 semantics:
    first observation classifies, change uses strict ``d > thr`` against the
    last classified signal, audit counts observations, every classification
    resets the counter, and change takes precedence when both coincide.
    """
    if threshold is None:
        threshold = FROZEN_THRESHOLD
    if audit_interval is None:
        audit_interval = FROZEN_AUDIT_INTERVAL
    if not isinstance(signals, list) or not isinstance(ref_recs, list):
        raise ValueError("signals and ref_recs must be lists")
    if not signals or not ref_recs or len(signals) != len(ref_recs):
        raise ValueError("signals and ref_recs must be non-empty and aligned")
    diagnostics = []
    last_classified = None
    since = 0
    for index, (signal, rec) in enumerate(zip(signals, ref_recs)):
        if not isinstance(rec, dict) or "invoked" not in rec:
            raise ValueError("reference record %d is missing 'invoked'" % index)
        invoked = bool(rec["invoked"])
        if index == 0:
            diagnostics.append(
                {
                    "change_score": None,
                    "reason": (
                        "first_observation" if invoked else "retained"
                    ),
                    "observations_since_classification": 0 if invoked else 1,
                }
            )
            if invoked:
                last_classified = signal
                since = 0
            else:
                since = 1
            continue
        if last_classified is None:
            raise ValueError(
                "no classified signal available at reference index %d" % index
            )
        change = _mean_abs_diff(signal, last_classified)
        next_since = since + 1
        change_expected = change > threshold
        audit_expected = next_since >= audit_interval
        if invoked:
            if change_expected:
                reason = "change"
            elif audit_expected:
                reason = "periodic_audit"
            else:
                reason = "invoked_unexpected"
            since = 0
            last_classified = signal
        else:
            reason = "retained"
            since = next_since
        diagnostics.append(
            {
                "change_score": change,
                "reason": reason,
                "observations_since_classification": since,
            }
        )
    return diagnostics


def _close_enough(first, second, tolerance=CHANGE_TOLERANCE):
    if first is None or second is None:
        return first is None and second is None
    try:
        first_number = float(first)
        second_number = float(second)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(first_number) or not math.isfinite(second_number):
        return False
    return abs(first_number - second_number) <= tolerance


def _as_binary_int(value):
    """Normalize a prediction to a Python int class ID, or reject it.

    Returns ``(normalized, valid)``. Python ``int`` 0/1 and NumPy integer
    scalars 0/1 are valid (normalized to plain ``int``). Booleans, floats,
    strings, arrays, ``None``, and values outside ``{0, 1}`` are invalid.
    ``True`` is therefore never accepted as class 1.
    """
    if isinstance(value, bool):
        return value, False
    if isinstance(value, int):
        return value, value in (0, 1)
    try:
        import numpy as _np

        if isinstance(value, _np.integer):
            normalized = int(value)
            return normalized, normalized in (0, 1)
    except ImportError:
        pass
    return value, False


def compare_observation(reference, runtime, tolerance=CHANGE_TOLERANCE):
    """Compare one observation across all conformance fields.

    ``reference`` and ``runtime`` map the same field names:
    ``signal_equal``, ``tensor_equal``, ``prediction``, ``invoked``,
    ``state``, ``change_score``, ``reason``,
    ``observations_since_classification``. Returns per-field booleans plus an
    overall ``pass`` that is true only when every field matches.

    Predictions are strictly typed: for invoked observations both sides must
    be genuine integer class IDs (Python ``int`` 0/1 or NumPy integer 0/1);
    booleans, floats, strings, arrays, ``None``, and out-of-range values are
    rejected. For retained observations both predictions must be exactly
    ``None``.
    """
    signal_match = bool(reference.get("signal_equal")) and bool(
        runtime.get("signal_equal", True)
    )
    tensor_match = bool(reference.get("tensor_equal")) and bool(
        runtime.get("tensor_equal", True)
    )
    ref_invoked = bool(reference.get("invoked"))
    new_invoked = bool(runtime.get("invoked"))
    invoked_match = ref_invoked == new_invoked
    ref_prediction = reference.get("prediction")
    new_prediction = runtime.get("prediction")
    if not ref_invoked and not new_invoked:
        prediction_match = ref_prediction is None and new_prediction is None
    elif ref_invoked and new_invoked:
        ref_normalized, ref_valid = _as_binary_int(ref_prediction)
        new_normalized, new_valid = _as_binary_int(new_prediction)
        prediction_match = (
            ref_valid and new_valid and ref_normalized == new_normalized
        )
    else:
        prediction_match = False
    state_match = reference.get("state") == runtime.get("state")
    change_match = _close_enough(
        reference.get("change_score"), runtime.get("change_score"), tolerance
    )
    reason_match = reference.get("reason") == runtime.get("reason")
    since_match = (
        reference.get("observations_since_classification")
        == runtime.get("observations_since_classification")
    )
    overall = (
        signal_match
        and tensor_match
        and prediction_match
        and invoked_match
        and state_match
        and change_match
        and reason_match
        and since_match
    )
    return {
        "signal_match": signal_match,
        "tensor_match": tensor_match,
        "prediction_match": prediction_match,
        "invoked_match": invoked_match,
        "state_match": state_match,
        "change_match": change_match,
        "reason_match": reason_match,
        "since_match": since_match,
        "pass": bool(overall),
    }


def build_audit_control(crop, length=None):
    """Build the deterministic audit-control crop sequence.

    Repeats one selected crop ``length`` times (default
    :data:`AUDIT_CONTROL_LENGTH`). Identical crops keep the change score at
    zero so the reference and runtime must retain until the periodic audit at
    exactly the eighth subsequent observation, then reset the counter.
    """
    if length is None:
        length = AUDIT_CONTROL_LENGTH
    length = parse_limit(length)
    if crop is None:
        raise ValueError("audit-control crop is required")
    return [crop for _ in range(length)]


def new_comparison_counters():
    """Fresh comparison-accounting counters (pure; no I/O)."""
    return {
        "dataset_compared": 0,
        "audit_control_compared": 0,
        "dataset_failed": 0,
        "audit_control_failed": 0,
        "total_compared": 0,
    }


def record_comparison(counters, group, passed):
    """Record one produced comparison for ``group``.

    ``group`` is ``"dataset"`` or ``"audit_control"``. A produced comparison
    always increments the group's compared count and the total; a failing one
    additionally increments the group's failed count. Returns ``counters``.
    """
    if group == "dataset":
        compared_key, failed_key = "dataset_compared", "dataset_failed"
    elif group == "audit_control":
        compared_key, failed_key = (
            "audit_control_compared",
            "audit_control_failed",
        )
    else:
        raise ValueError("unknown comparison group %r" % (group,))
    counters[compared_key] += 1
    if not passed:
        counters[failed_key] += 1
    counters["total_compared"] += 1
    return counters


def record_failed_observation(counters, group):
    """Count an observation that raised before any comparison was produced.

    Failed observations increment only the group's failed count; they are
    never counted as successful (or any) comparisons. Returns ``counters``.
    """
    if group == "dataset":
        failed_key = "dataset_failed"
    elif group == "audit_control":
        failed_key = "audit_control_failed"
    else:
        raise ValueError("unknown comparison group %r" % (group,))
    counters[failed_key] += 1
    return counters


def finalize_status(compared_total, all_match, execution_failed):
    """Decide the final report status from pure comparison accounting.

    - ``NOT_RUN``: nothing was compared and nothing failed (prerequisites
      prevented the comparison process from starting).
    - ``FAIL``: an execution failure was recorded, or a produced comparison
      mismatched — even when zero observations were successfully compared.
    - ``PASS``: at least one comparison executed and everything matched.
    """
    if compared_total <= 0 and not execution_failed:
        return STATUS_NOT_RUN
    if execution_failed or not all_match:
        return STATUS_FAIL
    return STATUS_PASS


def exit_code_for_status(status):
    """Process exit code agreeing with the final status (PASS is 0)."""
    return 0 if status == STATUS_PASS else 1


def sha256_file(path):
    digest = hashlib.sha256()
    with io.open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def environment_report():
    report = {
        "board": None,
        "python": platform.python_version(),
        "torch": None,
        "cuda_available": None,
        "cv2": None,
        "numpy": None,
    }
    try:
        with io.open("/etc/nv_tegra_release", "r", encoding="utf-8") as handle:
            report["board"] = handle.read().strip().splitlines()[0]
    except (IOError, OSError):
        report["board"] = "UNREADABLE"
    try:
        import torch

        report["torch"] = torch.__version__
        try:
            report["cuda_available"] = bool(torch.cuda.is_available())
        except Exception:
            report["cuda_available"] = "UNKNOWN"
    except ImportError:
        report["torch"] = "MISSING"
    try:
        import cv2

        report["cv2"] = cv2.__version__
    except ImportError:
        report["cv2"] = "MISSING"
    try:
        import numpy

        report["numpy"] = numpy.__version__
    except ImportError:
        report["numpy"] = "MISSING"
    return report


def _array_equal(first, second):
    try:
        import numpy as _np

        return bool(_np.array_equal(first, second))
    except ImportError:
        return list(first) == list(second)


def _recording_classifier(model, torch_module, recorded):
    def classify(tensor):
        with torch_module.no_grad():
            prediction = model(tensor).argmax(1).item()
        recorded.append(prediction)
        return prediction

    return classify


def _fail_report(limit, message, stage):
    return {
        "sample_selection": SAMPLE_SELECTION,
        "limit": limit,
        "status": STATUS_NOT_RUN,
        "match": False,
        "total_selected_observations": 0,
        "total_compared_observations": 0,
        "dataset_compared_observations": 0,
        "audit_control_compared_observations": 0,
        "dataset_failed_observations": 0,
        "audit_control_failed_observations": 0,
        "environment": environment_report(),
        "weight": {},
        "reference": {},
        "manifest": {},
        "config": {},
        "sequences": [],
        "audit_control": {},
        "error": {"stage": stage, "message": message},
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=9)
    args = parser.parse_args(argv)
    try:
        limit = parse_limit(args.limit)
    except ValueError as exc:
        report = _fail_report(args.limit, str(exc), "limit")
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 2
    report = {
        "sample_selection": SAMPLE_SELECTION,
        "limit": limit,
        "status": STATUS_NOT_RUN,
        "match": False,
        "total_selected_observations": 0,
        "total_compared_observations": 0,
        "dataset_compared_observations": 0,
        "audit_control_compared_observations": 0,
        "dataset_failed_observations": 0,
        "audit_control_failed_observations": 0,
        "environment": environment_report(),
        "weight": {},
        "reference": {},
        "manifest": {},
        "config": {},
        "sequences": [],
        "audit_control": {},
    }
    try:
        report["weight"]["sha256"] = sha256_file(WEIGHT_PATH)
    except (IOError, OSError) as exc:
        report["weight"]["error"] = str(exc)
    report["weight"]["expected"] = WEIGHT_SHA256
    report["weight"]["match"] = (
        report["weight"].get("sha256") == WEIGHT_SHA256
    )
    try:
        report["reference"]["sha256"] = sha256_file(REFERENCE_PATH)
    except (IOError, OSError) as exc:
        report["reference"]["error"] = str(exc)
    report["reference"]["expected"] = REFERENCE_SHA256
    report["reference"]["match"] = (
        report["reference"].get("sha256") == REFERENCE_SHA256
    )
    if not report["weight"]["match"] or not report["reference"]["match"]:
        report["error"] = {
            "stage": "prerequisites",
            "message": "weight or reference SHA-256 mismatch; aborting",
        }
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_src = os.path.join(repo_root, "..", "src")
    for candidate in (repo_src, os.path.join(SPOT_DIR, "..", "jetson-cv", "src")):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    # Imports are local to main() so --help works without dependencies.
    import cv2
    import numpy as np
    import torch

    from jetson_cv.runtime.b2 import (
        B2SlotController,
        compute_b2_signal,
    )
    from jetson_cv.runtime.smallcnn import (
        SmallCNNClassifier,
        create_smallcnn_model,
        preprocess_crop,
    )

    try:
        with io.open(MANIFEST_PATH, "rb") as handle:
            manifest_bytes = handle.read()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        report["manifest"]["sha256"] = hashlib.sha256(
            manifest_bytes
        ).hexdigest().lower()
    except (IOError, OSError, ValueError) as exc:
        report["error"] = {"stage": "manifest", "message": str(exc)}
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1
    try:
        with io.open(CONFIG_PATH, "rb") as handle:
            config_bytes = handle.read()
        config = json.loads(config_bytes.decode("utf-8"))
        report["config"]["sha256"] = hashlib.sha256(
            config_bytes
        ).hexdigest().lower()
    except (IOError, OSError, ValueError) as exc:
        report["error"] = {"stage": "config", "message": str(exc)}
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1
    try:
        validate_frozen_config(config)
    except ValueError as exc:
        report["error"] = {"stage": "config", "message": str(exc)}
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1
    report["config"]["thr"] = config.get("thr")
    report["config"]["audit"] = config.get("audit")
    try:
        samples = select_samples(manifest, limit)
    except ValueError as exc:
        report["error"] = {"stage": "selection", "message": str(exc)}
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1
    report["manifest_key"] = samples[0]["manifest_key"]
    report["selection"] = [
        {
            "manifest_key": item["manifest_key"],
            "segment_index": item["segment_index"],
            "rel_paths": list(item["rel_paths"]),
            "observation_count": item["observation_count"],
        }
        for item in samples
    ]
    report["total_selected_observations"] = count_selected_observations(samples)
    if report["total_selected_observations"] <= 0:
        report["error"] = {
            "stage": "selection",
            "message": "selection has no observations",
        }
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1

    # Load reference module from the on-device path without importing the
    # repo copy (hash-verified above).
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "device_nano_replay", REFERENCE_PATH
    )
    device_replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(device_replay)

    net = create_smallcnn_model(torch_module=torch)
    state = torch.load(WEIGHT_PATH, map_location="cpu")
    net.load_state_dict(state, strict=True)
    net.eval()
    if not torch.cuda.is_available():
        report["status"] = STATUS_NOT_RUN
        report["error"] = {
            "stage": "device",
            "message": "CUDA required for Nano baseline run; aborting",
        }
        json.dump(report, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 1
    net = net.cuda()

    recorded = []
    reference_clf = _recording_classifier(net, torch, recorded)

    adapter_model = create_smallcnn_model(torch_module=torch)
    adapter_model.load_state_dict(state, strict=True)
    adapter_model.eval()
    adapter_model = adapter_model.cuda()
    adapter = SmallCNNClassifier(adapter_model, torch, "cuda")

    all_match = True
    counters = new_comparison_counters()
    status = STATUS_PASS
    for sample in samples:
        crops = []
        missing = None
        for rel in sample["rel_paths"]:
            image = cv2.imread(os.path.join(SPOT_DIR, rel))
            if image is None:
                missing = rel
                break
            crops.append(image)
        if missing is not None:
            all_match = False
            status = STATUS_FAIL
            counters["dataset_failed"] += sample["observation_count"]
            report["sequences"].append(
                {
                    "segment_index": sample["segment_index"],
                    "error": "cannot read crop %r" % missing,
                    "obs": [],
                }
            )
            continue
        sequence = [(crop, lab) for crop, lab in zip(crops, sample["labels"])]
        del recorded[:]
        try:
            ref_recs, _stages = device_replay.run_policy(
                sequence, reference_clf, "B2", config, None
            )
        except Exception as exc:
            all_match = False
            status = STATUS_FAIL
            counters["dataset_failed"] += sample["observation_count"]
            report["sequences"].append(
                {
                    "segment_index": sample["segment_index"],
                    "error": "reference run_policy failed: %s" % (exc,),
                    "obs": [],
                }
            )
            continue
        ref_predictions = list(recorded)
        ref_signals = [device_replay.sig_of(crop) for crop, _lab in sequence]
        try:
            ref_diagnostics = reconstruct_reference_diagnostics(
                ref_signals, ref_recs
            )
        except ValueError as exc:
            all_match = False
            status = STATUS_FAIL
            counters["dataset_failed"] += sample["observation_count"]
            report["sequences"].append(
                {
                    "segment_index": sample["segment_index"],
                    "error": "reference diagnostics failed: %s" % (exc,),
                    "obs": [],
                }
            )
            continue
        controller = B2SlotController("CONFORMANCE", adapter)
        seq_report = {"segment_index": sample["segment_index"], "obs": []}
        prediction_cursor = 0
        for index, (crop, _lab) in enumerate(sequence):
            new_tensor = preprocess_crop(crop)
            ref_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            ref_resized = cv2.resize(ref_rgb, (128, 128))
            ref_scaled = ref_resized.astype(np.float32) / 255.0
            ref_nchw = ref_scaled.transpose(2, 0, 1)[np.newaxis, ...]
            tensor_equal = bool(_array_equal(new_tensor, ref_nchw))
            new_signal = compute_b2_signal(crop)
            signal_equal = bool(_array_equal(new_signal, ref_signals[index]))
            try:
                result = controller.observe(crop)
            except Exception as exc:
                all_match = False
                status = STATUS_FAIL
                record_failed_observation(counters, "dataset")
                seq_report["obs"].append(
                    {
                        "index": index,
                        "error": "runtime observe failed: %s" % (exc,),
                        "pass": False,
                    }
                )
                continue
            ref = ref_recs[index]
            ref_diag = ref_diagnostics[index]
            if bool(ref["invoked"]):
                if prediction_cursor >= len(ref_predictions):
                    all_match = False
                    status = STATUS_FAIL
                    record_failed_observation(counters, "dataset")
                    seq_report["obs"].append(
                        {
                            "index": index,
                            "error": "missing reference prediction",
                            "pass": False,
                        }
                    )
                    continue
                ref_prediction = ref_predictions[prediction_cursor]
                prediction_cursor += 1
            else:
                ref_prediction = None
            comparison = compare_observation(
                {
                    "signal_equal": signal_equal,
                    "tensor_equal": tensor_equal,
                    "prediction": ref_prediction,
                    "invoked": bool(ref["invoked"]),
                    "state": ref["state"],
                    "change_score": ref_diag["change_score"],
                    "reason": ref_diag["reason"],
                    "observations_since_classification": (
                        ref_diag["observations_since_classification"]
                    ),
                },
                {
                    "signal_equal": signal_equal,
                    "tensor_equal": tensor_equal,
                    "prediction": result.prediction,
                    "invoked": result.invoked,
                    "state": result.state,
                    "change_score": result.change_score,
                    "reason": result.reason,
                    "observations_since_classification": (
                        result.observations_since_classification
                    ),
                },
            )
            record_comparison(counters, "dataset", comparison["pass"])
            all_match = all_match and comparison["pass"]
            if not comparison["pass"]:
                status = STATUS_FAIL
            seq_report["obs"].append(
                {
                    "index": index,
                    "signal_equal": signal_equal,
                    "tensor_equal": tensor_equal,
                    "prediction_ref": ref_prediction,
                    "prediction_new": result.prediction,
                    "invoked_ref": bool(ref["invoked"]),
                    "invoked_new": result.invoked,
                    "state_ref": ref["state"],
                    "state_new": result.state,
                    "change_ref": ref_diag["change_score"],
                    "change_new": result.change_score,
                    "reason_ref": ref_diag["reason"],
                    "reason_new": result.reason,
                    "since_ref": ref_diag["observations_since_classification"],
                    "since_new": result.observations_since_classification,
                    "pass": comparison["pass"],
                }
            )
        report["sequences"].append(seq_report)

    # Deterministic audit-control sequence: one repeated crop exercises the
    # periodic audit without any change trigger.
    control_crops = None
    control_obs = []
    try:
        first_rel = samples[0]["rel_paths"][0]
        first_crop = cv2.imread(os.path.join(SPOT_DIR, first_rel))
        if first_crop is None:
            raise ValueError("cannot read audit-control crop %r" % first_rel)
        control_crops = build_audit_control(first_crop)
        control_sequence = [(crop, 0) for crop in control_crops]
        del recorded[:]
        control_ref_recs, _control_stages = device_replay.run_policy(
            control_sequence, reference_clf, "B2", config, None
        )
        control_ref_predictions = list(recorded)
        control_ref_signals = [
            device_replay.sig_of(crop) for crop, _lab in control_sequence
        ]
        control_ref_diagnostics = reconstruct_reference_diagnostics(
            control_ref_signals, control_ref_recs
        )
        control_controller = B2SlotController("AUDIT_CONTROL", adapter)
        control_cursor = 0
        for index, (crop, _lab) in enumerate(control_sequence):
            try:
                control_result = control_controller.observe(crop)
            except Exception as exc:
                all_match = False
                status = STATUS_FAIL
                record_failed_observation(counters, "audit_control")
                control_obs.append(
                    {
                        "index": index,
                        "error": "runtime observe failed: %s" % (exc,),
                        "pass": False,
                    }
                )
                continue
            control_ref = control_ref_recs[index]
            control_diag = control_ref_diagnostics[index]
            if bool(control_ref["invoked"]):
                if control_cursor >= len(control_ref_predictions):
                    all_match = False
                    status = STATUS_FAIL
                    record_failed_observation(counters, "audit_control")
                    control_obs.append(
                        {
                            "index": index,
                            "error": "missing reference prediction",
                            "pass": False,
                        }
                    )
                    continue
                control_ref_prediction = control_ref_predictions[
                    control_cursor
                ]
                control_cursor += 1
            else:
                control_ref_prediction = None
            control_signal_equal = bool(
                _array_equal(
                    compute_b2_signal(crop), control_ref_signals[index]
                )
            )
            control_comparison = compare_observation(
                {
                    "signal_equal": control_signal_equal,
                    "tensor_equal": True,
                    "prediction": control_ref_prediction,
                    "invoked": bool(control_ref["invoked"]),
                    "state": control_ref["state"],
                    "change_score": control_diag["change_score"],
                    "reason": control_diag["reason"],
                    "observations_since_classification": (
                        control_diag["observations_since_classification"]
                    ),
                },
                {
                    "signal_equal": control_signal_equal,
                    "tensor_equal": True,
                    "prediction": control_result.prediction,
                    "invoked": control_result.invoked,
                    "state": control_result.state,
                    "change_score": control_result.change_score,
                    "reason": control_result.reason,
                    "observations_since_classification": (
                        control_result.observations_since_classification
                    ),
                },
            )
            record_comparison(
                counters, "audit_control", control_comparison["pass"]
            )
            all_match = all_match and control_comparison["pass"]
            if not control_comparison["pass"]:
                status = STATUS_FAIL
            control_obs.append(
                {
                    "index": index,
                    "invoked_ref": bool(control_ref["invoked"]),
                    "invoked_new": control_result.invoked,
                    "reason_ref": control_diag["reason"],
                    "reason_new": control_result.reason,
                    "since_ref": control_diag[
                        "observations_since_classification"
                    ],
                    "since_new": (
                        control_result.observations_since_classification
                    ),
                    "pass": control_comparison["pass"],
                }
            )
        report["audit_control"] = {
            "length": len(control_crops),
            "source_rel": first_rel,
            "obs": control_obs,
            "pass": all(item["pass"] for item in control_obs),
        }
        if not report["audit_control"]["pass"]:
            all_match = False
            status = STATUS_FAIL
    except Exception as exc:
        all_match = False
        status = STATUS_FAIL
        planned = len(control_crops) if control_crops else 0
        counters["audit_control_failed"] += max(0, planned - len(control_obs))
        report["audit_control"] = {"error": str(exc), "pass": False}

    report["dataset_compared_observations"] = counters["dataset_compared"]
    report["audit_control_compared_observations"] = counters[
        "audit_control_compared"
    ]
    report["dataset_failed_observations"] = counters["dataset_failed"]
    report["audit_control_failed_observations"] = counters[
        "audit_control_failed"
    ]
    report["total_compared_observations"] = counters["total_compared"]
    execution_failed = status == STATUS_FAIL
    report["status"] = finalize_status(
        counters["total_compared"], all_match, execution_failed
    )
    if report["status"] == STATUS_PASS:
        report["match"] = bool(
            report["weight"]["match"] and report["reference"]["match"]
        )
        if not report["match"]:
            report["status"] = STATUS_FAIL
    else:
        report["match"] = False
        if not report.get("error") and report["status"] == STATUS_FAIL:
            # Execution failed after the comparison process started but left
            # no top-level error; keep the sequence-level stage details and
            # add a non-overwriting summary (never NOT_RUN here).
            report["error"] = {
                "stage": "comparison",
                "message": (
                    "comparison started but produced no successful "
                    "comparisons; see sequences/audit_control for stage "
                    "details"
                ),
            }
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return exit_code_for_status(report["status"])


if __name__ == "__main__":
    sys.exit(main())
