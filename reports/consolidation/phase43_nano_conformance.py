"""Bounded Nano offline conformance for Phase 4.3 (RUN ON NANO ONLY).

Status: PASS (bounded, single execution 2026-11-25). The device was reachable
via authenticated SSH access; the exact reviewed revision 78e3dfb was
provisioned to an isolated device directory, all prerequisites verified, and
this script was executed exactly once with `--limit 9` (18 dataset + 10
audit-control comparisons, all matched, exit 0). Full evidence:
`reports/device_audit/phase44c_preflight.md` +
`reports/device_audit/phase44c_conformance.json`. Do not edit the selection
after the first run; record any deviation as a protocol violation.

Phase 4.4B amendment (pre-execution): Phase 4.4A forensics showed the device
manifest maps each top-level key to exactly one wrapped chronological
sequence, so the original "first 2 segments under the first key" rule could
never select anything. The amended rule selects the first 2 sorted
top-level keys and unwraps each key's single sequence. This is an explicit
protocol amendment, not the original protocol; no run has occurred under
either rule.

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

# Predeclared sample selection (amended pre-execution in Phase 4.4B; no
# conformance run has occurred under any protocol):
# - Sort manifest top-level keys lexicographically.
# - Take the first 2 keys; each key holds exactly one wrapped sequence
#   (device schema: value is a one-element list whose single item is the
#   chronological observation list, verified in Phase 4.4A forensics).
# - Unwrap each key's single sequence; use the full stored observation order
#   per sequence, truncated to --limit observations (default 9: covers first
#   classification + audit at 8).
# - Sequence boundaries are never concatenated; each sequence is compared
#   observation-by-observation with a fresh controller.
SAMPLE_SELECTION = (
    "sorted(manifest.keys())[:2], one wrapped sequence per key, "
    "first --limit observations per sequence in stored order (default 9)"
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

    The device manifest maps each top-level key to exactly one wrapped
    chronological sequence (Phase 4.4A forensics): each value is a list
    containing a single nested sequence of ``[rel_path, label]`` pairs.
    Selection sorts the keys lexicographically, takes the first two, and
    unwraps each key's single sequence.

    Returns a list of ``{"manifest_key", "sequence_index", "rel_paths",
    "labels", "observation_count"}``. Raises :class:`ValueError` for any
    invalid selection, including empty sequences after truncation.
    """
    limit = parse_limit(limit)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    keys = sorted(manifest.keys())
    if len(keys) < 2:
        raise ValueError("not enough manifest keys for conformance sample")
    selected = []
    for seq_index, key in enumerate(keys[:2]):
        wrapped = manifest[key]
        if not isinstance(wrapped, list) or not wrapped:
            raise ValueError(
                "sequence %d (%r) has an empty wrapper"
                % (seq_index, key)
            )
        if len(wrapped) != 1:
            raise ValueError(
                "sequence %d (%r) must hold exactly one nested sequence"
                % (seq_index, key)
            )
        sequence = wrapped[0]
        if not isinstance(sequence, list) or not sequence:
            raise ValueError(
                "sequence %d (%r) is empty" % (seq_index, key)
            )
        truncated = list(sequence[:limit])
        if not truncated:
            raise ValueError(
                "selected sequence %d (%r) is empty" % (seq_index, key)
            )
        rel_paths = []
        labels = []
        for position, entry in enumerate(truncated):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(
                    "sequence %d (%r) entry %d is not a [rel, label] pair"
                    % (seq_index, key, position)
                )
            rel, lab = entry
            if not isinstance(rel, str) or not rel.strip():
                raise ValueError(
                    "sequence %d (%r) entry %d has an invalid rel path"
                    % (seq_index, key, position)
                )
            rel_paths.append(rel)
            labels.append(lab)
        if len(rel_paths) != len(labels):
            raise ValueError(
                "sequence %d (%r) has mismatched path/label counts"
                % (seq_index, key)
            )
        if not rel_paths:
            raise ValueError(
                "selected sequence %d (%r) has no observations"
                % (seq_index, key)
            )
        selected.append(
            {
                "manifest_key": key,
                "sequence_index": seq_index,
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


def _failed_key(group):
    if group == "dataset":
        return "dataset_failed"
    if group == "audit_control":
        return "audit_control_failed"
    raise ValueError("unknown comparison group %r" % (group,))


def record_failed_observation(counters, group):
    """Count an observation that raised before any comparison was produced.

    Failed observations increment only the group's failed count; they are
    never counted as successful (or any) comparisons. Returns ``counters``.
    """
    return record_failed_observations(counters, group, 1)


def record_failed_observations(counters, group, count):
    """Count ``count`` observations that produced no comparison.

    Used for the unprocessed tail of an aborted sequence and for sequence-level
    failures. Raises for a negative count. Never touches compared counts, so a
    tail cannot be double counted as a comparison. Returns ``counters``.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an integer, got %r" % (count,))
    if count < 0:
        raise ValueError("count must be >= 0, got %r" % (count,))
    counters[_failed_key(group)] += count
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


def safe_module_version(name, importer=None):
    """Best-effort version probe that never raises.

    Returns the module ``__version__`` when importable, ``"MISSING"`` for a
    genuine :class:`ImportError`, or ``"ERROR: <type>: <message>"`` for any
    other import-time failure (for example a native-library ``OSError``).
    """
    if importer is None:
        import importlib

        importer = importlib.import_module
    try:
        module = importer(name)
    except ImportError:
        return "MISSING"
    except Exception as exc:
        return "ERROR: %s: %s" % (type(exc).__name__, exc)
    return str(getattr(module, "__version__", "UNKNOWN"))


def environment_report(modules=None, probe=False, importer=None):
    """Best-effort environment metadata; must never prevent a JSON report.

    ``modules`` supplies already-imported modules (the normal post-setup
    path). ``probe=True`` attempts a guarded import via :func:`safe_module_version`
    and is intended for diagnostics/tests, not the pre-setup path. With
    neither, optional versions stay ``None`` so report creation cannot trigger
    an optional dependency import before the explicit setup stage.
    """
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
    for name in ("torch", "cv2", "numpy"):
        if modules is not None:
            module = modules.get(name)
            if module is None:
                report[name] = None
            else:
                report[name] = str(
                    getattr(module, "__version__", "UNKNOWN")
                )
        elif probe:
            report[name] = safe_module_version(name, importer=importer)
    torch_module = None if modules is None else modules.get("torch")
    if torch_module is not None:
        try:
            report["cuda_available"] = bool(
                torch_module.cuda.is_available()
            )
        except Exception as exc:
            report["cuda_available"] = "ERROR: %s: %s" % (
                type(exc).__name__,
                exc,
            )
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


def emit_report(report):
    """Write one JSON report to stdout followed by a newline."""
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")


def setup_step(report, stage, func):
    """Run a pre-comparison setup step with an explicit NOT_RUN boundary.

    Returns ``(True, value)`` on success. On exception the report is marked
    ``NOT_RUN`` with zero compared observations and a structured error holding
    the exact stage and original exception message; returns ``(False, None)``.
    Setup failures happen before comparison execution and are never FAIL.
    """
    try:
        return True, func()
    except Exception as exc:
        report["status"] = STATUS_NOT_RUN
        report["match"] = False
        report["total_compared_observations"] = 0
        report["dataset_compared_observations"] = 0
        report["audit_control_compared_observations"] = 0
        report["dataset_failed_observations"] = 0
        report["audit_control_failed_observations"] = 0
        report["error"] = {
            "stage": stage,
            "message": "%s: %s" % (stage, exc),
        }
        return False, None


def load_reference_module(path, module_loader=None):
    """Load the hash-verified on-device reference module.

    ``module_loader`` is an injection hook for host-side tests; when omitted
    the module is imported from ``path`` without touching the repo copy.
    """
    if module_loader is not None:
        return module_loader(path)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "device_nano_replay", path
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot build import spec for %r" % (path,))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_preprocess_crop(crop, cv2_module, np_module):
    """Reference SmallCNN preprocessing (default resize, no explicit filter)."""
    rgb = cv2_module.cvtColor(crop, cv2_module.COLOR_BGR2RGB)
    resized = cv2_module.resize(rgb, (128, 128))
    scaled = resized.astype(np_module.float32) / 255.0
    return scaled.transpose(2, 0, 1)[np_module.newaxis, ...]


def sequence_failure(counters, group, count, stage, exc):
    """Record a sequence-level execution failure without any comparison.

    All ``count`` planned observations are counted as failed exactly once and
    the original stage/message is preserved in the returned sequence report.
    """
    record_failed_observations(counters, group, count)
    return {
        "error": "%s: %s" % (stage, exc),
        "pass": False,
        "obs": [],
    }


class CropLoadError(Exception):
    """Raised when a selected dataset crop cannot be loaded."""

    def __init__(self, rel_path, message):
        self.rel_path = rel_path
        self.message = message
        Exception.__init__(
            self,
            "cannot read crop %r: %s" % (rel_path, message),
        )


def load_dataset_crops(rel_paths, spot_dir, imread):
    """Load every selected crop or raise :class:`CropLoadError`.

    A returned ``None`` and any exception from ``imread`` (for example an
    OpenCV error) become one structured failure preserving the relative path
    and original message. No partial result is returned.
    """
    crops = []
    for rel_path in rel_paths:
        path = os.path.join(spot_dir, rel_path)
        try:
            image = imread(path)
        except Exception as exc:
            raise CropLoadError(
                rel_path, "%s: %s" % (type(exc).__name__, exc)
            )
        if image is None:
            raise CropLoadError(rel_path, "imread returned None")
        crops.append(image)
    return crops


def create_controller_or_fail(
    factory, slot_id, counters, group, planned, stage
):
    """Build a sequence controller or record one sequence-level failure.

    On success returns ``(controller, None)``. On failure counts all
    ``planned`` observations as failed exactly once (never compared) and
    returns ``(None, sequence_report)`` with the exact stage/message.
    """
    try:
        return factory(slot_id), None
    except Exception as exc:
        return None, sequence_failure(
            counters, group, planned, stage, exc
        )


def coerce_limit(value):
    """Coerce a CLI limit value to a validated positive integer."""
    if isinstance(value, bool):
        raise ValueError(
            "--limit must be a positive integer, got %r" % (value,)
        )
    if isinstance(value, int):
        return parse_limit(value)
    try:
        number = int(str(value), 10)
    except (TypeError, ValueError):
        raise ValueError(
            "--limit must be a positive integer, got %r" % (value,)
        )
    return parse_limit(number)


class _JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises instead of exiting, so JSON is always emitted."""

    def error(self, message):
        raise ValueError(message)


def compare_sequence(
    group,
    sequence,
    reference_records,
    reference_predictions,
    reference_signals,
    reference_diagnostics,
    controller,
    counters,
    runtime_tensor=None,
    reference_tensor=None,
    runtime_signal=None,
    array_equal=None,
):
    """Compare one chronological sequence, aborting on the first execution error.

    A produced comparison is always recorded via ``record_comparison`` (so a
    field mismatch counts as compared+failed and the sequence continues). An
    execution error before a comparison can be produced aborts the sequence:
    the failing observation and every unprocessed tail observation are counted
    as failed exactly once, never as compared, and the controller state is not
    reset or reconstructed. Returns ``{"obs", "aborted", "error"}``.
    """
    if group not in ("dataset", "audit_control"):
        raise ValueError("unknown comparison group %r" % (group,))
    if not isinstance(sequence, list) or not sequence:
        raise ValueError("sequence must be a non-empty list")
    if array_equal is None:
        array_equal = _array_equal
    obs = []
    prediction_cursor = 0
    aborted = False
    error = None
    for index, (crop, _label) in enumerate(sequence):
        stage = "runtime_tensor"
        try:
            if runtime_tensor is not None:
                new_tensor = runtime_tensor(crop)
                stage = "reference_tensor"
                ref_tensor = reference_tensor(crop)
                stage = "tensor_equality"
                tensor_equal = bool(array_equal(new_tensor, ref_tensor))
            else:
                tensor_equal = True
            stage = "runtime_signal"
            new_signal = runtime_signal(crop)
            stage = "signal_equality"
            signal_equal = bool(
                array_equal(new_signal, reference_signals[index])
            )
            stage = "controller_observe"
            result = controller.observe(crop)
            stage = "reference_record"
            ref = reference_records[index]
            ref_diag = reference_diagnostics[index]
            stage = "reference_prediction"
            if bool(ref["invoked"]):
                if prediction_cursor >= len(reference_predictions):
                    raise ValueError("missing reference prediction")
                ref_prediction = reference_predictions[prediction_cursor]
                prediction_cursor += 1
            else:
                ref_prediction = None
            stage = "comparison"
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
        except Exception as exc:
            aborted = True
            error = "%s: %s" % (stage, exc)
            record_failed_observation(counters, group)
            tail = len(sequence) - index - 1
            if tail > 0:
                record_failed_observations(counters, group, tail)
            obs.append({"index": index, "error": error, "pass": False})
            break
        record_comparison(counters, group, comparison["pass"])
        obs.append(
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
                "since_ref": ref_diag[
                    "observations_since_classification"
                ],
                "since_new": result.observations_since_classification,
                "pass": comparison["pass"],
            }
        )
    return {"obs": obs, "aborted": aborted, "error": error}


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


def _import_runtime_modules():
    """Import the runtime modules lazily (setup stage; NOT_RUN on failure)."""
    from jetson_cv.runtime.b2 import B2SlotController, compute_b2_signal
    from jetson_cv.runtime.smallcnn import (
        SmallCNNClassifier,
        create_smallcnn_model,
        preprocess_crop,
    )

    return {
        "B2SlotController": B2SlotController,
        "compute_b2_signal": compute_b2_signal,
        "SmallCNNClassifier": SmallCNNClassifier,
        "create_smallcnn_model": create_smallcnn_model,
        "preprocess_crop": preprocess_crop,
    }


def main(argv=None):
    parser = _JsonArgumentParser()
    parser.add_argument("--limit", default="9")
    raw_limit = None
    try:
        args = parser.parse_args(argv)
        raw_limit = args.limit
        limit = coerce_limit(raw_limit)
    except ValueError as exc:
        report = _fail_report(raw_limit, str(exc), "arguments")
        emit_report(report)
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
        emit_report(report)
        return 1

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_src = os.path.join(repo_root, "..", "src")
    for candidate in (repo_src, os.path.join(SPOT_DIR, "..", "jetson-cv", "src")):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    try:
        with io.open(MANIFEST_PATH, "rb") as handle:
            manifest_bytes = handle.read()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        report["manifest"]["sha256"] = hashlib.sha256(
            manifest_bytes
        ).hexdigest().lower()
    except (IOError, OSError, ValueError) as exc:
        report["error"] = {"stage": "manifest", "message": str(exc)}
        emit_report(report)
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
        emit_report(report)
        return 1
    try:
        validate_frozen_config(config)
    except ValueError as exc:
        report["error"] = {"stage": "config", "message": str(exc)}
        emit_report(report)
        return 1
    report["config"]["thr"] = config.get("thr")
    report["config"]["audit"] = config.get("audit")
    try:
        samples = select_samples(manifest, limit)
    except ValueError as exc:
        report["error"] = {"stage": "selection", "message": str(exc)}
        emit_report(report)
        return 1
    report["manifest_key"] = samples[0]["manifest_key"]
    report["selection"] = [
        {
            "manifest_key": item["manifest_key"],
            "sequence_index": item["sequence_index"],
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
        emit_report(report)
        return 1

    # ---- Setup boundary: any failure here is NOT_RUN (never FAIL/PASS). ----
    ok, cv2_mod = setup_step(
        report, "import_cv2", lambda: __import__("cv2")
    )
    if not ok:
        emit_report(report)
        return 1
    ok, np_mod = setup_step(
        report, "import_numpy", lambda: __import__("numpy")
    )
    if not ok:
        emit_report(report)
        return 1
    ok, torch_mod = setup_step(
        report, "import_torch", lambda: __import__("torch")
    )
    if not ok:
        emit_report(report)
        return 1
    ok, runtime = setup_step(
        report, "runtime_imports", _import_runtime_modules
    )
    if not ok:
        emit_report(report)
        return 1
    B2SlotController = runtime["B2SlotController"]
    compute_b2_signal = runtime["compute_b2_signal"]
    SmallCNNClassifier = runtime["SmallCNNClassifier"]
    create_smallcnn_model = runtime["create_smallcnn_model"]
    preprocess_crop = runtime["preprocess_crop"]
    report["environment"] = environment_report(
        {"torch": torch_mod, "cv2": cv2_mod, "numpy": np_mod}
    )

    ok, device_replay = setup_step(
        report,
        "reference_module",
        lambda: load_reference_module(REFERENCE_PATH),
    )
    if not ok:
        emit_report(report)
        return 1

    ok, reference_net = setup_step(
        report,
        "reference_model_create",
        lambda: create_smallcnn_model(torch_module=torch_mod),
    )
    if not ok:
        emit_report(report)
        return 1
    ok, state = setup_step(
        report,
        "weight_load",
        lambda: torch_mod.load(WEIGHT_PATH, map_location="cpu"),
    )
    if not ok:
        emit_report(report)
        return 1
    ok, _ignored = setup_step(
        report,
        "reference_state_dict",
        lambda: reference_net.load_state_dict(state, strict=True),
    )
    if not ok:
        emit_report(report)
        return 1
    ok, _ignored = setup_step(
        report, "reference_eval", reference_net.eval
    )
    if not ok:
        emit_report(report)
        return 1
    ok, cuda_available = setup_step(
        report,
        "cuda_probe",
        lambda: bool(torch_mod.cuda.is_available()),
    )
    if not ok:
        emit_report(report)
        return 1
    if not cuda_available:
        report["status"] = STATUS_NOT_RUN
        report["match"] = False
        report["error"] = {
            "stage": "cuda_probe",
            "message": (
                "cuda_probe: CUDA is required for the Nano baseline run; "
                "refusing silent CPU fallback"
            ),
        }
        emit_report(report)
        return 1
    ok, reference_net = setup_step(
        report, "reference_cuda", reference_net.cuda
    )
    if not ok:
        emit_report(report)
        return 1

    recorded = []
    ok, reference_clf = setup_step(
        report,
        "reference_classifier",
        lambda: _recording_classifier(reference_net, torch_mod, recorded),
    )
    if not ok:
        emit_report(report)
        return 1

    ok, adapter_model = setup_step(
        report,
        "adapter_model_create",
        lambda: create_smallcnn_model(torch_module=torch_mod),
    )
    if not ok:
        emit_report(report)
        return 1
    ok, _ignored = setup_step(
        report,
        "adapter_state_dict",
        lambda: adapter_model.load_state_dict(state, strict=True),
    )
    if not ok:
        emit_report(report)
        return 1
    ok, _ignored = setup_step(
        report, "adapter_eval", adapter_model.eval
    )
    if not ok:
        emit_report(report)
        return 1
    ok, adapter_model = setup_step(
        report, "adapter_cuda", adapter_model.cuda
    )
    if not ok:
        emit_report(report)
        return 1
    ok, adapter = setup_step(
        report,
        "adapter_classifier",
        lambda: SmallCNNClassifier(adapter_model, torch_mod, "cuda"),
    )
    if not ok:
        emit_report(report)
        return 1

    report["environment"] = environment_report(
        {"torch": torch_mod, "cv2": cv2_mod, "numpy": np_mod}
    )

    # ---- Comparison execution starts here: failures below are FAIL. ----
    all_match = True
    counters = new_comparison_counters()
    status = STATUS_PASS
    for sample in samples:
        seq_report = {"sequence_index": sample["sequence_index"], "obs": []}
        try:
            crops = load_dataset_crops(
                sample["rel_paths"], SPOT_DIR, cv2_mod.imread
            )
        except CropLoadError as exc:
            all_match = False
            status = STATUS_FAIL
            seq_report.update(
                sequence_failure(
                    counters,
                    "dataset",
                    sample["observation_count"],
                    "dataset_crop_read",
                    exc,
                )
            )
            report["sequences"].append(seq_report)
            continue
        sequence = [
            (crop, label) for crop, label in zip(crops, sample["labels"])
        ]
        del recorded[:]
        try:
            ref_recs, _stages = device_replay.run_policy(
                sequence, reference_clf, "B2", config, None
            )
        except Exception as exc:
            all_match = False
            status = STATUS_FAIL
            seq_report.update(
                sequence_failure(
                    counters,
                    "dataset",
                    sample["observation_count"],
                    "reference_run_policy",
                    exc,
                )
            )
            report["sequences"].append(seq_report)
            continue
        ref_predictions = list(recorded)
        try:
            ref_signals = [
                device_replay.sig_of(crop) for crop, _label in sequence
            ]
        except Exception as exc:
            all_match = False
            status = STATUS_FAIL
            seq_report.update(
                sequence_failure(
                    counters,
                    "dataset",
                    sample["observation_count"],
                    "reference_signal",
                    exc,
                )
            )
            report["sequences"].append(seq_report)
            continue
        try:
            ref_diagnostics = reconstruct_reference_diagnostics(
                ref_signals, ref_recs
            )
        except Exception as exc:
            all_match = False
            status = STATUS_FAIL
            seq_report.update(
                sequence_failure(
                    counters,
                    "dataset",
                    sample["observation_count"],
                    "reference_diagnostics",
                    exc,
                )
            )
            report["sequences"].append(seq_report)
            continue
        controller, controller_error = create_controller_or_fail(
            lambda slot_id: B2SlotController(slot_id, adapter),
            "CONFORMANCE",
            counters,
            "dataset",
            sample["observation_count"],
            "controller_construction",
        )
        if controller_error is not None:
            all_match = False
            status = STATUS_FAIL
            seq_report.update(controller_error)
            report["sequences"].append(seq_report)
            continue
        outcome = compare_sequence(
            "dataset",
            sequence,
            ref_recs,
            ref_predictions,
            ref_signals,
            ref_diagnostics,
            controller,
            counters,
            runtime_tensor=preprocess_crop,
            reference_tensor=lambda crop: reference_preprocess_crop(
                crop, cv2_mod, np_mod
            ),
            runtime_signal=compute_b2_signal,
            array_equal=_array_equal,
        )
        seq_report.update(outcome)
        if outcome["aborted"] or not all(
            row.get("pass") for row in outcome["obs"]
        ):
            all_match = False
            status = STATUS_FAIL
        report["sequences"].append(seq_report)

    # Deterministic audit-control sequence: one repeated crop exercises the
    # periodic audit without any change trigger. Any failure aborts the whole
    # control sequence; the unprocessed tail is counted exactly once.
    first_rel = samples[0]["rel_paths"][0]
    control_crops = None
    planned_control = AUDIT_CONTROL_LENGTH
    control_stage = "audit_crop_read"
    control_report = {}
    control_compared_before = counters["audit_control_compared"]
    control_failed_before = counters["audit_control_failed"]
    try:
        first_crop = load_dataset_crops(
            [first_rel], SPOT_DIR, cv2_mod.imread
        )[0]
        control_crops = build_audit_control(first_crop)
        planned_control = len(control_crops)
        control_sequence = [(crop, 0) for crop in control_crops]
        del recorded[:]
        control_stage = "audit_reference_run"
        control_ref_recs, _control_stages = device_replay.run_policy(
            control_sequence, reference_clf, "B2", config, None
        )
        control_ref_predictions = list(recorded)
        control_stage = "audit_reference_signal"
        control_ref_signals = [
            device_replay.sig_of(crop) for crop, _label in control_sequence
        ]
        control_stage = "audit_reference_diagnostics"
        control_ref_diagnostics = reconstruct_reference_diagnostics(
            control_ref_signals, control_ref_recs
        )
        control_stage = "audit_controller_construction"
        control_controller, controller_error = create_controller_or_fail(
            lambda slot_id: B2SlotController(slot_id, adapter),
            "AUDIT_CONTROL",
            counters,
            "audit_control",
            planned_control,
            "audit_controller_construction",
        )
        if controller_error is not None:
            all_match = False
            status = STATUS_FAIL
            control_report = dict(controller_error)
            control_report.update(
                {
                    "length": planned_control,
                    "source_rel": first_rel,
                    "aborted": True,
                }
            )
        else:
            control_stage = "audit_compare"
            outcome = compare_sequence(
                "audit_control",
                control_sequence,
                control_ref_recs,
                control_ref_predictions,
                control_ref_signals,
                control_ref_diagnostics,
                control_controller,
                counters,
                runtime_tensor=None,
                reference_tensor=None,
                runtime_signal=compute_b2_signal,
                array_equal=_array_equal,
            )
            control_obs = outcome["obs"]
            passed = bool(control_obs) and not outcome["aborted"] and all(
                row.get("pass") for row in control_obs
            )
            control_report = {
                "length": len(control_crops),
                "source_rel": first_rel,
                "obs": control_obs,
                "aborted": outcome["aborted"],
                "error": outcome["error"],
                "pass": passed,
            }
            if not passed:
                all_match = False
                status = STATUS_FAIL
    except Exception as exc:
        all_match = False
        status = STATUS_FAIL
        accounted = (
            counters["audit_control_compared"] - control_compared_before
        ) + (counters["audit_control_failed"] - control_failed_before)
        remaining = planned_control - accounted
        if remaining > 0:
            record_failed_observations(
                counters, "audit_control", remaining
            )
        control_report = {
            "length": planned_control,
            "source_rel": first_rel,
            "obs": [],
            "aborted": True,
            "error": "%s: %s" % (control_stage, exc),
            "pass": False,
        }
    report["audit_control"] = control_report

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
            report["error"] = {
                "stage": "comparison",
                "message": (
                    "comparison started but produced no successful "
                    "comparisons; see sequences/audit_control for stage "
                    "details"
                ),
            }
    emit_report(report)
    return exit_code_for_status(report["status"])


if __name__ == "__main__":
    sys.exit(main())
