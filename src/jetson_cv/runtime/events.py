"""Versioned structured-event schema, run identity and schema validation.

Phase 4.7C introduced events; Phase 4.7D hardens their provenance:

- the **classifier descriptor** is an explicit, JSON-serialisable record of
  every behaviour-affecting classifier parameter and is part of the run
  fingerprint;
- image references are **portable**: ``image_id`` (frame ordinal + content
  SHA-256) plus ``image_ref`` (manifest-relative label). Absolute local paths
  never appear in deterministic report or event fields;
- :func:`validate_event` / :func:`validate_event_sequence` check schema v1
  explicitly instead of relying on "field exists" assertions.

Determinism
-----------
``run_fingerprint`` = SHA-256 over canonical JSON of the ordered image content
hashes, the normalized ROI configuration, the frame stride, the frozen B2
configuration, and the classifier descriptor. ``run_id`` is a prefix of that
fingerprint; ``event_id`` is a hash of ``run_id|event_index|frame|slot|type``.
No clocks, random values, object reprs or memory addresses are involved.

Event schema v1 fields (exact set, no extras)::

    event_schema_version (1)
    event_id, run_id, run_fingerprint        non-empty strings
    event_index, frame_index                 non-negative ints
    image_id, image_ref, slot_id, event_type non-empty strings
    previous_class                           null only for initialization, else 0/1
    current_class                            0/1
    b2_reason                                first_observation | change | periodic_audit
    b2_observation_index                     non-negative int
    classifier_kind                          non-empty string

There is no wall-clock capture timestamp in schema v1.

Python 3.6 compatible; stdlib only.
"""

import hashlib
import io
import json

from .state import EVENT_CHANGED, EVENT_CONFIRMED, EVENT_INITIALIZED

EVENT_SCHEMA_VERSION = 1

STATUS_COMPLETE = "COMPLETE"
STATUS_PARTIAL = "PARTIAL"
STATUS_FAILED = "FAILED"
STATUSES = (STATUS_COMPLETE, STATUS_PARTIAL, STATUS_FAILED)

#: Error categories kept distinct in reports. ``b2_processing`` covers signal
#: or controller failures that happen *before* the classifier callable runs.
ERROR_FRAME_READ = "frame_read"
ERROR_CROP_GEOMETRY = "crop_geometry"
ERROR_B2_PROCESSING = "b2_processing"
ERROR_CLASSIFIER = "classifier"
ERROR_PREVIEW = "preview"

B2_REASONS = ("first_observation", "change", "periodic_audit")

EVENT_FIELDS = (
    "event_schema_version",
    "event_id",
    "run_id",
    "run_fingerprint",
    "event_index",
    "frame_index",
    "image_id",
    "image_ref",
    "slot_id",
    "event_type",
    "previous_class",
    "current_class",
    "b2_reason",
    "b2_observation_index",
    "classifier_kind",
)

CLASSIFIER_KIND_TEST_DOUBLE = "injected_test_double"
CLASSIFIER_KIND_ACTUAL = "actual_smallcnn"


class EventSchemaError(ValueError):
    """Raised when an event (or event sequence) violates schema v1."""

    def __init__(self, problems):
        self.problems = list(problems)
        ValueError.__init__(
            self, "invalid event: " + "; ".join(self.problems)
        )


# ------------------------------------------------------------------ identity


def canonical_json(value):
    """Return canonical JSON text (sorted keys, no insignificant spaces)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def file_sha256(path):
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with io.open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def image_id(frame_index, content_sha256):
    """Return a portable image identifier: frame ordinal + content hash."""
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError("frame_index must be an integer")
    if not isinstance(content_sha256, str) or len(content_sha256) < 12:
        raise ValueError("content_sha256 must be a hex digest string")
    return "f%04d-%s" % (frame_index, content_sha256[:12])


def normalized_roi(config):
    """Return a stable, order-preserving description of a parsed ROI config."""
    return {
        "schema_version": config.schema_version,
        "camera_id": config.camera_id,
        "reference_frame": {"width": config.width, "height": config.height},
        "coordinate_convention": config.coordinate_convention,
        "slots": [
            {
                "slot_id": slot.slot_id,
                "polygon": [[round(float(x), 9), round(float(y), 9)]
                            for x, y in slot.polygon],
            }
            for slot in config.slots
        ],
    }


def build_classifier_descriptor(kind, classifier=None, threshold=None,
                                weight_sha256=None, device=None):
    """Return an explicit classifier descriptor for run identity.

    Every behaviour-affecting parameter must be recorded. Known modes:

    - ``injected_test_double``: ``{"kind", "threshold"}`` (the threshold comes
      from the caller or from the documented ``threshold`` attribute of
      :class:`~jetson_cv.runtime.image_replay.MeanIntensityTestClassifier`);
    - ``actual_smallcnn``: ``{"kind", "weight_sha256", "device"}``.

    A classifier whose parameters cannot be described is marked
    ``{"opaque": true}`` and the run is reported as non-reproducible, rather
    than guessing what it does.
    """
    if kind == CLASSIFIER_KIND_TEST_DOUBLE:
        if threshold is None:
            threshold = getattr(classifier, "threshold", None)
        if threshold is None:
            return {"kind": kind, "opaque": True}
        return {"kind": kind, "threshold": float(threshold)}
    if kind == CLASSIFIER_KIND_ACTUAL:
        descriptor = {"kind": kind}
        if weight_sha256:
            descriptor["weight_sha256"] = str(weight_sha256).lower()
        else:
            descriptor["opaque"] = True
        if device:
            descriptor["device"] = str(device)
        return descriptor
    raise ValueError("unknown classifier kind %r" % (kind,))


def descriptor_is_reproducible(descriptor):
    """True when the descriptor fully identifies the classifier behaviour."""
    return not bool(descriptor.get("opaque"))


def compute_run_identity(manifest_digests, roi_config, stride,
                         threshold, audit_interval, classifier_kind=None,
                         weight_sha256=None, classifier_descriptor=None):
    """Return run identity for a replay run.

    ``classifier_descriptor`` is the authoritative input; ``classifier_kind``
    and ``weight_sha256`` are accepted for compatibility and are folded into a
    descriptor when no explicit one is supplied.
    """
    if classifier_descriptor is None:
        if classifier_kind is None:
            raise ValueError(
                "classifier_descriptor or classifier_kind is required"
            )
        classifier_descriptor = build_classifier_descriptor(
            classifier_kind, weight_sha256=weight_sha256
        )
    descriptor = dict(classifier_descriptor)
    provenance = {
        "manifest_digests": list(manifest_digests),
        "roi": normalized_roi(roi_config),
        "stride": int(stride),
        "b2": {
            "threshold": float(threshold),
            "audit_interval": int(audit_interval),
        },
        "classifier": descriptor,
    }
    fingerprint = hashlib.sha256(
        canonical_json(provenance).encode("utf-8")
    ).hexdigest()
    reproducible = descriptor_is_reproducible(descriptor)
    return {
        "run_fingerprint": fingerprint,
        "run_id": "run-" + fingerprint[:16],
        "provenance": provenance,
        "classifier_descriptor": descriptor,
        "reproducible": reproducible,
    }


# ------------------------------------------------------------------- events


def make_event(run_id, run_fingerprint, event_index, frame_index, image_id,
               image_ref, slot_id, event_type, previous_class, current_class,
               b2_reason, b2_observation_index, classifier_kind):
    """Build one schema-v1 event with a deterministic ``event_id``."""
    if isinstance(event_index, bool) or not isinstance(event_index, int):
        raise ValueError("event_index must be an integer")
    key = "|".join((
        run_id,
        str(event_index),
        str(int(frame_index)),
        slot_id,
        event_type,
    ))
    event_id = "evt-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return {
        "event_schema_version": EVENT_SCHEMA_VERSION,
        "event_id": event_id,
        "run_id": run_id,
        "run_fingerprint": run_fingerprint,
        "event_index": int(event_index),
        "frame_index": int(frame_index),
        "image_id": image_id,
        "image_ref": image_ref,
        "slot_id": slot_id,
        "event_type": event_type,
        "previous_class": previous_class,
        "current_class": current_class,
        "b2_reason": b2_reason,
        "b2_observation_index": int(b2_observation_index),
        "classifier_kind": classifier_kind,
    }


def event_counts(events):
    """Return ``{event_type: count}`` for a list of events."""
    counts = {}
    for event in events:
        counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1
    return counts


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _is_class_id(value):
    return _is_int(value) and value in (0, 1)


def _is_hex_digest(value, length=64):
    if not _is_non_empty_str(value) or len(value) != length:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def event_problems(event):
    """Return a list of schema-v1 problems for one event (empty when valid)."""
    problems = []
    if not isinstance(event, dict):
        return ["event must be an object, got %r" % (type(event).__name__,)]

    missing = [key for key in EVENT_FIELDS if key not in event]
    if missing:
        problems.append("missing keys: %s" % (", ".join(missing),))
    extra = sorted(set(event) - set(EVENT_FIELDS))
    if extra:
        problems.append("unknown keys: %s" % (", ".join(extra),))
    if problems:
        return problems

    if not _is_int(event["event_schema_version"]):
        problems.append("event_schema_version must be an integer")
    elif event["event_schema_version"] != EVENT_SCHEMA_VERSION:
        problems.append(
            "event_schema_version must be %d, got %r"
            % (EVENT_SCHEMA_VERSION, event["event_schema_version"])
        )

    for key in ("event_id", "run_id", "slot_id", "image_id", "image_ref",
                "classifier_kind"):
        if not _is_non_empty_str(event.get(key)):
            problems.append("%s must be a non-empty string" % (key,))

    if not _is_hex_digest(event.get("run_fingerprint")):
        problems.append("run_fingerprint must be a 64-character hex digest")

    for key in ("event_index", "frame_index", "b2_observation_index"):
        value = event.get(key)
        if not _is_int(value) or value < 0:
            problems.append("%s must be a non-negative integer" % (key,))

    event_type = event.get("event_type")
    if event_type not in (EVENT_INITIALIZED, EVENT_CHANGED, EVENT_CONFIRMED):
        problems.append("event_type %r is not a schema v1 event type" % (event_type,))

    previous = event.get("previous_class")
    current = event.get("current_class")
    if not _is_class_id(current):
        problems.append("current_class must be the integer 0 or 1")
    if event_type == EVENT_INITIALIZED:
        if previous is not None:
            problems.append("previous_class must be null for initialization")
    else:
        if not _is_class_id(previous):
            problems.append(
                "previous_class must be the integer 0 or 1 for %r" % (event_type,)
            )

    reason = event.get("b2_reason")
    if reason not in B2_REASONS:
        problems.append("b2_reason %r is not a schema v1 reason" % (reason,))
    else:
        if reason == "first_observation" and event_type != EVENT_INITIALIZED:
            problems.append(
                "first_observation must initialize the slot, got %r" % (event_type,)
            )
        if event_type == EVENT_INITIALIZED and reason != "first_observation":
            problems.append(
                "initialization must come from first_observation, got %r" % (reason,)
            )
        if event_type == EVENT_CHANGED and previous == current:
            problems.append("slot_state_changed requires a different class")

    if event_type == EVENT_CONFIRMED and previous is not None and (
            previous != current):
        problems.append("slot_state_confirmed requires the same class")

    for key in event:
        if "timestamp" in key.lower():
            problems.append("schema v1 has no capture timestamps (%s)" % (key,))
    return problems


def validate_event(event):
    """Validate one event; raises :class:`EventSchemaError` when invalid."""
    problems = event_problems(event)
    if problems:
        raise EventSchemaError(problems)
    return True


def validate_event_sequence(events):
    """Validate a sequence: unique ids, monotonic indices, one run identity."""
    problems = []
    if isinstance(events, (str, bytes)) or events is None:
        raise EventSchemaError(["event sequence must be a list of events"])
    try:
        items = list(events)
    except TypeError:
        raise EventSchemaError(["event sequence must be a list of events"])

    seen_ids = set()
    last_index = None
    run_ids = set()
    fingerprints = set()
    for position, event in enumerate(items):
        for problem in event_problems(event):
            problems.append("event[%d]: %s" % (position, problem))
        if not isinstance(event, dict):
            continue
        event_id = event.get("event_id")
        if event_id in seen_ids:
            problems.append("event[%d]: duplicate event_id %r" % (position, event_id))
        seen_ids.add(event_id)
        index = event.get("event_index")
        if _is_int(index):
            if last_index is not None and index <= last_index:
                problems.append(
                    "event[%d]: event_index must increase, got %d after %d"
                    % (position, index, last_index)
                )
            last_index = index
        if isinstance(event.get("run_id"), str):
            run_ids.add(event["run_id"])
        if isinstance(event.get("run_fingerprint"), str):
            fingerprints.add(event["run_fingerprint"])

    if len(run_ids) > 1:
        problems.append("event sequence mixes run_id values: %s"
                        % (", ".join(sorted(run_ids)),))
    if len(fingerprints) > 1:
        problems.append("event sequence mixes run_fingerprint values")
    if problems:
        raise EventSchemaError(problems)
    return True


# Re-exported so callers importing events get the event-type constants.
EVENT_TYPES_V1 = (EVENT_INITIALIZED, EVENT_CHANGED, EVENT_CONFIRMED)


def write_jsonl(path, records):
    """Write records as JSONL with deterministic key order and endings."""
    lines = [canonical_json(record) + "\n" for record in records]
    with io.open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(lines))
