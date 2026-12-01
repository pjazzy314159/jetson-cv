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
import math
import re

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

#: ``image_id`` = frame ordinal + content-SHA prefix, e.g. ``f0003-1a2b3c4d5e6f``.
IMAGE_ID_PATTERN = re.compile(r"^f[0-9]{4,}-[0-9a-f]{12}$")

#: Portable reference: relative, POSIX separators, no drive/UNC/root/``..``.
_DRIVE_PATTERN = re.compile(r"^[A-Za-z]:")
_UNSAFE_REF_CHARS = re.compile(r"[\x00-\x1f]")
_LABEL_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

SUPPORTED_DEVICES = ("cpu", "cuda")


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
    """Return a portable image identifier: frame ordinal + content hash.

    ``frame_index`` must be a non-negative integer (booleans rejected) and
    ``content_sha256`` must be exactly 64 lowercase hexadecimal characters, so
    the identifier format is ``f<ordinal>-<12 hex chars>``.
    """
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError("frame_index must be an integer")
    if frame_index < 0:
        raise ValueError("frame_index must be >= 0, got %r" % (frame_index,))
    if not isinstance(content_sha256, str) or len(content_sha256) != 64:
        raise ValueError("content_sha256 must be a 64-character hex digest")
    if content_sha256 != content_sha256.lower():
        raise ValueError("content_sha256 must be lowercase hexadecimal")
    try:
        int(content_sha256, 16)
    except ValueError:
        raise ValueError("content_sha256 must be hexadecimal")
    return "f%04d-%s" % (frame_index, content_sha256[:12])


def sanitize_image_ref(label):
    """Return a portable relative reference, or ``None`` when not portable.

    A portable reference is relative, uses POSIX separators, and contains no
    drive prefix, no leading slash/backslash (POSIX or UNC), no empty, ``.`` or
    ``..`` component, and no control characters. Control characters are checked
    on the **raw** value, before any trimming, so a label with a leading or
    trailing tab/newline/NUL is rejected rather than silently normalized; only
    ordinary surrounding spaces are trimmed.
    """
    if not isinstance(label, str):
        return None
    if _UNSAFE_REF_CHARS.search(label):
        return None
    text = label.strip(" ").replace("\\", "/")
    if not text:
        return None
    if _DRIVE_PATTERN.match(text):
        return None
    if text.startswith("/"):
        return None
    while text.startswith("./"):
        text = text[2:]
    if not text:
        return None
    parts = text.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            return None
    return text


def portable_image_ref(entry, frame_index):
    """Return a portable label for one manifest entry.

    Portable relative entries are normalized and kept (they are the authored
    provenance). Anything else — an absolute Windows/POSIX path, a UNC path, a
    traversal label — is replaced by a stable label built from the frame
    ordinal and a sanitized basename, so no drive, username or parent
    directory can leak. ``image_id`` remains the identity.
    """
    clean = sanitize_image_ref(entry)
    if clean is not None:
        return clean
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError("frame_index must be an integer")
    text = entry if isinstance(entry, str) else ""
    text = text.replace("\\", "/").rstrip("/")
    base = text.split("/")[-1] if text else ""
    base = _LABEL_SAFE_CHARS.sub("_", base).strip("._-")
    if not base:
        base = "image"
    return "frame_%04d-%s" % (frame_index, base)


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

    Auto-derivation policy: this function never *claims* reproducibility it
    cannot support. When required information is missing it returns an opaque
    descriptor (``{"kind": kind, "opaque": true}``), which the report marks
    ``reproducible: false``.

    - ``injected_test_double``: ``{"kind", "threshold"}`` — the threshold comes
      from the caller or from the documented ``threshold`` attribute of
      :class:`~jetson_cv.runtime.image_replay.MeanIntensityTestClassifier`;
    - ``actual_smallcnn``: ``{"kind", "weight_sha256", "device"}`` — both the
      verified weight SHA **and** the execution device are required.

    :func:`validate_classifier_descriptor` is stricter: it rejects a supplied
    descriptor that claims ``actual_smallcnn`` without a device or SHA, so a
    caller cannot bypass this by passing a descriptor directly.
    """
    if kind == CLASSIFIER_KIND_TEST_DOUBLE:
        if threshold is None:
            threshold = getattr(classifier, "threshold", None)
        if threshold is None or _finite_number(threshold) is None:
            return {"kind": kind, "opaque": True}
        return {"kind": kind, "threshold": float(threshold)}
    if kind == CLASSIFIER_KIND_ACTUAL:
        if not _is_hex_digest(weight_sha256) or device not in SUPPORTED_DEVICES:
            return {"kind": kind, "opaque": True}
        return {
            "kind": kind,
            "weight_sha256": str(weight_sha256).lower(),
            "device": str(device),
        }
    raise ValueError("unknown classifier kind %r" % (kind,))


def descriptor_is_reproducible(descriptor):
    """True when the descriptor fully identifies the classifier behaviour."""
    return not bool(descriptor.get("opaque"))


_DESCRIPTOR_KEYS = {
    CLASSIFIER_KIND_TEST_DOUBLE: frozenset(("kind", "threshold", "opaque")),
    CLASSIFIER_KIND_ACTUAL: frozenset(("kind", "weight_sha256", "device",
                                       "opaque")),
}


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def validate_classifier_descriptor(descriptor, classifier_kind,
                                   classifier=None):
    """Validate a classifier descriptor against its kind (and object).

    Returns a normalized copy. Raises :class:`ValueError` when the descriptor
    is malformed, does not describe ``classifier_kind``, or contradicts the
    object it claims to describe (for example a test-double threshold that
    differs from the actual classifier's ``threshold``). Known parameters are
    never silently replaced with guessed values.
    """
    if not isinstance(descriptor, dict):
        raise ValueError("classifier descriptor must be an object")
    try:
        # allow_nan=False also rejects NaN/Infinity, which would otherwise be
        # serialised as non-standard JSON tokens.
        json.dumps(descriptor, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "classifier descriptor must be strict JSON data: %s" % (exc,)
        )
    kind = descriptor.get("kind")
    if kind != classifier_kind:
        raise ValueError(
            "classifier descriptor kind %r does not match classifier_kind %r"
            % (kind, classifier_kind)
        )
    allowed = _DESCRIPTOR_KEYS.get(kind)
    if allowed is None:
        raise ValueError("unknown classifier kind %r" % (kind,))
    extra = sorted(set(descriptor) - allowed)
    if extra:
        raise ValueError("unknown classifier descriptor keys: %s"
                         % (", ".join(extra),))

    normalized = {"kind": kind}
    opaque = descriptor.get("opaque", False)
    if not isinstance(opaque, bool):
        raise ValueError("classifier descriptor 'opaque' must be a boolean")
    if opaque:
        normalized["opaque"] = True
        return normalized

    if kind == CLASSIFIER_KIND_TEST_DOUBLE:
        threshold = _finite_number(descriptor.get("threshold"))
        if threshold is None:
            raise ValueError(
                "injected_test_double descriptor requires a finite threshold"
            )
        if classifier is not None:
            actual = getattr(classifier, "threshold", None)
            if actual is not None:
                actual = _finite_number(actual)
                if actual is None or actual != threshold:
                    raise ValueError(
                        "descriptor threshold %r does not match the classifier "
                        "threshold %r" % (threshold, getattr(classifier,
                                                             "threshold", None))
                    )
        normalized["threshold"] = threshold
        return normalized

    weight_sha256 = descriptor.get("weight_sha256")
    if not _is_hex_digest(weight_sha256) or weight_sha256 != weight_sha256.lower():
        raise ValueError(
            "actual_smallcnn descriptor requires a lowercase 64-character "
            "weight SHA-256"
        )
    device = descriptor.get("device")
    if device is None:
        raise ValueError(
            "actual_smallcnn descriptor requires an explicit execution device "
            "(%s)" % (", ".join(SUPPORTED_DEVICES),)
        )
    if device not in SUPPORTED_DEVICES:
        raise ValueError(
            "unsupported device %r (expected one of %s)"
            % (device, ", ".join(SUPPORTED_DEVICES))
        )
    normalized["weight_sha256"] = weight_sha256
    normalized["device"] = device
    return normalized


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
    # Public callers must not bypass validation by calling this directly.
    descriptor = validate_classifier_descriptor(
        dict(classifier_descriptor),
        dict(classifier_descriptor).get("kind"),
    )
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

    run_id = event.get("run_id")
    fingerprint = event.get("run_fingerprint")
    if _is_non_empty_str(run_id) and _is_hex_digest(fingerprint):
        if run_id != "run-" + fingerprint[:16]:
            problems.append(
                "run_id %r does not match run_fingerprint prefix" % (run_id,)
            )

    image_id_value = event.get("image_id")
    if _is_non_empty_str(image_id_value):
        if not IMAGE_ID_PATTERN.match(image_id_value):
            problems.append(
                "image_id %r must be 'f<ordinal>-<12 hex chars>'" % (image_id_value,)
            )
        else:
            ordinal = int(image_id_value[1:image_id_value.index("-")])
            frame_index_value = event.get("frame_index")
            if _is_int(frame_index_value) and ordinal != frame_index_value:
                problems.append(
                    "image_id ordinal %d does not match frame_index %d"
                    % (ordinal, frame_index_value)
                )

    image_ref_value = event.get("image_ref")
    if _is_non_empty_str(image_ref_value):
        if sanitize_image_ref(image_ref_value) != image_ref_value:
            problems.append(
                "image_ref %r is not a portable relative reference"
                % (image_ref_value,)
            )

    index_value = event.get("event_index")
    if _is_int(index_value) and _is_non_empty_str(run_id) and _is_int(
            event.get("frame_index")) and _is_non_empty_str(
                event.get("slot_id")) and _is_non_empty_str(
                    event.get("event_type")):
        expected_id = make_event(
            run_id, fingerprint, index_value, event["frame_index"],
            image_id_value, image_ref_value, event["slot_id"],
            event["event_type"], event.get("previous_class"),
            event.get("current_class"), event.get("b2_reason"),
            event["b2_observation_index"] if _is_int(
                event.get("b2_observation_index")) else 0,
            event.get("classifier_kind"),
        )["event_id"]
        if event.get("event_id") != expected_id:
            problems.append(
                "event_id %r does not match its contents (expected %r)"
                % (event.get("event_id"), expected_id)
            )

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


def validate_event_sequence(events, slot_order=None):
    """Validate a sequence: identity, contiguity, ordering, uniqueness.

    ``slot_order`` optionally supplies the configured ROI slot order, enabling
    the per-frame slot-order check.
    """
    problems = []
    if isinstance(events, (str, bytes)) or events is None:
        raise EventSchemaError(["event sequence must be a list of events"])
    try:
        items = list(events)
    except TypeError:
        raise EventSchemaError(["event sequence must be a list of events"])
    if slot_order is not None:
        slot_order = list(slot_order)
        if len(set(slot_order)) != len(slot_order):
            raise EventSchemaError(["slot_order must contain unique slot IDs"])

    seen_ids = set()
    seen_positions = set()
    last_index = None
    last_frame = None
    last_slot_rank = None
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
            if last_index is None and index != 0:
                problems.append(
                    "event[%d]: event_index must start at 0, got %d"
                    % (position, index)
                )
            if last_index is not None and index != last_index + 1:
                problems.append(
                    "event[%d]: event_index must be contiguous, got %d after %d"
                    % (position, index, last_index)
                )
            last_index = index

        frame_index = event.get("frame_index")
        if _is_int(frame_index):
            if last_frame is not None and frame_index < last_frame:
                problems.append(
                    "event[%d]: frame_index must not decrease, got %d after %d"
                    % (position, frame_index, last_frame)
                )
            if last_frame is not None and frame_index != last_frame:
                last_slot_rank = None
            last_frame = frame_index

        slot_id = event.get("slot_id")
        key = (frame_index, slot_id)
        if key in seen_positions:
            problems.append(
                "event[%d]: duplicate event for frame %r slot %r"
                % (position, frame_index, slot_id)
            )
        seen_positions.add(key)

        if slot_order is not None and _is_int(frame_index) and isinstance(
                slot_id, str):
            if slot_id not in slot_order:
                problems.append(
                    "event[%d]: slot %r is not in slot_order" % (position, slot_id)
                )
            else:
                rank = slot_order.index(slot_id)
                if last_slot_rank is not None and rank <= last_slot_rank:
                    problems.append(
                        "event[%d]: slots within a frame must follow slot_order"
                        % (position,)
                    )
                last_slot_rank = rank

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
