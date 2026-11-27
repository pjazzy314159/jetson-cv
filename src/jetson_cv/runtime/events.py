"""Versioned structured-event schema and deterministic run identity (Phase 4.7C).

Events are the structured record of *slot state* changes produced by the replay
runtime. They are derived only from successful B2 classifications; retained
observations and failed classifier calls produce no event.

Determinism
-----------
``event_id`` and ``run_id`` are derived from content, never from the clock or a
random UUID:

- ``fingerprint`` = SHA-256 over canonical JSON of
  ordered manifest **image content hashes**, the normalized ROI configuration,
  the frame stride, the frozen B2 configuration, the classifier kind, and the
  SmallCNN weight SHA-256 when the real classifier is used. Absolute temporary
  paths are deliberately *not* part of the identity (a manifest digest covers
  the content), so the same inputs in a different directory yield the same run
  identity.
- ``run_id`` = ``"run-" + fingerprint[:16]``.
- ``event_id`` = ``"evt-" + sha256(run_id | event_index | frame | slot | type)[:16]``.

Event schema v1 fields: ``event_schema_version``, ``event_id``, ``run_id``,
``run_fingerprint``, ``event_index``, ``frame_index``, ``image``, ``slot_id``,
``event_type``, ``previous_class`` (null for initialization), ``current_class``,
``b2_reason``, ``b2_observation_index``, ``classifier_kind``.

No wall-clock capture timestamp is recorded: the source is a still-image
sequence whose timestamps are synthetic.

Python 3.6 compatible; stdlib only.
"""

import hashlib
import io
import json

EVENT_SCHEMA_VERSION = 1

STATUS_COMPLETE = "COMPLETE"
STATUS_PARTIAL = "PARTIAL"
STATUS_FAILED = "FAILED"
STATUSES = (STATUS_COMPLETE, STATUS_PARTIAL, STATUS_FAILED)

#: Error categories kept distinct in reports.
ERROR_FRAME_READ = "frame_read"
ERROR_CROP_GEOMETRY = "crop_geometry"
ERROR_CLASSIFIER = "classifier"
ERROR_PREVIEW = "preview"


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


def compute_run_identity(manifest_digests, roi_config, stride,
                         threshold, audit_interval, classifier_kind,
                         weight_sha256=None):
    """Return ``{"run_fingerprint": ..., "run_id": ...}`` for a replay run."""
    provenance = {
        "manifest_digests": list(manifest_digests),
        "roi": normalized_roi(roi_config),
        "stride": int(stride),
        "b2": {
            "threshold": float(threshold),
            "audit_interval": int(audit_interval),
        },
        "classifier_kind": classifier_kind,
        "weight_sha256": weight_sha256,
    }
    fingerprint = hashlib.sha256(
        canonical_json(provenance).encode("utf-8")
    ).hexdigest()
    return {
        "run_fingerprint": fingerprint,
        "run_id": "run-" + fingerprint[:16],
        "provenance": provenance,
    }


def make_event(run_id, run_fingerprint, event_index, frame_index, image,
               slot_id, event_type, previous_class, current_class,
               b2_reason, b2_observation_index, classifier_kind):
    """Build one schema-v1 event record with a deterministic ``event_id``."""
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
        "image": image,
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


def write_jsonl(path, records):
    """Write records as JSONL with deterministic key order and endings."""
    lines = [canonical_json(record) + "\n" for record in records]
    with io.open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(lines))
