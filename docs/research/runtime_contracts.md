# Runtime foundation contracts — frame source, ROI schema, observation cadence

Status: **Phase 4.1 foundation, Phase 4.2 B2 per-slot controller, Phase 4.3
SmallCNN adapter, Phase 4.3.1 hardened conformance harness, Phase 4.4C
bounded Nano conformance (PASS, single execution), Phase 4.5A CSI frame
source with bounded Nano capture smoke test (PASS, single execution), and
Phase 4.6B camera-independent ROI-to-crop geometry implemented and
tested**.
Python 3.6 grammar and import-boundary checks pass for the runtime package.
Nano offline conformance **PASSED its bounded check 2026-11-25** (exact
revision 78e3dfb provisioned to an isolated device directory; 18 dataset +
10 audit-control comparisons, all matched; evidence in
`reports/device_audit/`). A bounded 30-frame live CSI capture smoke test
**PASSED 2026-11-25** (exact revision 0686f9d provisioned to an isolated
device directory; camera opened, 30/30 valid frames, dimensions, indices,
timestamps, clean shutdown verified; evidence in `reports/device_audit/`).
Broader on-device validation (continuous streaming, real ROI configuration,
B2 live inference, FPS, power, deployment readiness) remains future work.

This document describes contracts only. It does **not** describe a working live
system:

- CSI/GStreamer camera adapter exists (`CsiCameraFrameSource`, Phase 4.5A);
  no continuous streaming, ROI, or live inference exists.
- No real ROI polygons have been supplied or derived.
- A camera-independent ROI-to-bbox crop **geometry utility** exists
  (`cropping.py`, Phase 4.6B) — it is not a configured deployment pipeline:
  there is no real ROI configuration and no integration with a live frame
  source.
- No live B2 integration exists; the B2 per-slot scheduler is an offline-tested
  component. The SmallCNN adapter is offline-tested with injected fakes on
  Windows; bounded Nano weight/decision conformance PASSED in Phase 4.4C
  (single execution, exact revision, isolated device directory).
- No continuous live-camera operation or end-to-end deployment validation has
  been performed. A bounded 30-frame live CSI capture smoke test PASSED on
  the Nano in Phase 4.5A (camera opening, frame validity, dimensions,
  indices, timestamps, clean shutdown verified); Phase 4.4C additionally
  completed a bounded offline on-device conformance run. Neither establishes
  continuous live-camera behavior or deployment readiness.
- No temporal or decision equivalence with the offline CNRPark-EXT experiment
  is claimed.

## Module layout

| Module | Purpose | Status |
|---|---|---|
| `src/jetson_cv/runtime/frame_source.py` | `Frame`, `FrameSource`, validation, EOF/error classes | Implemented |
| `src/jetson_cv/runtime/adapters.py` | `InMemoryFrameSource`, `VideoFileFrameSource` | Implemented (camera-free; CSI lives in `csi.py`) |
| `src/jetson_cv/runtime/csi.py` | `CsiCameraFrameSource` (Jetson CSI via `nvarguscamerasrc`, bounded appsink, lazy OpenCV) | Host-tested through `LiveSession` in Phase 4.9. Historical 30-frame Nano capture passed in Phase 4.5A at `0686f9d`. |
| `src/jetson_cv/runtime/roi.py` | Versioned ROI schema v1 + validator | Implemented (schema only; no polygons supplied) |
| `src/jetson_cv/runtime/cropping.py` | ROI polygon → axis-aligned bbox → max-side-150 BGR crop | Implemented (geometry only; no real ROI config, no camera) |
| `src/jetson_cv/runtime/mailbox.py` | `LatestFrameMailbox`: capacity-1 thread-safe frame handoff with overwrite counts | Implemented (13 host tests) |
| `src/jetson_cv/runtime/live.py` | `AcquisitionWorker`: continuous acquisition into the mailbox, with telemetry | Implemented (host tests + bounded Nano run, Phase 4.7A) |
| `src/jetson_cv/runtime/image_replay.py` | Ordered image manifest → ROI crop → `frame_stride` cadence → B2 per slot → classifier → status-tagged report | Implemented, host-only (26 tests; synthetic fixtures) |
| `src/jetson_cv/runtime/classifier_binding.py` | Shared classifier primitives (`CLASSIFIER_*`, `CountingClassifierWrapper`, `derive/bind/validate_classifier_descriptor`) re-exported by `image_replay` | Implemented, host-only (Phase 4.8B; lazy concrete-type imports, no heavy deps) |
| `src/jetson_cv/runtime/errors.py` | Neutral `ImageSequenceError` shared by replay and processor | Implemented, host-only (Phase 4.8B) |
| `src/jetson_cv/runtime/live_consumer.py` | `LiveFrameConsumer`: synchronous mailbox → `FrameProcessor` loop with canonical live IDs, overwrite-aware cadence, bounded summary | Implemented, host-only (Phase 4.8B, 22 tests; synthetic frames, no camera) |
| `src/jetson_cv/runtime/state.py` | `SlotStateManager`: last confirmed class per slot, transition classification | Implemented (28 pure-Python tests) |
| `src/jetson_cv/runtime/events.py` | Event schema v1, deterministic run fingerprint and event IDs, JSONL writer | Implemented (with replay tests) |
| `src/jetson_cv/runtime/cadence.py` | `ObservationCadence`, `ObservationCadenceSampler` | Implemented (deployment cadence unset) |
| `src/jetson_cv/runtime/b2.py` | Frozen B2 signal + per-slot scheduler | Implemented offline (immutable config, binary prediction validation; injected classifier) |
| `src/jetson_cv/runtime/smallcnn.py` | SmallCNN adapter (preprocess + loader + classifier) | Implemented offline (Windows fake-torch tests; bounded Nano PASS in Phase 4.4C) |
| `reports/consolidation/check_py36_syntax.py` | Static 3.6 grammar/import check | Implemented |

`jetson_cv/runtime/__init__.py` imports nothing, so importing the package never
loads OpenCV, torch, TensorRT, GStreamer, or camera code.

## 1. Frame-source contract

A frame source yields `Frame` objects in source order.

| Field | Contract |
|---|---|
| `index` | Zero-based `int`, assigned by the source, strictly increasing |
| `image` | BGR `numpy.uint8` array, shape `(height, width, 3)`, positive dimensions |
| `width`, `height` | Derived from `image.shape`; explicit, never inferred from config |
| `capture_timestamp` | Finite seconds from a monotonic clock (`time.monotonic` by default); used for telemetry and, only in `time_interval` cadence, timing |
| `source_timestamp` | Optional finite seconds carried from the source; descriptive only, never trusted for ordering or cadence |

Lifecycle and failure semantics:

| Situation | Behavior |
|---|---|
| Next frame available | `read()` returns a `Frame` |
| End of stream | `read()` returns `None` (not an error, not a repeated frame) |
| Read/decode failure | `read()` raises `FrameReadError`; no stale frame is returned |
| Read after explicit `close()` | `FrameSourceClosedError` |
| Adapter requiring `open()` is read first | `FrameSourceNotOpenError` |
| `close()` | Idempotent; releases resources deterministically |
| Context manager | `__enter__` opens; `__exit__` always closes |

Invalid images (wrong rank, channel count, zero dimensions, non-`uint8` dtype)
raise `FrameValidationError`. Timestamps are validated as finite numbers; string
timestamps are rejected rather than coerced.

## 2. Non-camera adapters

### `InMemoryFrameSource`

- Materializes, validates, and **snapshots** the supplied sequence eagerly.
- Caller mutation of an input array or timestamp list after construction cannot
  change replay data.
- Indices are owned by the source: `0, 1, 2, ...`.
- Optional per-frame `source_timestamps` are copied; length mismatch is rejected.
- Injectable `clock` for deterministic capture timestamps in tests.
- EOF returns `None` repeatedly; `close()` blocks further reads.

This adapter is the deterministic replay/test path. It does not model frame
drops or camera timing.

### `VideoFileFrameSource`

- `open()` is explicit and required before the first `read()`.
- `cv2` is imported lazily inside `open()`; supplying `capture_factory` keeps
  tests free of OpenCV and codecs.
- Decoding contract: `grab()` false means end of stream; `retrieve()` false or
  a non-BGR image raises `FrameReadError`.
- Any exception during a read releases the capture; `close()` releases it too.
- Frame indices come from decode order, never from file metadata.
- `source_timestamp` is derived from `CAP_PROP_POS_MSEC` only when the value is
  positive and finite; otherwise it is `None`. A reported `0` is treated as
  "unavailable" because it cannot be distinguished from an absent timestamp.
- `metadata()` reports `frame_count` and `fps` only when OpenCV reports usable
  values. Missing or implausible values are `None`; they are never invented.
- Video-file replay should use `frame_stride` cadence: file position/timing is
  not a wall-clock capture clock.

## 3. ROI configuration schema v1

Coordinates are normalized to the reference frame using the only supported
convention:

`normalized_topleft_xy`

- origin at the top-left corner,
- x to the right, y downward,
- `0.0` = left/top edge, `1.0` = right/bottom edge,
- every coordinate must be inside `[0, 1]`.

Strict JSON layout (unknown keys are rejected so typos are visible; `<...>`
tokens below are schema placeholders, not literal JSON):

```text
{
  "schema_version": 1,
  "camera_id": "<source-identifier>",
  "reference_frame": {"width": <positive-int>, "height": <positive-int>},
  "coordinate_convention": "normalized_topleft_xy",
  "slots": [
    {
      "slot_id": "<unique-slot-id>",
      "polygon": [[<x>, <y>], [<x>, <y>], [<x>, <y>], ...]
    }
  ]
}
```

No real parking-slot coordinates are committed. Tests use synthetic rectangles
labelled `SYNTHETIC_TEST_FIXTURE`.

Validation (`validate_roi_config` returns `(ok, problems)` and never raises;
`parse_roi_config`/`load_roi_config` raise `ROIConfigError` with every problem):

- `schema_version` must be exactly the integer `1` (bools/strings rejected).
- `camera_id` must be a non-empty string.
- `reference_frame.width`/`height` must be positive integers (bools and floats
  rejected).
- `coordinate_convention` must be `normalized_topleft_xy`.
- `slots` must be a non-empty array with unique, non-empty `slot_id` values.
- Each polygon needs at least three `[x, y]` vertices with finite numeric
  coordinates inside `[0, 1]` (bools, NaN, and infinity rejected).
- Repeated consecutive vertices are rejected.
- Self-intersections (proper crossings, non-adjacent endpoint touches, and
  collinear overlap) are rejected by a tested segment-intersection check.
- Degenerate polygons with area `<= 1e-12` in normalized units are rejected.
- Concave but simple polygons are accepted; convexity is not required.

The validator intentionally does not mask, crop, warp, or resample anything.
The classifier crop geometry is unchanged in this phase.

Reuse note: `jetson_cv.metrics.geometry` provides polygon area and IoU but no
self-intersection check, and it uses `from __future__ import annotations`
(Python 3.7+). The runtime package therefore keeps this small standalone
validator so every runtime module remains importable on Python 3.6.

## 4. Observation-cadence contract

Why it is explicit: the frozen B2 `audit=8` counts observations since the last
classification, not seconds. Frame rate, per-slot scheduling, and dropped
frames therefore change the wall-clock meaning of `audit`. The runtime must not
invent an FPS or silently equate a live cadence with the offline dataset.

The cadence config must state `mode` explicitly. There is no default mode,
stride, interval, or FPS.

### `frame_stride`

```json
{"mode": "frame_stride", "stride": 2}
```

A per-slot observation is emitted for every frame whose source-assigned
zero-based index is a multiple of `stride` (`0, N, 2N, ...`). Capture
timestamps are ignored for the sampling decision. This is the deterministic
video/replay mode.

### `time_interval`

```json
{"mode": "time_interval", "interval_seconds": 0.5}
```

A slot's first successful frame emits an observation. Afterwards an
observation is emitted when:

```text
frame.capture_timestamp - last_emitted_capture_timestamp_for_slot >= interval_seconds
```

Only the monotonic capture clock assigned by the frame source is used; file
timestamps and `source_timestamp` are never used. Timestamps must be
non-decreasing in this mode or `CadenceConfigError` is raised. This mode is
justified only for a source whose capture clock reflects real capture instants.

### Accounting rules

`ObservationCadenceSampler.observations_for(frame)`:

- returns the tuple of slot IDs whose observation is emitted for that frame,
- increments `frames_read`,
- increments each due slot's observation count,
- increments each non-due slot's per-slot `skipped` count,
- increments `skipped_frames` when no slot is due,
- rejects repeated/decreasing frame indices.

A failed frame read produces no observation and no skip: the caller must call
`note_failed_read()`, which increments only `failed_reads`. Per-slot
observation counts, per-slot skips, skipped frames, and failed reads are kept
separately in `stats()`.

The deployment cadence is intentionally unset. Choosing it requires the camera
and scene, and it must not be presented as temporally equivalent to the offline
CNRPark-EXT experiment.

Frame-stride decisions ignore capture timestamps entirely (including backwards
jumps); this avoids wall-clock dependencies in replay. The default in-memory
clock is monotonic, and `time_interval` cadence rejects backwards timestamps.

## 4b. ROI-to-crop geometry (Phase 4.6B)

Implemented in `src/jetson_cv/runtime/cropping.py`. It converts a validated
normalized ROI polygon into a classifier-ready BGR crop using the geometry
reconstructed in Phase 4.6A.1 from the CNR-EXT patch inventory:

1. `normalized_polygon_to_pixel_bounds` — axis-aligned bounding box of the
   polygon, mapped with round-half-up (`floor(v * dim + 0.5)`) on both edges
   so decimal-normalized values are not expanded by a pixel and `1.0` maps to
   the frame size as the **exclusive** end. The rectangle is half-open:
   `[x0, x1) x [y0, y1)`.
2. `crop_slot` / `crop_bounds` — extract that rectangle as an independent
   contiguous BGR `uint8` copy; the source frame is never mutated and no view
   escapes.
3. `resize_max_side` — aspect-preserving resize so the **longer side is
   exactly 150 px**, shorter side rounded (min 1 px), no square forcing, no
   mask, no rotation, no rectification. An already-150-long crop is returned
   without resampling.
4. `roi_to_classifier_crop` — steps 1–3 chained for one slot.

The existing `smallcnn.preprocess_crop` is **unchanged** and stays responsible
for BGR→RGB, 128×128 resize, `/255`, and NCHW; the chain is
`BGR frame → bbox crop → max-side-150 → preprocess_crop → (1, 3, 128, 128)`.

Error policy: a frame whose size differs from the ROI `reference_frame` is
rejected (normalized coordinates would otherwise be silently reinterpreted);
degenerate rectangles, out-of-range polygons, invalid frames, and rectangles
outside the image are rejected. Polygons **touching** the frame edge are valid
and map exactly to the edge — nothing is clipped silently.

Evidence and its limits: the rule matches all 18,982 evaluated CNR-EXT patch
dimensions exactly and nine full-frame comparisons within 0.51 px, with no
margin (0.8×–1.2× box-scale sweep peaks at 1.0×). The original authors'
extraction code is unavailable and the original interpolation kernel is
**NOT VERIFIED**; `INTER_LINEAR` is an explicit choice, not proven parity. No
real camera ROI configuration exists yet, and no accuracy on the deployment
viewpoint is established.

## 4c. Continuous acquisition with bounded handoff (Phase 4.7A)

Two small modules add the acquisition layer without touching the CSI adapter:

```text
CsiCameraFrameSource -> AcquisitionWorker (one producer thread)
                     -> LatestFrameMailbox (capacity exactly 1)
                     -> consumer / runtime loop
```

**`mailbox.LatestFrameMailbox`** — thread-safe single-slot handoff. Publishing
while a frame is pending replaces it and increments `overwritten`; `consume`
waits on a condition variable (no busy-spin) and returns each frame at most
once; `close()` wakes waiters, a pending frame drains once and then `None` is
returned. The original `Frame` object is stored unchanged, so source-assigned
`index`/`capture_timestamp`/`source_timestamp` are preserved and nothing is
invented. Capacity is not configurable. The producer must not mutate an image
after publishing; a consumer that retains or modifies a frame must copy it.

**`live.AcquisitionWorker`** — opens the source once, in the caller's thread
(so open failures are reported synchronously), then runs a single producer
thread that publishes every decoded frame. A `FrameReadError` ends the loop,
is recorded, and the source is closed in that same thread — never concurrently
from another thread — with no silent reconnect and no retry. A read aborted by
the worker's own shutdown is not counted as a camera fault. `request_stop()`
signals without waiting; `stop(timeout)` joins and reports honestly
(`stop_timed_out=True`, `running=True`) if a blocking read prevents exit. A
worker is single-use: restart raises `WorkerStateError`; create a new worker and
source instead.

**Telemetry** (`snapshot()`) keeps counters distinct: `frames_read`,
`frames_published`, `frames_overwritten`, `frames_consumed`, `buffer_depth`,
`buffer_max_depth`, `read_failures`, `running`, `stop_timed_out`,
`last_frame_index`, `last_capture_timestamp`, `elapsed_seconds`, plus
capture-interval mean/min/max/count computed from the source's monotonic
timestamps. No FPS is derived from the nominal GStreamer configuration.

**Bounded smoke test**: `tools/csi_live_smoke.py` (Nano only) acquires a
bounded number of frames (default 300), consumes them through the mailbox with
an optional consumer delay, prints one JSON object, and exits non-zero on
open/read/lifecycle failure. It writes no images and runs no inference.

Nano evidence (2026-11-26, revision `95839a0`): 301 frames / 0 overwrites with
a fast consumer, and 302 frames / 167 consumed / 135 overwritten with a 60 ms
consumer delay; accounting held (`consumed + overwritten = acquired`), buffer
max depth stayed 1, no read failures, clean shutdown.
See `reports/device_audit/phase47a_live_buffer.md`.

## 4d. Host image-sequence replay (Phase 4.7B)

`runtime/image_replay.py` wires the existing pieces into the first end-to-end
slot pipeline, for **still images only** (no camera, no Jetson):

```text
ordered manifest -> ImageSequenceFrameSource -> ROI validation
                 -> cropping.roi_to_classifier_crop -> frame_stride cadence
                 -> one B2SlotController per slot -> classifier -> JSON report
```

- `ImageSequenceFrameSource` takes an explicit ordered list of paths (a bare
  string is rejected: it has no defined order) and decodes lazily in `open()`
  (OpenCV imported there). Frames are validated as BGR `uint8`, must share one
  size, and that size must equal the ROI `reference_frame` exactly. Indices are
  source-owned; `capture_timestamp` comes from the injected clock and
  `source_timestamp` is always `None` (a still carries no capture instant).
- `run_image_replay(...)` uses `frame_stride` cadence only, one controller per
  slot, the frozen B2 policy unchanged, and the existing crop engine (no
  duplicated geometry). Per-observation output records the frame index and
  path, slot ID, ROI pixel bounds, crop size, change score, invocation reason,
  prediction, state and counters; errors are collected, not raised, so one bad
  slot does not abort the replay.
- Classifiers are explicitly labelled: `actual_smallcnn` (only when the weight
  file loads and its SHA-256 verifies) or `injected_test_double`
  (`MeanIntensityTestClassifier`, a deterministic brightness rule that is not a
  model). Test-double predictions are never accuracy.
- Reports are deterministic for identical inputs, and are flagged
  `timestamps_are_synthetic: true` / `deterministic_replay: true`.

`tools/image_replay.py` runs it from the command line
(`--manifest`, `--roi`, `--stride`, optional `--weights`/`--weights-sha256`,
`--device`, `--out`, `--preview-dir`). It writes nothing unless `--out` or
`--preview-dir` is given.

Evidence (host, synthetic 320×240 fixtures, 9 frames, 2 slots):
`reports/consolidation/phase47b_image_replay.md`. **No real full-scene parking
sequence exists on the host**, so this validates the pipeline shape, not
real-scene recognition; device verification was intentionally not run.

## 4e. Slot state and structured events (Phase 4.7C, hardened 4.7D–4.7E)

Four things are deliberately kept apart:

| Concept | Where | Meaning |
|---|---|---|
| B2 classification decision | `runtime/b2.py` | `observe()` decides *whether* to invoke the classifier (first observation, `change`, `periodic_audit`) and records the prediction. |
| State transition | `runtime/state.py` | The last **confirmed** class per slot, updated only from successful classifications. |
| Event record | `runtime/events.py` | One schema-v1 record per state transition (initialized / changed / confirmed). |
| Replay execution error | `runtime/image_replay.py` | Frame-read, crop-geometry, classifier or preview failure — never a state event. |

`SlotStateManager` rules (pure Python; no camera, OpenCV, torch or filesystem):

- `Unknown → 0/1` ⇒ `slot_state_initialized`;
- `0 → 1` or `1 → 0` ⇒ `slot_state_changed`;
- same class again ⇒ `slot_state_confirmed`;
- class must be the integer `0`/`1` (booleans rejected); slot IDs non-empty and
  unique; observations must be recorded once per slot in increasing order, with
  non-decreasing frame indices; `snapshot()` returns a copy.
- Retained observations and failed classifier calls produce **no** transition and
  no event. Class semantics (occupied/free) are not assumed anywhere.

Event schema v1 fields: `event_schema_version`, `event_id`, `run_id`,
`run_fingerprint`, `event_index`, `frame_index`, `image`, `slot_id`,
`event_type`, `previous_class` (null on initialization), `current_class`,
`b2_reason`, `b2_observation_index`, `classifier_kind`. No capture timestamps
are recorded (the source is a still-image sequence).

Deterministic identity:

- `run_fingerprint` = SHA-256 over canonical JSON of the ordered **image content
  hashes**, the normalized ROI configuration, the stride, the frozen B2
  configuration, and the **classifier descriptor**. Absolute paths are excluded,
  so identical content in another directory yields the same identity.
- The classifier descriptor records every behaviour-affecting parameter:
  `{"kind":"injected_test_double","threshold":127.5}` or
  `{"kind":"actual_smallcnn","weight_sha256":"…","device":"cpu"}`. A classifier
  whose configuration cannot be described is recorded as
  `{"kind":…,"opaque":true}` and the report says `reproducible: false`; settings
  are never guessed.
- `run_id` = `run-` + fingerprint prefix; `event_id` = `evt-` + SHA-256 of
  `run_id|event_index|frame|slot|type`. No clocks, no random UUIDs.
- Images are referenced portably: `image_id` = ordinal + content-SHA prefix
  (e.g. `f0000-1a2b3c4d5e6f`) and `image_ref` = the manifest-relative label
  (`frames/frame_000.png`). Absolute local paths and usernames never appear in
  deterministic fields; error entries also identify the frame by index/`image_id`.
  A label alone is never the identity, so identical basenames in different
  directories stay distinct. (Pre-4.7D artifacts used `path`/`image` fields;
  those are historical and not part of the current contract.)
- Portable references are enforced at **every** entry point: manifest entries
  may be absolute inputs, but the label is sanitized or, for absolute paths,
  replaced by ordinal + sanitized basename; explicit `image_labels` that are
  absolute, drive-qualified, UNC, `..`-containing or otherwise non-portable are
  rejected rather than trusted.
- Schema v1 is validated explicitly by `events.validate_event()` and
  `events.validate_event_sequence()`: exact field set, schema version 1, the
  three event types, strict integer classes (0/1, booleans rejected),
  `previous_class` null only for initialization, reason/type agreement,
  contiguous indices from zero, non-decreasing frame indices, at most one event
  per (frame, slot), optional ROI slot-order checking, unique ids, one run
  identity, `run_id == "run-" + fingerprint[:16]`, recomputed `event_id`,
  `image_id`/`image_ref` format rules, and no timestamp fields.
- The classifier descriptor is validated against its kind and, where safely
  inspectable, against the actual object (the test-double threshold must match);
  malformed, non-finite, kind-mismatched or unverifiable descriptors are
  rejected rather than silently replaced. `build_classifier_descriptor()`
  degrades to `{"opaque": true}` when it cannot describe the classifier, while
  `validate_classifier_descriptor()` rejects a supplied descriptor that claims
  more than it can support; `compute_run_identity()` validates every descriptor,
  so direct callers cannot bypass the check. A reproducible `actual_smallcnn`
  descriptor needs the verified weight SHA **and** an explicit `cpu`/`cuda`
  device.
- Error messages are portable: rejected labels and missing files are reported by
  frame index and sanitized reference only, and content hashing happens after the
  existence check, so no raw absolute path can reach an exception, report, event
  or CLI message.
- Reproducibility is **bound to the runtime object**, not to the descriptor.
  `events.validate_classifier_descriptor()` validates structure and
  `compute_run_identity()` validates it again for identity, but neither can
  prove a callable's behaviour (no object is passed). `image_replay.bind_classifier_descriptor()`
  performs the object check at the `run_image_replay()` boundary before any
  image is processed or identity computed:
  - `injected_test_double` requires an exact `MeanIntensityTestClassifier` whose
    threshold equals the descriptor's — duck-typed attributes and subclasses are
    rejected;
  - `actual_smallcnn` requires an exact
    `jetson_cv.runtime.smallcnn.SmallCNNClassifier` carrying a **verified**
    `weight_sha256` and an explicit `device` (both must match the descriptor);
  - an opaque descriptor is valid for any callable but always yields
    `reproducible: false` and is never upgraded.
  `image_replay.derive_classifier_descriptor()` builds descriptors only from the
  object, so caller-supplied SHA/device hints cannot create a claim.

Replay status and exit codes: `COMPLETE` (0), `PARTIAL` (1: stopped early or any
observation/preview failed), `FAILED` (1: no usable result, e.g. the first frame
could not be read), invalid arguments/inputs (2: empty or malformed manifest,
invalid entries, missing files, invalid ROI, non-positive stride).

Frame accounting (Phase 4.7E) uses mutually exclusive dispositions with one
diagnostic overlay:

| Counter | Meaning |
|---|---|
| `frames_expected` | manifest entries |
| `frames_attempted` | entries for which a read was attempted (a corrupt image counts) |
| `frames_decoded` | successfully decoded — diagnostic, may overlap processed/failed |
| `frames_processed` | completed every due slot **and** the preview with no frame-level error |
| `frames_failed` | attempted entries with at least one decode/observation/preview error; each entry once |
| `frames_not_attempted` | manifest tail never attempted after an early stop |

Invariants (asserted by tests):
`expected = attempted + not_attempted`, `attempted = processed + failed`,
`processed + failed <= expected`. `frames_failed` counts unique entries, never
errors, so several slot failures on one frame add several `summary.errors`
entries but one failed frame. A decoded frame with a failed observation keeps
its successful observations, state transitions and events and is reported
`failed: true` with its `image_id`/`image_ref`; a corrupt entry is attempted and
failed but not decoded/processed and still gets a stable failed-frame record.

Observation/classifier counters stay separate: `observations_due`,
`observations_succeeded`, `observations_failed`, `classifier_invocations`
(incremented by a wrapper immediately before the callable runs, so calls that
raise count while B2 signal/preprocessing failures — category `b2_processing`,
stage `b2_observe` — do not).

A PARTIAL report is still written so earlier successful observations, states and
events are preserved.

Evidence: `reports/consolidation/phase47c_slot_events.md` and
`phase47d_replay_provenance.md` (historical formats; `path`/`image` fields) plus
`phase47e_invariants.md` (current format and invariants).

## 4f. Live-frame consumer (Phase 4.8B, host-only)

`runtime/live_consumer.py` connects an existing `LatestFrameMailbox` to an
existing `FrameProcessor` without owning either side:

```text
AcquisitionWorker (producer thread) -> LatestFrameMailbox (capacity 1)
                                    -> LiveFrameConsumer.run() (calling thread)
                                    -> FrameProcessor.process_frame()
```

Ownership: the application/test owns the worker, mailbox, processor, and
consumer. The consumer never opens a camera, starts/stops/joins a worker,
closes the mailbox, reads files, or creates threads. `run()` is synchronous;
`AcquisitionWorker` remains the only producer thread.

Identity: `image_id` is the canonical `f<ordinal>-<12hex>` from
`events.image_id(frame.index, sha256(shape|dtype|pixels))`; `image_ref` is the
portable logical reference `live/frame_NNNNNN` (relative, never a path, never
implying persistence). Non-`Frame` payloads raise `TypeError`; size/ordinal
violations raise via `FrameProcessor` — never silently repaired.

Cadence: overwrites are not failures. The sampler keys on source index
(`frame_stride` due iff `index % stride == 0`); skipped indices yield no
observation and never increment `failed_reads` (`note_failed_read()` is not
called for skips). Order is preserved, nothing duplicates, and stride semantics
match replay on the surviving subsequence.

Event delivery: replay retains the full event history by default. For live
operation, configure the processor with `event_sink` and `retain_events=False`.
The sink receives each event synchronously, once and in sequence order. If it
raises, processing stops, the original exception propagates, and delivery is
never retried. A sink may have written before raising. The O(1)
`events_emitted` count records calls that returned successfully. Each result
still carries the events for its frame.

Reporting: bounded `summary()` only (`frames_consumed/processed/failed`,
`mailbox_overwritten`, `classifier_invocations`,
`observations_due/succeeded/failed`, `events_emitted`, `callback_errors`,
`status`, `producer_error`, `last_error`). The consumer retains counters
without per-frame records. Status values are:

- `idle` before the first run and `running` while consuming.
- `completed` when the mailbox drains or the configured frame limit is reached.
- `interrupted` when `stop_event` ends the loop.
- `producer_failed` when a worker snapshot reports `last_error` (including
  `end_of_stream`), `cleanup_error`, or `read_failures`. The observed error
  remains visible in later summaries, including without a worker argument.
- `failed` when a consumer operation raises, including frame validation,
  processing, event delivery, the result callback, or worker snapshot.
  The original exception propagates and `last_error` records it. The
  failed consumer cannot be run again.

A consumer failure takes precedence over interruption, which takes precedence
over a reported producer failure. A returned failed frame result is counted
and the loop continues.

See the [host quality report](../../reports/quality/README.md).

## 4g. Live session composition (Phase 4.8C, host-only)

`runtime/live_session.py` (`LiveSession`) composes the existing pieces —
caller-supplied source, `AcquisitionWorker`, `LatestFrameMailbox`
(capacity 1), `LiveFrameConsumer`, `FrameProcessor` — without reimplementing
any of them and without new threads. All dependencies are explicit and
injectable: a ready processor may be supplied, otherwise the session builds
one from the caller's validated ROI config, classifier, run identity, and
`event_sink` with `retain_events=False`. A prebuilt processor must expose
`retains_events is False` and `has_event_sink is True` through public
capabilities. The session verifies these at construction and uses the
processor as configured. The source must provide callable `open()`,
`read()`, and `close()`. A supplied worker must expose the exact session
source and mailbox through its public properties. A supplied consumer must
share the session mailbox and processor. The session requires validated ROI
configuration when it builds the processor. No camera, model, or GStreamer
pipeline is opened at import or construction.

Lifecycle (each step tested): construct → `start()` opens the source exactly
once and starts exactly one producer thread → consumer loop runs on the
calling thread (source order among delivered frames; overwrite accounting
preserved) → `request_stop()` → mailbox closes per its contract (session
never closes it) with one pending-frame drain → worker joins with a bounded
timeout → source closes exactly once (by the worker when its thread ran; by
the session only when `start()` failed before thread creation, never
concurrently with a live worker) → exactly one worker snapshot is stored and
the final summary is assembled from it. `run()` is single-use, like the
worker; `summary()` never re-snapshots.

Failure outcomes: source open failure (`failed`/`start`, session closes the
source); source read / producer / end-of-stream failures (`producer_failed`,
preserving the worker's `end_of_stream` meaning for finite sources — not
reinterpreted as clean completion); consumer/processor/sink/callback errors
(terminal `failed`/`consume`, original re-raised); snapshot errors
(`failed`/`snapshot`); stop (`interrupted`, precedence over producer
failure); join timeout (`failed`/`shutdown` with `join_timed_out`, thread
left to finish). Cleanup errors are recorded alongside — never over — the
primary error. A slow synchronous sink back-pressures the consumer thread
and increases mailbox overwrites; the sink is not performance-neutral.

The final summary is JSON-serialisable and bounded: session status/stage,
frame/observation/classifier counters, `mailbox_overwritten/closed`,
`events_emitted` (processor) and `events_delivered` (successful calls through
the session's sink wrapper, or `None` for a caller-owned processor sink),
`callback_errors`, `producer_error`/`last_error`, worker outcome fields,
`join_timed_out`, `source_closed_by_session`, `cleanup_errors`, and
`shutdown_ok`. This flag is independent of processing status. It requires a
successful join and confirmed worker cleanup, or a successful session-owned
close on startup failure before a worker starts. A running worker, join
timeout, stop error, or close error prevents confirmation. If the snapshot
fails, the worker's public `cleanup_error` can confirm the close outcome
after a successful join. Tests use fake sources and synthetic frames. Live CSI
wiring, real ROI polygons, on-device execution, FPS, power, and energy remain
unverified.

## 4h. CSI adapter integration (Phase 4.9, host-only)

The adapter imports OpenCV on explicit open and passes the configured pipeline
and `CAP_GSTREAMER` to `VideoCapture`. It owns the capture and releases it
on partial open failure or close. Ordinary capture-construction exceptions
are reported as `FrameSourceError` with their original cause. An interrupt
while probing a partial capture releases the handle before propagating.

In Phase 5.0, a release failure during startup leaves the primary exception
intact and attaches the original release exception as `cleanup_error`.
The next `close()` reports that release failure without trying it again,
allowing LiveSession to record failed teardown separately. Normal startup
and the configured profile follow the existing contract.

CSI reads deliver the decoded BGR `uint8` image as received, with a successful
read index, a source-assigned monotonic read timestamp, and no source timestamp.
Invalid images fail before mailbox publication. Read failure raises
`FrameReadError`, closes the source, and is reported as producer failure
during acquisition. A repeated close is safe.

Host tests replace OpenCV capture creation and run the existing
`LiveSession` composition with synthetic frames. The configured pipeline and
later acceptance gates are in the [CSI device acceptance protocol](../operations/csi_device_acceptance.md).
Device verification **NOT RUN — intentionally host-only**.

## 5. B2 per-slot controller (Phase 4.2)

Implemented in `src/jetson_cv/runtime/b2.py` as an offline-tested component.
It reproduces the verified Nano B2 policy from the original Nano replay
snapshot listed in the [device evidence provenance](../../reports/device_audit/raw/README.md) without
camera access, ROI cropping, model loading, or inference.

### Signal

```text
gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
signal = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_LINEAR)
signal = signal.astype(np.float32)      # 0-255 scale, no normalization
d      = float(np.abs(signal - last_classified_signal).mean())
```

The interpolation argument is explicit and tested to match the OpenCV 4.1.1
no-argument default (`INTER_LINEAR`) on the development OpenCV version. Grayscale
conversion and arithmetic are unchanged from the Nano reference. Comparison is
against the last **classified** signal, not the previous observation.

### Scheduling

Frozen defaults: `threshold = 12.0`, `audit_interval = 8`. For each slot
independently:

1. The first observation always classifies.
2. Every subsequent observation computes the change score.
3. Classify when `d > 12.0` (**strictly** greater; equality does not trigger).
4. Increment the audit counter once per observation.
5. Classify when the counter reaches 8 (the eighth observation after the last
   classification).
6. Every classification resets the counter to zero.
7. `last_classified_signal` and state update only when classification succeeds.

If a change trigger and the audit threshold coincide, one classification runs,
the reason is reported as `change`, and the counter is reset. Timestamps are not
used in any B2 decision. `audit=8` counts observations, never seconds.

### Result and failure semantics

`B2ObservationResult` carries `slot_id`, per-slot zero-based
`observation_index`, `change_score`
(`None` on the first observation), `invoked`, `reason` (`first_observation`,
`change`, `periodic_audit`, `retained`), `prediction` (`None` when retained),
`state`, `observations_since_classification`, `invocation_count`, and
`observation_count`.

Crops are validated as BGR `uint8` `(H, W, 3)` with positive dimensions; missing
crops, invalid slot IDs, and missing callables are rejected. The injected
classifier receives the original validated BGR crop. Classifier preprocessing is
outside this module.

The controller is transactional on classifier failure: the exception propagates,
and observation/invocation counters, audit counter, state, and last classified
signal remain unchanged, so a caller can retry the same observation.

`B2Config` is immutable after construction and controllers defensively copy it,
so neither `controller.config` nor a retained external reference can change a
live policy. Classifier outputs must be binary class IDs (`int` 0/1 or NumPy
integer 0/1, normalized to plain `int`); `None`, bools, other ints, floats
(including NaN/inf), strings, arrays, and non-scalar outputs raise
`B2ClassifierError` before any state is committed.

### Multi-slot isolation

`B2MultiSlotController` holds one `B2SlotController` per unique slot ID. There is
no shared signal, state, audit counter, or invocation counter. A slot that is not
observed does not advance; observation selection remains the caller's job via
`ObservationCadenceSampler`. No asynchronous scheduling or concurrency exists.

## 6. SmallCNN adapter (Phase 4.3, offline only)

Implemented in `src/jetson_cv/runtime/smallcnn.py` for use as the injected
classifier of the Phase 4.2 controller. Verification used the original
`nano_replay.py` snapshot listed in the
[device evidence provenance](../../reports/device_audit/raw/README.md).

- Exact `SmallCNN` structure (`f`: Conv(3,16,5/2/2)-ReLU-MaxPool2,
  Conv(16,32,3/1/1)-ReLU-MaxPool2, Conv(32,64,3/1/1)-ReLU-AdaptiveAvgPool4;
  `c`: Flatten-Linear(1024,64)-ReLU-Linear(64,2)); forward `c(f(x))`.
- Exact preprocessing: BGR → RGB, 128×128 `INTER_LINEAR` (tested equal to the
  reference default), float32/255, HWC → CHW, batch-1, `torch.from_numpy`,
  explicit CUDA/CPU device, `torch.no_grad()`, `argmax(1).item()` → `int`
  in `{0, 1}`. The input crop is never mutated (defensive copy + regression
  test).
- Weight integrity: explicit path + expected SHA-256 required; hash verified
  before load; missing/unreadable/mismatched files refused; strict state-dict
  load; `eval()` mode; explicit device. `device="cuda"` refuses silent CPU
  fallback. Nano baseline path `<device-home>/cls_full.pt`, SHA-256
  `427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc`
  (re-verified on Nano in Phase 4.4C, see below).
- No training, no shared model state across instances unless the caller shares
  one explicitly, no ROI/camera/Flask coupling.

Nano offline conformance (bounded PASS 2026-11-25, Phase 4.4C): procedure and
deterministic sample selection are predeclared in
`reports/consolidation/phase43_nano_conformance.py`
(first 2 sorted manifest keys, one wrapped sequence per key, `--limit`
observations each, per-sequence boundaries preserved). The exact reviewed
revision was provisioned to an isolated Nano directory and the harness was
run once: 18 dataset + 10 audit-control comparisons, all matched. The hardened harness (Phase 4.3.1) compares,
per observation: 32x32 B2 signals (`sig_of` vs `compute_b2_signal`, exact array
equality), 128x128 NCHW preprocessing (exact equality), recorded reference
predictions vs runtime `prediction` for every invocation, invocation decisions,
states, change scores (tolerance 1e-6), inferred reasons (`first_observation` /
`change` / `periodic_audit` / `retained`, change precedence on coincidence),
and observations-since-classification counters. Prerequisites (weight + reference
SHA-256, frozen `thr` 12.0 / `audit` 8, manifest/config SHA-256, exact key /
sequence / path / count record) abort before inference on any mismatch.
`--limit` must be a positive integer; empty selections, empty sequences,
mismatched counts, and missing crops can never yield PASS. Predictions are
strictly typed (Python `int` 0/1 or NumPy integer 0/1; booleans, floats,
strings, arrays, and `None`-for-invoked are rejected; retained observations
must both be exactly `None`). A separate
deterministic audit-control sequence (one repeated crop x10) exercises initial
classification, seven retained observations, periodic audit at exactly the 9th
observation, and counter reset. Results report `status` PASS/FAIL/NOT_RUN plus
selected/compared observation counts; `match` is true only when at least one
observation was compared and everything matched.

Phase 4.3.2 corrected two diagnostic defects without changing policy, model,
preprocessing, or sample selection: (a) a recorded execution failure (missing
crop, reference/runtime exception, field mismatch, failed audit control) stays
FAIL even when zero observations were successfully compared — only
prerequisite aborts before the comparison process starts are NOT_RUN, and the
original stage reason is never overwritten with a generic message; both FAIL
and NOT_RUN return non-zero with `match=False`. (b) Comparison accounting is
explicit: `dataset_compared_observations` and
`audit_control_compared_observations` count only produced comparisons
(`total_compared_observations` is always their sum), while
`dataset_failed_observations` / `audit_control_failed_observations` count
failed comparisons plus observations that raised before any comparison
(failed observations are never counted as comparisons; sequence-level errors
count that sequence's selected observations as failed). No Nano execution, weight
re-verification, or decision-parity result exists yet. No accuracy, F1,
benchmark, or energy claim is made from this phase.

Phase 4.3.3 tightened execution boundaries without changing policy, model,
preprocessing, sample selection, or the audit protocol. Every per-observation
diagnostic step (runtime preprocessing, reference preprocessing, runtime B2
signal, signal equality, reference prediction lookup, controller observation,
comparison) now sits inside one exception boundary that preserves the exact
stage and message. A failure before a comparison can be produced aborts the
current sequence: the failing observation and every unprocessed tail
observation are counted as failed exactly once, never as compared, and the
controller is not reset or reconstructed. The next independent sequence starts
with a fresh controller; no automatic retry exists. Reference signal generation
and reference-policy execution failures are sequence-level failures that still
emit JSON. All dependency import, reference-module load, model creation,
weight/state-dict load, CUDA probe/move, and adapter/classifier setup happen
before comparison execution and produce `NOT_RUN` with a structured stage
(`match=False`, zero compared, non-zero exit); only failures after comparison
begins are `FAIL`.

Phase 4.3.4 closed the remaining error-report gaps without touching policy,
model, preprocessing, selection, or audit protocol. Environment metadata is
best-effort: `safe_module_version` reports a version, `MISSING` for a genuine
`ImportError`, or `ERROR: <type>: <message>` for `OSError`/`RuntimeError`/other
import failures, and can never prevent JSON output. Optional dependencies are
not imported before the explicit setup stage; versions are filled from the
already-loaded modules after setup. Dataset crop loading (both `imread`
returning `None` and raised OpenCV-style errors) is a structured
`dataset_crop_read` sequence failure counting all selected observations as
failed exactly once. Controller construction is a sequence-level boundary
(`controller_construction`, `audit_controller_construction`) with the same
all-failed/zero-compared accounting and a fresh controller for the next
sequence; audit-control accounting subtracts already-accounted observations so
a late setup failure cannot double count. Invalid CLI arguments (including
non-numeric `--limit` and unknown flags) are converted by a non-exiting
`argparse` subclass into `NOT_RUN` JSON with `error.stage="arguments"` and a
non-zero exit; positive-integer validation is unchanged. Nano execution remained
NOT RUN at this phase (see Phase 4.4C for the bounded PASS).

Phase 4.4B (explicit pre-execution protocol amendment, NOT RUN) corrected
the sample-selection contract after Phase 4.4A read-only forensics showed
the device `full_days.json` maps each top-level key to exactly one wrapped
chronological sequence (960 keys / 18,982 observations, 0 malformed), while
the original rule assumed 2 nested segments under the first key and could
never select anything. The amended rule selects the first 2 sorted keys and
unwraps each key's single sequence; report/test field `segment_index` is now
`sequence_index`. No policy, model, preprocessing, threshold, audit,
comparison, or accounting change. Phase 4.4C then executed this amended
protocol once on the Nano (bounded PASS; evidence in
`reports/device_audit/`). Forensic
record: `reports/consolidation/phase44a_manifest_forensics.md`.

## 7. Python 3.6 and import boundaries

The runtime package is written for the Nano's Python 3.6.9: no dataclasses,
`typing.Protocol`, walrus expressions, or `from __future__ import annotations`.

`reports/consolidation/check_py36_syntax.py` statically parses every runtime
module with `feature_version=(3, 6)` and additionally rejects:

- `from __future__ import annotations`,
- `dataclasses` imports,
- `typing.Protocol`,
- module-level imports of `cv2`, `torch`, `torchvision`, `tensorrt`, `gi`,
  `gst`, `pycuda`, or the Jetson-only `app` module.

Lazy imports inside functions (OpenCV in `VideoFileFrameSource.open`, the B2
signal function, and all SmallCNN/torch/cv2 use) are allowed. This is a static
check, not proof of end-to-end execution; the conformance script additionally
passed its bounded on-device run in Phase 4.4C (18 + 10 comparisons).

## 8. Explicit remaining blockers

- CSI/GStreamer adapter (`CsiCameraFrameSource`) implemented in Phase 4.5A
  with a bounded 30-frame Nano capture PASS; no camera stream is opened at
  import, and no continuous streaming exists yet.
- No real ROI polygons; annotation and visual overlay review are still needed.
- No ROI masking/crop extraction is implemented, by design.
- SmallCNN adapter: bounded Nano conformance PASSED in Phase 4.4C (weight
  re-verified on device, 18 + 10 comparisons matched); no live B2
  integration, no TensorRT conversion.
- No deployment cadence has been chosen.
- No live-camera FPS/power/deployment validation exists; evidence is offline
  unit/integration tests on synthetic fixtures plus the bounded 4.4C parity
  run and the bounded 4.5A capture smoke test.
