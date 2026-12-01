# Changelog

## 2026-12-01 — Phase 5.0 Jetson readiness review

- Preserve the primary CSI startup exception when partial-capture release
  also fails. Report the cleanup failure separately through LiveSession
  without attempting release twice.
- Confirmed the Jetson Nano A02 / Sony IMX219 device profile and software
  readiness on the device; static runtime imports and CSI pipeline construction
  passed without opening the camera.
- Bounded CSI Gate C passed on this Phase 5.0 checkout: one open, 10/10 valid
  1280x720 BGR frames, one close/release, monotonic timestamps, and confirmed
  shutdown. No frames were recorded or retained.
- Gate D (on-device LiveSession with deployment ROI and classifier) is
  intentionally NOT RUN and is outside the prototype acceptance scope.

## 2026-12-01 — Phase 4.9 CSI adapter readiness

- Checked the CSI adapter through the existing LiveSession chain with mocked
  OpenCV capture and synthetic frames. Tests verify pipeline and backend
  arguments, lifecycle, frame metadata, producer failures, events, and teardown.
- Normalize capture-construction exceptions and release a partial handle
  when the open-state probe is interrupted.
- Added the read-only CSI software preflight and documented the configured
  pipeline, camera and ROI evidence requirements, and future approval gates.
  Device verification **NOT RUN — intentionally host-only**.

## 2026-12-01 — Phase 4.8C live session composition (host-only)

- feat: `runtime/live_session.py` (`LiveSession`) composes the existing
  source, worker, mailbox, consumer, and processor without reimplementing
  them and without new threads. All dependencies are explicit and
  injectable; a ready processor may be supplied, otherwise the session
  builds one with the caller's validated ROI config, classifier, run
  identity, and `event_sink` with `retain_events=False`.
- fix: verify bounded retention and sink configuration through public processor
  properties. Caller-owned sinks have an unknown `events_delivered` count.
  Validate source lifecycle methods and require a supplied worker to use the
  exact session source and mailbox.
- feat: coordinated lifecycle (construct → single `start()` with exactly-once
  source open → consumer loop on the calling thread → `request_stop()` →
  bounded worker join → exactly-once source close with worker/session
  ownership split → exactly one worker snapshot → final summary).
  Statuses `initialized/running/completed/interrupted/producer_failed/failed`
  with documented precedence (consumer failure > interruption > producer
  failure); single-use `run()`; `summary()` never re-snapshots.
- feat: explicit failure outcomes for open/read failures, producer
  exceptions, end of stream (preserved worker meaning, never reinterpreted
  as clean completion), processor/sink/callback/snapshot errors, stop
  during acquisition, and join timeout (truthful `join_timed_out`,
  terminal `failed`/`shutdown`). Cleanup errors recorded alongside — never
  over — the primary error. Derive `shutdown_ok` from confirmed teardown
  independently of processing status.
- test: 30 host cases (`tests/integration/test_live_session.py`) covering
  full lifecycle, replay parity with the shared core on identical frames,
  overwrite-tail subsequence equivalence, stop/drain variants, processing and
  teardown failures, composition validation, and import/py36 boundaries. Fake
  sources and synthetic fixtures only.
- evidence: host-only gate counts below (canonical JUnit + quality README
  refreshed with this phase). Device verification NOT RUN — intentionally
  host-only.

## 2026-11-30 — Phase 4.8B hardening: streaming events and session failures

- feat: `FrameProcessor` accepts `event_sink(event)` with `retain_events`
  (default True). With `retain_events=False` the processor keeps only the
  `events_emitted` counter and delivers each event synchronously to the sink
  in sequence order, so long-running live sessions no longer accumulate
  unbounded event history. A sink exception stops the processor permanently;
  `event_index` counts all emitted events, retained or not.
- feat: `LiveFrameConsumer` session model is now explicit (`idle` before the
  first run, `running` during the loop, `completed`/`interrupted`/
  `producer_failed` after, `failed` for a terminal consumer failure).
  Failures record `last_error` once via a single path; worker snapshot
  exceptions are recorded and re-raised instead of silently yielding a clean
  status; a failed consumer refuses further runs. Producer failure
  (`producer_failed`) keeps precedence rules documented in the module.
- fix: redacted device-username home paths in `reports/device_audit/raw/`
  reference scripts to `$HOME`-relative forms (functionally equivalent
  defaults); provenance hashes re-verified by the CLI/hash tests.
- test: hardening cases for streaming sinks, sink-failure termination,
  session-failure precedence, and snapshot errors
  (`tests/unit/test_live_consumer.py` 22 → 30, `test_frame_processor.py`
  adjustments).
- evidence: `reports/consolidation/phase48b_live_frame_consumer.md`; quality
  957 passed (849 unit + 108 integration; 1 deselected). Device verification
  NOT RUN — intentionally host-only.

## 2026-11-30 — Phase 4.8B live frame consumer (host-only)

- dep: extracted shared classifier primitives into `runtime/classifier_binding.py`
  (`CLASSIFIER_*`, `CountingClassifierWrapper`, `derive/bind/validate_classifier_descriptor`;
  lazy concrete-type imports, no heavy deps) and the shared exception into
  `runtime/errors.py` (`ImageSequenceError`). `src/jetson_cv/runtime/image_replay.py` re-exports both
  paths; `processor.py` now depends on the neutral modules instead of the
  replay-named module. Messages and categories unchanged.
- feat: added `runtime/live_consumer.py` (`LiveFrameConsumer`) wiring
  `LatestFrameMailbox` → `FrameProcessor` synchronously in the calling thread.
  Canonical live IDs (`frame.index` + SHA-256 over shape/dtype/pixels) and
  portable logical refs (`live/frame_NNNNNN`); overwrites are not failed reads
  (sampler keys on source index; `note_failed_read()` never called for skips);
  bounded summary with `completed/interrupted/producer_failed` status; invalid
  frames rejected, never repaired; no camera/files/threads/ownership taken.
- test: +22 host cases (`tests/unit/test_live_consumer.py`) covering boundary
  re-exports/binding/no-circular/subprocess heavy-import freedom plus all 18
  live areas (end-to-end, order, overwrites, IDs/refs, cadence skips, B2/state,
  events, counters, closure drain/wait, EOF/exception surfacing, callback
  errors, invalid metadata, no duplicates, bounded retention, py36/import
  boundaries, lifecycle/interruption).
- evidence: `reports/consolidation/phase48b_live_frame_consumer.md`; quality
  949 passed (841 unit + 108 integration; 1 deselected). Device verification
  NOT RUN — intentionally host-only.

## 2026-11-27 — Phase 4.7G runtime classifier descriptor binding

- fix: reproducibility claims are now bound to the actual classifier object
  rather than to a caller-supplied descriptor. `image_replay.bind_classifier_descriptor()`
  runs at the `run_image_replay()` boundary (before identity or image
  processing): `injected_test_double` requires an exact
  `MeanIntensityTestClassifier` whose threshold matches; `actual_smallcnn`
  requires an exact `SmallCNNClassifier` whose verified `weight_sha256` and
  `device` match the descriptor. Unknown callables, subclasses, impostors
  exposing SHA/device attributes, SHA mismatches and device mismatches are
  rejected; an opaque descriptor stays opaque and non-reproducible.
- fix: `SmallCNNClassifier` now retains the digest returned by
  `verify_weight_file()` as read-only `weight_sha256`; unverified or
  caller-asserted digests are never stored.
- fix: descriptors are derived from the object
  (`derive_classifier_descriptor()`), and the CLI no longer builds them from
  `--weights-sha256` / `--device` arguments. `build_classifier_descriptor()`
  remains a pure schema helper; `compute_run_identity()` is documented as
  unable to prove runtime behaviour.
- test: +23 host cases (`tests/unit/test_classifier_binding.py`) covering
  test-double binding, fabricated thresholds, impostor objects, SHA/device
  mismatch, missing verified SHA, CUDA fixtures and CLI descriptor derivation.
- evidence: `reports/consolidation/runtime_host_validation.md#phase47g-classifier-binding`. Device
  verification NOT RUN — intentionally host-only.

## 2026-11-27 — Phase 4.7F portable error boundaries and provenance completeness

- fix: rejected explicit `image_labels`, missing manifest images and invalid
  manifest entries no longer echo raw values; errors name the frame index and a
  sanitized portable reference only (no drive letters, usernames, home
  directories, temporary roots or UNC shares). A third leak was found and fixed:
  `run_image_replay()` hashed images before `open()` validated existence, so a
  missing file surfaced as a raw `FileNotFoundError`; the source now opens first
  and hashing happens inside the guarded block.
- fix: `sanitize_image_ref()` checks control characters on the raw value before
  trimming, so leading/trailing `\t`/`\n`/NUL are rejected instead of stripped;
  ordinary relative normalizations are unchanged.
- fix: a reproducible `actual_smallcnn` descriptor now requires the verified
  weight SHA **and** an explicit `cpu`/`cuda` device. Auto-building without them
  yields `{"opaque": true}` (non-reproducible); supplying such a descriptor
  explicitly is rejected. `compute_run_identity()` validates every descriptor
  and rejects `NaN`/`Infinity`, so direct callers cannot bypass validation.
- fix: event validation now requires the ordinal encoded in `image_id` to equal
  the event's `frame_index` (schema version and event-id algorithm unchanged).
- test: +52 host cases (`tests/unit/test_portable_errors.py`).
- evidence: `reports/consolidation/runtime_host_validation.md#phase47f-portable-errors`. Device
  verification NOT RUN — intentionally host-only.

## 2026-11-27 — Phase 4.7E replay accounting and event identity invariants

- fix: frame accounting uses mutually exclusive dispositions. `frames_attempted`
  and `frames_decoded` were added and `frames_processed` now means "completed
  with no frame-level error", so `expected = attempted + not_attempted` and
  `attempted = processed + failed` hold everywhere (previously a failed decoded
  frame counted in both processed and failed). `frames_failed` counts unique
  manifest entries; several slot errors on one frame still produce several
  `summary.errors` entries. Corrupt entries are attempted+failed (not
  decoded/processed) and now keep a stable failed-frame record with
  `image_id`/`image_ref`.
- fix: portable references are enforced at every entry point. Absolute Windows
  and POSIX manifest entries are accepted as inputs but labelled
  `frame_<ordinal>-<basename>`; explicit `image_labels` that are absolute,
  drive-qualified, UNC, `..`-containing or otherwise non-portable are rejected.
  Reports, events and error text contain no drive, username or temporary root.
- fix: event validation now verifies identity, not just shape — `run_id` must
  equal `run-` + fingerprint prefix, `event_id` is recomputed from
  `run_id|event_index|frame|slot|type`, `image_id` must match
  `f<ordinal>-<12 lower hex>`, `image_ref` must be portable, event indices must
  be contiguous from zero, frame indices must not decrease, at most one event
  per (frame, slot) is allowed, and ROI slot order is enforced when
  `slot_order` is supplied.
- fix: classifier descriptors are validated against their kind and the actual
  object (`validate_classifier_descriptor`): finite thresholds, threshold must
  match the classifier, lowercase 64-hex weight SHA, supported device, kind
  agreement, no unknown keys, explicit `opaque` remains non-reproducible.
- test: +69 host cases (`test_runtime_invariants.py`), including every
  accounting scenario, absolute/POSIX/UNC/traversal labels, duplicate
  basenames, forged ids, reordered/gapped sequences and descriptor mismatches.
- evidence: `reports/consolidation/runtime_host_validation.md#phase47e-invariants` — relative and absolute
  manifests byte-identical across directories, threshold-sensitive run ids,
  real-SmallCNN run, corrupt-frame PARTIAL report with a portable failed-frame
  record. Device verification NOT RUN — intentionally host-only.

## 2026-11-27 — Phase 4.7D replay provenance and event contract hardening

- fix: the classifier configuration is now part of run identity. An explicit,
  JSON-serialisable descriptor (`{"kind":"injected_test_double","threshold":…}`
  or `{"kind":"actual_smallcnn","weight_sha256":…,"device":…}`) is embedded in
  the fingerprint and report; undescribable classifiers are marked
  `{"opaque": true}` with `reproducible: false` instead of guessing. Scripted
  `--threshold` changes now change `run_id` and every `event_id`.
- fix: reports and events use portable image references — `image_id` (frame
  ordinal + content SHA prefix) and `image_ref` (manifest-relative label) —
  instead of absolute paths; error entries identify frames the same way.
  Identical inputs in different directories now produce byte-identical reports
  and JSONL.
- fix: `classifier_invocations` counts actual classifier-callable entries via a
  wrapper (calls that raise are counted; B2 signal/preprocessing failures are
  not, and are categorised `b2_processing`/`b2_observe`).
- fix: a frame is counted at most once in `frames_failed`, its `failed` field
  now includes preview failures, and `frames_not_attempted` makes partial-run
  accounting explicit (`expected = processed + failed + not_attempted`).
- fix: empty/invalid manifests, invalid entries, missing files, invalid ROI and
  non-positive stride exit 2, while runtime failures keep PARTIAL/FAILED
  reports and exit 1; `ImageSequenceError` and `OSError` are no longer
  misrouted to the generic runtime branch.
- feat: `events.validate_event()` / `validate_event_sequence()` validate schema
  v1 explicitly (exact fields, version, event types, strict integer classes,
  initialization/reason agreement, monotonic indices, unique ids, single run
  identity, no timestamps).
- test: +61 host cases (event schema 36, provenance/accounting/exit codes 25);
  full gate 769 passed.
- evidence: `reports/consolidation/runtime_host_validation.md#phase47d-replay-provenance` — cross-directory byte
  identity, threshold-sensitive identity, real-SmallCNN run, corrupted-frame
  PARTIAL run. Device verification NOT RUN — intentionally host-only.

## 2026-11-27 — Phase 4.7C per-slot state and structured events

- fix: `run_image_replay()` now tags every report with an execution status.
  Previously a frame-read or per-slot error stopped the replay, returned a
  report, and `tools/image_replay.py` still exited 0. Now: `COMPLETE` (0),
  `PARTIAL` (1) when the run stopped early or any observation/preview failed,
  `FAILED` (1) when no usable result exists, and exit 2 for invalid
  arguments/inputs. Explicit counters (`frames_expected/processed/failed`,
  `observations_due/succeeded/failed`, `classifier_invocations`) with failed
  observations never counted as successes; PARTIAL reports are still written
  and keep earlier successful observations, states and events. Errors carry a
  category (`frame_read`, `crop_geometry`, `classifier`, `preview`).
- feat: `src/jetson_cv/runtime/state.py` — pure `SlotStateManager` mapping
  successful classifications to `slot_state_initialized` /
  `slot_state_changed` / `slot_state_confirmed`; strict integer classes,
  per-slot ordering, immutable snapshots, no hysteresis or occupancy policy,
  no assumption about what 0/1 means.
- feat: `src/jetson_cv/runtime/events.py` — event schema v1 with deterministic
  `run_fingerprint`/`run_id` from content hashes + normalized ROI + stride +
  frozen B2 config + classifier kind (+ weight SHA), deterministic `event_id`,
  canonical JSONL writer. No clocks or random IDs; no capture timestamps.
- feat: `tools/image_replay.py --events-out` writes JSONL that matches the
  report's `events` array exactly.
- test: +50 host cases (state 28, replay/events/status/CLI 22), including
  corrupt-image-mid-manifest, classifier failure, crop failure, preview
  failure, determinism of reports and JSONL, and exit codes for every case.
- evidence: `reports/consolidation/runtime_host_validation.md#phase47c-slot-events` — two identical test-double runs
  are byte-identical (`report sha256 fced5eef…40db0`, `jsonl 4381ac16…0f9af`);
  a real-SmallCNN run (weights SHA verified) shows the same five invocations
  but confirmations instead of changes; a corrupted frame yields PARTIAL/exit 1.
- Device verification NOT RUN — intentionally host-only. No accuracy claim.

## 2026-11-27 — Phase 4.7B host image-sequence runtime

- fix (Phase 4.7A defect): `AcquisitionWorker` now closes its mailbox on every
  termination path (normal stop, read failure, EOF, unexpected producer
  exception, and even when `source.close()` raises, which is recorded as
  `cleanup_error`), so a consumer blocked in `consume(None)` is always
  released. `LatestFrameMailbox.consume()` waits in a predicate loop with a
  monotonic deadline, so spurious notifications cannot end an indefinite wait
  and a finite timeout stays bounded. +9 regression tests.
- feat: `src/jetson_cv/runtime/image_replay.py` — `ImageSequenceFrameSource`
  (explicit ordered manifest, lazy OpenCV, BGR uint8 validation, consistent
  dimensions, explicit EOF) and `run_image_replay()` wiring ROI validation →
  existing crop engine → `frame_stride` cadence → one B2 controller per slot →
  classifier → deterministic JSON report. Positions/classes/counters per
  observation; per-slot errors are collected rather than aborting the run.
- feat: `tools/image_replay.py` — host CLI (manifest, ROI, stride, optional
  verified SmallCNN weights, out file, optional preview directory).
- test: `tests/unit/test_image_replay.py` — 26 cases (source validation,
  ordering/EOF, first observation, retained, change, periodic audit, two
  independent slots, stride, size mismatch, invalid ROI, degenerate ROI,
  classifier failure/invalid prediction, determinism, CLI behaviour).
- evidence: two identical test-double runs are byte-identical
  (`sha256 c1276c79…b87f`), and a run with the real `cls_full.pt`
  (`actual_smallcnn`, SHA verified) produces the same invocation pattern on
  synthetic 320×240 fixtures. Report:
  `reports/consolidation/runtime_host_validation.md#phase47b-image-replay`.
- Device verification NOT RUN — intentionally host-only. No CSI, no Jetson,
  no threshold/cadence/model tuning, no accuracy claim (no ground-truth
  labels; no real full-scene sequence available host-side).

## 2026-11-26 — Phase 4.7A continuous CSI runtime + bounded frame handoff

- feat: `src/jetson_cv/runtime/mailbox.py` — `LatestFrameMailbox`, a
  thread-safe capacity-1 handoff: publishing over a pending frame replaces and
  counts it, each frame is delivered at most once, `close()` wakes waiters and
  drains once. Indexes/timestamps preserved; capacity fixed at 1.
- feat: `src/jetson_cv/runtime/live.py` — `AcquisitionWorker` opening the
  source once, one producer thread publishing into the mailbox, deterministic
  close in the reading thread, `request_stop()`/`stop(timeout)` with honest
  `stop_timed_out`, single-use lifecycle, and telemetry that derives interval
  statistics from monotonic capture timestamps (no invented FPS).
- feat: `tools/csi_live_smoke.py` — bounded Nano smoke test (default 300
  frames, optional slow consumer), JSON telemetry, non-zero exit on
  open/read/lifecycle failure, no image writes, no inference.
- test: 36 host cases (mailbox 13, worker/CLI 23) with fake sources; no CSI
  hardware, OpenCV or Jetson.
- device: revision `95839a0` provisioned to an isolated Nano directory; fast
  consumer 301 frames / 0 overwrites, slow consumer (60 ms) 302 frames / 167
  consumed / 135 overwritten, buffer max depth 1, 0 read failures, clean
  stop. Evidence: `reports/device_audit/device_validation_history.md#phase47a-live-buffer`.
- docs: annotator README test count corrected to 51; runtime contracts and
  architecture describe the new layer.

## 2026-11-26 — Phase 4.6C ROI annotation tool (no camera)

- feat: `tools/roi_annotator/` — localhost-only Flask app over one reference
  image: draw/select/edit/rename/delete polygons, fit/zoom/pan canvas with
  correct image-space mapping, overlay of polygons/labels/vertices, and the
  selected slot's axis-aligned bbox and crop preview returned by
  `cropping.roi_to_classifier_crop()` (no second crop implementation, no
  inference). Validation is the shared ROI schema v1; import/export are strict
  schema JSON with reference-frame mismatch refused and no filesystem paths
  accepted over HTTP.
- fix (hardening): server binds loopback only (`127.0.0.1`,
  ``annotator.LOOPBACK_HOST``; no `--host` option; no debug/reloader), so the
  local utility cannot be exposed to a LAN. Stale async responses cannot
  overwrite current UI state (monotonic request-generation guard with exact
  payload snapshots; geometry edits invalidate in-flight crops at once).
  Vertex drag/pan tracked at window level; export URLs revoked after a delay;
  import failures reported. Deleting a slot re-validates the configuration
  (deleting the last slot reports invalid, never a stale `valid`); drag start
  cancels pending debounced crops and exactly one crop is scheduled on
  release. `drawDraft()` handles zero-vertex drafts.
- test: `tests/integration/test_roi_annotator.py` backend suite via the Flask
  test client (frame loading/rejection, read-only source, schema acceptance
  and rejection paths, crop-preview parity, import/export round-trip,
  malformed JSON, unknown slot, 404 JSON) plus a dependency-free Node UI
  harness (deletion re-validation, debounce/drag lifecycle, stale-crop
  clearing) auto-run by pytest when node exists: annotator 35 → 51.
- docs: tool README (launch, workflow, coordinate rules, API, manual smoke
  checklist, drag/debounce lifecycle, deletion re-validation).
- Not established: camera calibration, production ROI polygons, live CSI/B2
  integration, deployment-view accuracy. Browser canvas interaction is not
  automated.

## 2026-11-26 — Phase 4.6B ROI-to-crop geometry (no camera)

- feat: `src/jetson_cv/runtime/cropping.py` — camera-independent
  ROI→classifier-crop geometry implementing the Phase 4.6A.1 reconstruction:
  `normalized_polygon_to_pixel_bounds` (axis-aligned bbox, half-open,
  round-half-up), `crop_slot`/`crop_bounds` (independent contiguous BGR copy,
  source never mutated), `resize_max_side` (aspect preserved, longer side
  exactly 150 px, `INTER_LINEAR`, no resample when already 150), and
  `roi_to_classifier_crop` chaining them. Rejects reference-frame mismatch,
  degenerate/out-of-range boxes, and invalid frames; edge-touching ROIs are
  valid, nothing is silently clipped.
- test: `tests/unit/test_cropping.py` — 39 host-side tests (square/wide/tall
  geometry, determinism, no one-pixel expansion, edge touching, rejection
  paths, no source mutation, contiguity/channel order, no-op resize, and the
  full chain into unchanged `smallcnn.preprocess_crop` → `(1, 3, 128, 128)`
  float32). Follow-up hardening: `resize_max_side()` no-resize path returns an
  independent C-contiguous copy; `crop_bounds()` validates four integer pixel
  coordinates (`numbers.Integral`, booleans/floats rejected) with
  `CropGeometryError` (+26 regression tests, cropping 39 → 65). Synthetic
  fixtures only.
- docs: contracts/architecture/roadmap note the crop geometry, the unchanged
  128×128 preprocessing, the unverified interpolation kernel, and the absent
  real ROI configuration.
- No camera, no ROI coordinates, no masking/rectification, no live
  integration, no accuracy or deployment claim.

## 2026-11-25 — Phase 4.5A CSI frame source + bounded capture PASS

- feat: `src/jetson_cv/runtime/csi.py` — `CsiCameraFrameSource` implementing
  the `FrameSource` contract for the Jetson CSI camera (`nvarguscamerasrc`,
  BGR output): explicit open/close; strict config validation (sensor,
  capture/display size, framerate, flip); testable pipeline builder;
  bounded appsink (`max-buffers=1 drop=true sync=false`); lazy OpenCV;
  source-owned indices; monotonic capture timestamps; `source_timestamp`
  always `None`; `FrameReadError` + deterministic release on failed/invalid
  reads (no stale frames, no silent reconnect); 3.6-compatible.
- test: `tests/unit/test_csi_frame_source.py` — 31 host-side tests with a
  fake capture (pipeline/config, lazy import via subprocess isolation,
  open/reads, dimensions/dtype/order/timestamps, open/read failures,
  no-stale-frame, close semantics, repeated open, no import-time camera).
- device: revision 0686f9d bundled (8,350,444 bytes, SHA-256
  `764a6754…9767ae6`) and cloned to isolated Nano directory
  `<device-home>/jetson-cv-csi-0686f9d` (detached, clean); preflight showed
  IMX219 bound, `nvarguscamerasrc` 1.0.0, OpenCV/GStreamer YES,
  `/dev/video0`, nvargus-daemon active; single 30-frame smoke run PASS
  (valid frames, exact indices, monotonic stamps, clean close, exit 0).
  Evidence: `reports/device_audit/device_validation_history.md#phase45a-csi-smoke` +
  `phase45a_csi_smoke.json`.
- docs: architecture/contracts/roadmap updated. Capture smoke only; no FPS,
  latency, power, ROI, B2 live inference, or deployment claim.

## 2026-11-25 — Phase 4.4C bounded Nano conformance (PASS)

- provision: exact reviewed revision `78e3dfb` bundled (`git bundle`,
  8,334,310 bytes, SHA-256
  `ecb83ba52986d3a518313812339fd920cc2cb5814d758502dcad5c1ede9e5ee4`)
  and cloned to the isolated Nano directory
  `<device-home>/jetson-cv-conformance-78e3dfb` (detached HEAD, clean tree);
  bundle retained on device for provenance; original device files untouched.
- preflight: Nano A02 (device-tree A02 identifiers, 4 GB class), L4T R32.6.1,
  Python 3.6.9, torch 1.10.0 / CUDA 10.2 available, cv2 4.1.1, numpy 1.13.3,
  TRT 8.0.1.6, cuDNN 8201; model/reference SHA-256 match; frozen `thr` 12.0 /
  `audit` 8; manifest SHA matches forensics; amended helper selection yields
  the expected 18 observations; 18/18 crops exist and decode.
- run: amended harness executed exactly once (`--limit 9`): status PASS,
  match true, 18 dataset + 10 audit-control comparisons, 0 failed, exit 0,
  empty stderr. Evidence: `reports/device_audit/device_validation_history.md#phase44c-preflight` +
  `phase44c_conformance.json`.
- docs: current-status claims updated (harness docstring, PROJECT, quality
  README, contracts, architecture, roadmap). Bounded parity only; no
  accuracy/F1/FPS/power/deployment claim.

## 2026-11-25 — Phase 4.4B conformance protocol amendment (NOT RUN)

- amend: pre-execution correction of the Phase 4.3 sample-selection
  contract. Phase 4.4A read-only device forensics proved `full_days.json`
  maps each top-level key to exactly one wrapped chronological sequence
  (960 keys / 18,982 observations, 0 malformed / 0 empty / unique paths),
  matching how `nano_replay.py` consumes one `seg` per sequence — so the
  original "first 2 nested segments under the first key" rule could never
  select anything. Amended rule: first 2 sorted keys, unwrap each key's
  single sequence, first `--limit` observations per sequence, no
  cross-key concatenation, fresh controller per sequence (expected 18
  observations at `--limit 9`).
- rename: report/test field `segment_index` → `sequence_index`; strict
  wrapper validation (exactly one nested sequence, non-empty, well-formed
  `[rel, label]` pairs, non-empty rel paths); all other execution,
  comparison, and accounting semantics unchanged (frozen `thr` 12.0 /
  `audit` 8, SHA checks, 1e-6 tolerance, audit-control ×10, PASS/FAIL/NOT_RUN).
- test: `tests/unit/test_conformance_helpers.py` — device-schema fixture
  (`manifest_two_sequences`), 14 new host-side selection-contract tests
  (ordering, unwrapping, truncation, metadata, 8 rejection paths,
  no-concatenation, per-sequence controller independence, 960-key
  variable-length shape test); no Jetson/CUDA/weights/dataset.
- docs: forensic record `reports/consolidation/phase44a_manifest_forensics.md`;
  contract/architecture/roadmap updates. No Nano execution under either
  protocol rule. Nano conformance remains BLOCKED / NOT RUN.

## 2026-11-25 — Phase 4.3.4 final error-report closure (NOT RUN)

- fix: environment metadata is best-effort and non-fatal
  (`safe_module_version` handles ImportError/OSError/RuntimeError); optional
  dependencies are not imported before the setup stage, versions are filled
  after setup, and metadata can never suppress JSON.
- fix: dataset `imread` returning None or raising OpenCV-style errors becomes a
  structured `dataset_crop_read` failure counting all selected observations
  once; controller construction is protected per sequence
  (`controller_construction`, `audit_controller_construction`) with exact
  accounting and fresh next-sequence controller.
- fix: invalid CLI arguments (non-numeric/unknown `--limit`, unknown flags)
  emit `NOT_RUN` JSON with `error.stage="arguments"` and non-zero exit.
- test: 14 new synthetic host-side regression tests; no Jetson/CUDA/weights.
- No policy/model/preprocessing/selection/threshold change; Nano execution
  NOT RUN.

## 2026-11-25 — Phase 4.3.3 conformance execution boundaries (NOT RUN)

- fix: per-observation preprocessing/signal/reference-tensor work moved inside
  one exception boundary that preserves the exact stage/message; reference
  signal generation and reference-policy failures are sequence-level failures
  that still emit JSON.
- fix: a failed observation aborts its sequence; the failing observation and
  unprocessed tail are counted as failed exactly once, never compared, with no
  controller reset/reconstruction (fresh controller per independent sequence;
  audit control aborts likewise; no retry).
- fix: dependency/model/reference-module/weight/CUDA/adapter setup failures are
  NOT_RUN with structured stage errors and zero compared observations; only
  failures after comparison begins are FAIL.
- test: 14 new host-side regression tests (boundaries, abort/tail accounting,
  setup NOT_RUN, JSON validity, invariants); synthetic only.
- No policy/model/preprocessing/selection change; Nano execution NOT RUN.

## 2026-11-24 — Phase 4.3.2 conformance diagnostic correctness (NOT RUN)

- fix: execution failures (missing crop, reference/runtime exception, field
  mismatch, failed audit control) stay FAIL even with zero compared
  observations; NOT_RUN is pre-start only; original stage reasons preserved;
  both return non-zero with `match=False`.
- fix: explicit `dataset_*` / `audit_control_*` compared+failed accounting
  (`total == dataset + audit_control`); failed observations never counted as
  comparisons; strict prediction types (bools/floats/strings/arrays rejected;
  `None` only when both sides retained).
- test: 13 new host-side regression tests (status semantics, prediction types,
  accounting, exit-code agreement); all synthetic, no CUDA/Nano/weights.
- No policy/model/preprocessing/selection change; no Jetson execution. Nano
  conformance remains BLOCKED / NOT RUN.

- harden: `reports/consolidation/phase43_nano_conformance.py` — strict
  `--limit`/selection/config/SHA prerequisite validation; per-observation
  comparison of 32x32 signals, 128x128 tensors, recorded reference predictions,
  invocation, state, change (1e-6), reason (change precedence), and audit
  counters; deterministic audit-control (repeat x10) proving periodic audit at
  the 9th observation; PASS/FAIL/NOT_RUN with selected/compared counts; empty
  or invalid samples can never PASS.
- test: `tests/unit/test_conformance_helpers.py` — host-side synthetic
  regression coverage for all validation/comparison/audit-control paths;
  repaired `smallcnn` import-boundary test with subprocess isolation.
- No Jetson execution, SSH recovery, installs, copies, camera, Threshold tuning,
  TensorRT, benchmark, or accuracy/F1/energy/FPS/live claim. Nano conformance
  remains BLOCKED / NOT RUN.

## 2026-11-24 — Phase 4.3 SmallCNN adapter (offline; Nano conformance BLOCKED)

- harden: `B2Config` immutable after construction; controllers defensively copy
  configs; `controller.config` read-only; binary prediction validation (`int`
  0/1 or NumPy integer, normalized to plain `int`; rejects `None`/bools/other
  ints/floats/strings/arrays) with transactional failure semantics.
- feat: `jetson_cv.runtime.smallcnn` — exact reference SmallCNN + preprocessing
  (BGR→RGB, 128×128 `INTER_LINEAR`, float32/255, NCHW batch-1, `no_grad`,
  `argmax(1).item()`); hash-verified strict loader with explicit CUDA/CPU
  device (CUDA refuses silent fallback); no input mutation or shared state.
- test: Windows synthetic + fake-torch/model tests (architecture, state-dict,
  loader integrity, preprocessing exactness, deterministic inference,
  invalid-output rejection); B2 hardening tests; import-boundary coverage.
- docs: predeclared Nano conformance procedure + sample selection in
  `reports/consolidation/phase43_nano_conformance.py`; NOT RUN — Jetson
  unreachable (Tailscale starting; overlay and LAN SSH timed out).
  No weight re-verification, device check, or decision-parity claim.
- No camera, ROI extraction, retraining, threshold tuning, TensorRT conversion,
  benchmark rerun, accuracy/F1, or live-system claim.

- feat: `jetson_cv.runtime.b2` — frozen Nano B2 signal (BGR->grayscale, explicit
  `INTER_LINEAR` 32x32 float32, 0-255 scale) and per-slot scheduler
  (`d > 12.0`, first observation classified, audit every 8 observations, every
  classification resets the counter).
- feat: independent per-slot state/counters, structured observation results, and
  transactional classifier-failure behavior (no state/counter corruption).
- feat: thin multi-slot controller with unique slots and no shared scheduler
  state; observation selection remains the cadence sampler's job.
- test: golden B2 decisions (threshold equality, last-classified comparison,
  audit timing, change/audit coincidence), slot isolation, invalid input,
  classifier failure, and determinism.
- test: in-memory adapter now snapshots input arrays/timestamps (explicit
  ownership contract) and default-clock monotonicity is covered.
- No model loading, preprocessing, crop extraction, CSI adapter, live inference,
  or live B2 validation.

## 2026-11-24 — Phase 4.1 runtime foundation (frame source, ROI, cadence)

- feat: `jetson_cv.runtime.frame_source` — platform-independent BGR `uint8`
  frame contract with monotonic indices/capture timestamps, explicit EOF and
  `FrameReadError` semantics, deterministic close, and no stale-frame fallback.
- feat: deterministic `InMemoryFrameSource` and lazy-OpenCV
  `VideoFileFrameSource` with explicit open/close, mocked-capture tests, clean
  EOF, release-on-exception, and no invented timestamps or frame rates.
- feat: versioned normalized-coordinate ROI schema v1 + validator with
  duplicate-ID, dimension, range, degeneracy, and self-intersection rejection.
  No real ROI polygons and no masking/crop extraction.
- feat: explicit `frame_stride` and `time_interval` observation-cadence contract
  with per-slot observation/skip counters and separate failed-read accounting.
  Deployment cadence intentionally unset; B2 scheduling not implemented.
- test: Python 3.6 static grammar/import-boundary check for the runtime package.
- No CSI adapter, model loading, inference, B2 integration, or live-camera test.

## 2026-11-23 — Phase 3.1 consistency closure

- Kim PRIMARY_SOURCE_VERIFIED vs MetaPKLot SECONDARY_EXTRACTION_RECORDED kept as distinct evidence states; thesis-defense wording removed.
- B3 decision record marked completed (REVISE, not implemented).
- Origin pointed at canonical `pjazzy314159/jetson-cv` (verified live).
- Quality record unchanged: 94 passed (44 unit + 50 integration).

## 2026-11-23 — Phase 3 project reframe

- Canonical project identity: resource-aware edge-native parking-slot occupancy monitoring on Jetson Nano A02 (PROJECT.md charter + ROADMAP.md).
- Kim et al. 2025 mechanisms verified from the primary source (PMC11991425): mask subdivision, verification/stabilization queues, periodic audit, Tables 2-4; trigger novelty explicitly disclaimed.
- B3 risk-and-staleness scheduler specified with prior-art table and HIGH novelty-risk assessment; decision REVISE, not implemented.
- Runtime target architecture documented with per-component status; live baseline before B3.
- Quality record unchanged: 94 passed (44 unit + 50 integration).


## 2026-11-23 — Phase 2.3 canonical scope and evidence lock

- Canonical README scope (verified B2/B1 numbers, descriptive CI, auxiliary/blocked/future labels); broad 2026 proposal preserved in docs/history/ as superseded.
- Reconstruction report distinguishes archival limits from resolved rerun.
- Audit tooling is location-independent (repo root from file path).
- Recompute verifies full provenance record, sequence binding, stats CIs; clean non-zero failures; 11 tamper/malformed regression tests.
- One-time scratch scripts removed; consolidation README documents repeatables.
- Quality report: 94 passed (44 unit + 50 integration), branch labels synced.

## 2026-11-23 — Phase 2.2 evidence closure

- Evidence states reconciled: MetaPKLot/Kim rows marked SECONDARY_EXTRACTION_RECORDED with table/page refs; duplicate placeholder rows removed; unverified mechanics quarantined.
- Recompute CLI verifies every v3 metric field, provenance, paired CIs and stats artifact within documented tolerance; 5 tamper regression tests.
- Quality accounting corrected to 84 passed (44 unit + 40 integration), verified from JUnit; consistency gate (stale phrases, counts, cross-file numbers) runs in-suite.
- Encoding repair: cp1252/latin-1 mojibake removed from docs; all non-ASCII verified legitimate.

## 2026-11-23 — Phase 2.1 experimental validation

- Provenance closure: every rerun input hash-pinned (model, manifest,
  config, pipeline code, crop inventory); 960 sequence keys + order hash;
  manifest timestamps corrected to measured run start; runner bytes match.
- Statistics: paired bootstrap verifies cluster identities; camera (n=9,
  exploratory) and camera-day (n=27) sensitivity agree with primary result;
  equivalence claims explicitly withheld (no pre-specified margin).
- CLI `recompute` reproduces v3 from the raw dump within tolerance.
- Dashboard shows full-test CIs with descriptive (non-equivalence) reading.
- Citations: Kim official title/authors; unverified mechanism claims quarantined;
  MetaPKLot rows carry table/page refs as secondary extraction.

## 2026-11-23 — Phase 1 recovery and consolidation

- bench: VERIFIED Nano full-test rerun (18,982 obs x4 policies, frozen config,
  weights sha 427ddc08). True macro-F1: B2 0.9862 = B0 0.9862 (paired diff CI
  includes 0) at 48.7% fewer invocations; P1 0.9844; B1 0.8592. Component
  latencies: classifier 5.57 ms p50, trigger 0.074 ms p50 (MAXN, batch=1).
- fix: dashboard prefers v3 verified results, renders v1/v2 superseded tables,
  hardens missing-data and non-dict payloads; v3-preference regression test.

- fix: true binary Macro-F1 in occupancy replay (2026-11-23 audit). The old
  `summarize()` returned the pooled occupied-class F1 under the name `macro_f1`.
  Corrected: occupied/free P/R/F1, true unweighted macro-F1, accuracy,
  confusion matrix, support; empty/invalid input refused. `precision/recall/f1`
  keys remain occupied-class (documented).
- Corrected artifacts `experiments/results/*.v2.json`: old numbers carried as
  occupied-F1 (unchanged); pilot B0 true macro 0.9833 / acc 0.9869 recomputed
  from per-observation labels; gated-policy macro/accuracy NOT VERIFIED.
- fix: latency stats materialize iterables once (generator-safe).
- Dashboard shows occupied/free/macro/accuracy + invocation, avoidance,
  missed/false-transition rates with definitions; history stays quarantined.
- test: now 57 tests (golden + macrofix regression + generator + dashboard smoke).
- docs: project recovery and preflight baseline (specs, inventory, device audit).
- feat: `src/jetson_cv` evaluation toolkit — confusion/occupancy, box+polygon
  geometry, detection AP, dwell errors, benchmark percentiles, run-record schema,
  vendored change-triggered replay harness (provenance-noted copy).
- test history: 41 golden + integration tests incl. FR-06 no-GT refusal and dashboard smoke (superseded by 57 above).
- feat: Flask research dashboard (`dashboard/app.py`) with honest
  NOT MEASURED / NOT AVAILABLE / NOT VERIFIED states + CSV/JSON/Markdown export.
- research: literature, benchmark-protocol, license, novelty and baseline records.
