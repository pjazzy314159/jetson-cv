# Runtime architecture target (Jetson Nano A02)

Live system target. Status per component below. Offline parking-occupancy
replay is evaluated. The CSI camera capture adapter is implemented and
bounded 30-frame Nano smoke-tested (Phase 4.5A). Continuous CSI acquisition
with a bounded (capacity-1) latest-frame handoff is implemented and verified
on the Nano (Phase 4.7A: 301 frames / 0 overwrites with a fast consumer, 302
frames / 135 overwritten with a 60 ms consumer delay). Camera-independent
ROI-to-bbox crop geometry is implemented (Phase 4.6B, `cropping.py`). A
host-testable live-frame consumer loop exists (`LiveFrameConsumer` →
`FrameProcessor`, Phase 4.8B, synthetic frames only, no camera, no Jetson
run), composed into a full host-testable session (`LiveSession`, Phase 4.8C:
worker/mailbox/consumer/processor wiring with coordinated lifecycle, still
host-only), but neither is wired to the continuous live CSI acquisition
path. Real
ROI annotation/configuration is not implemented, and the crop geometry is
not integrated into continuous live CSI acquisition or B2 inference. The
crop→cadence→B2→classifier chain **is** implemented and host-verified for
ordered still-image sequences (Phase 4.7B). B2 live inference is not
implemented. End-to-end parking monitoring is not verified. Do not confuse
replay metrics with live performance.

| # | Stage | Status | Notes |
|---|---|---|---|
| 1 | Camera / video input | Partially implemented (CSI adapter + bounded handoff) | Platform-independent frame-source contract + deterministic in-memory/video-file adapters (Phase 4.1) plus `CsiCameraFrameSource` CSI/GStreamer adapter with bounded appsink (Phase 4.5A); `AcquisitionWorker` + capacity-1 `LatestFrameMailbox` provide continuous acquisition with measured overwrite telemetry (Phase 4.7A, Nano-verified). Host-testable live-frame consumer (`LiveFrameConsumer` → `FrameProcessor`, Phase 4.8B, host-only, synthetic frames) wires the mailbox to the shared per-frame core without camera/files; CSI streamer `app.py` remains unused by the runtime |
| 2 | Parking-space ROI configuration | Partially implemented (schema + crop geometry + annotation tool) | Versioned normalized-coordinate schema v1 + validator (polygon geometry, self-intersection, duplicate IDs), Phase 4.6B `cropping.py` (ROI→bbox→max-side-150 BGR crop), and Phase 4.6C local annotation tool (`tools/roi_annotator/`, reference image only); no real ROI polygons supplied, no calibrated deployment camera, no masking/rectification |
| 3 | Low-cost per-space change signal | Implemented and verified (offline) | 32x32 grayscale abs-diff, 0.074 ms p50 component measurement; live integration pending |
| 4 | Inference scheduling controller | Partially implemented | B0/B1/B2/P1 replay logic verified offline; frozen B2 per-slot controller implemented and golden-tested offline with immutable config + binary prediction validation (Phase 4.2/4.3); live scheduler/model integration + B3: planned |
| 5 | Occupancy classifier | Partially implemented (adapter + host pipeline) | SmallCNN `cls_full.pt`, 5.57 ms p50 component measurement; hash-verified loader; Nano weight re-verified + bounded on-device parity PASSED in Phase 4.4C (18 + 10 comparisons); driven end-to-end by the Phase 4.7B image-sequence replay on synthetic frames (host only); TensorRT engine provenance NOT VERIFIED |
| 6 | Per-space state manager | Partially implemented (offline + host replay) | `runtime/state.py` tracks the last confirmed class per slot with initialized/changed/confirmed transitions (Phase 4.7C), fed by the image-sequence replay; live state/event wiring to the CSI path: planned |
| 7 | Periodic verification | Partially implemented | B2 audit logic verified in replay; per-slot audit counter implemented offline (Phase 4.2); audit-driven confirmations surface as `slot_state_confirmed` events; live audit loop: planned |
| 8 | Event log and telemetry | Partially implemented (structured events, file output) | Versioned event schema v1 with deterministic run/event identity and JSONL export from replay (Phase 4.7C); no live log sink, database, or resource telemetry yet |
| 9 | Local monitoring interface | Partially implemented | Flask workbench reads stored records (verified offline); live stream view: planned |

## Phase 4.1 implemented foundation (2026-11-24; state at Phase 4.1 completion)

Implemented and tested offline on Windows (no camera, no Jetson run):

- `jetson_cv.runtime.frame_source`: BGR `uint8` frame contract, monotonic
  indices/capture timestamps, explicit EOF and `FrameReadError` behavior,
  deterministic close.
- `jetson_cv.runtime.adapters`: deterministic in-memory source and lazy-OpenCV
  video-file source with mocked-capture tests. No CSI/GStreamer adapter yet
  (added in Phase 4.5A).
- `jetson_cv.runtime.roi`: versioned normalized-coordinate ROI schema v1 with
  duplicate-ID, range, degeneracy, and self-intersection validation. No real
  ROI polygons and no masking/cropping.
- `jetson_cv.runtime.cadence`: explicit `frame_stride` / `time_interval`
  observation contract with separate observation, skip, and failed-read
  counters. The deployment cadence is deliberately unset.
- Python 3.6 static grammar/import-boundary check for the runtime package.

Still planned at Phase 4.1 completion: CSI adapter, stable buffering, real ROI annotation, crop
extraction, B2 live scheduler/classifier integration, per-slot state, live
telemetry, and any live test. See `docs/research/runtime_contracts.md`. (CSI
adapter + bounded capture smoke test landed in Phase 4.5A.)

## Phase 4.2 B2 per-slot controller (2026-11-24)

Implemented and tested offline on Windows (no camera, no model, no Jetson run):

- `jetson_cv.runtime.b2`: frozen 32x32 BGR->grayscale float32 signal with
  explicit `INTER_LINEAR`, and per-slot B2 scheduling (`d > 12.0`, audit every 8
  observations, first observation classified, every classification resets the
  audit counter).
- One independent controller per slot with last classified signal, state, audit
  counter, observation count, and invocation count.
- Structured per-observation results and transactional classifier-failure
  behavior (state/counters unchanged; caller may retry).
- Golden tests for threshold equality, last-classified comparison, audit timing,
  change/audit coincidence, slot isolation, invalid input, and determinism.

Still absent: classifier model loading, preprocessing, ROI crop extraction, CSI
adapter, live scheduler wiring, and any live B2 validation. No temporal
equivalence with the offline experiment is claimed.

## Phase 4.3 SmallCNN adapter (2026-11-24, offline only — Nano BLOCKED)

Implemented and tested offline on Windows (no camera, no Nano run):

- `jetson_cv.runtime.b2` hardening: immutable `B2Config` (defensive copy per
  controller), binary prediction validation (`int` 0/1 or NumPy integer,
  normalized to plain `int`), transactional rejection of invalid outputs.
- `jetson_cv.runtime.smallcnn`: exact reference SmallCNN + preprocessing
  (BGR→RGB, 128×128 `INTER_LINEAR`, float32/255, NCHW batch-1, `no_grad`,
  `argmax(1).item()`), hash-verified strict loader, explicit CUDA/CPU device
  (CUDA refuses silent CPU fallback), no input mutation, no shared state.
- Windows tests with synthetic fixtures + injected fake torch/model: architecture
  structure/state-dict keys (real torch), loader integrity, preprocessing
  exactness, deterministic inference, invalid-output rejection.
- Nano conformance predeclared in
  `reports/consolidation/phase43_nano_conformance.py` but NOT RUN in this
  phase: Jetson unreachable (Tailscale starting and SSH timing out over both
  routes). No weight re-verification, device/version check, or
  decision-parity result at this phase (later established in Phase 4.4C).

Still absent at this phase: Nano weight/SHA re-verification, on-device
inference, live B2 integration, ROI crop extraction, CSI adapter, and any
live validation. No accuracy, F1, benchmark, or energy claim.

## Phase 4.3.1 hardened conformance harness (2026-11-24, NOT RUN)

No Jetson execution attempted in this phase (SSH/Tailscale recovery explicitly
out of scope). The harness in
`reports/consolidation/phase43_nano_conformance.py` now:

- Rejects `--limit 0`/negative/non-integer, empty manifests, fewer than two
  keys, empty/multi-sequence wrappers, empty sequences, malformed pairs,
  invalid rel paths, and unexpected frozen config
  (`thr` 12.0, `audit` 8); verifies weight + reference SHA-256 and records
  manifest/config SHA-256 plus the exact key/sequence/path/count selection
  before any inference, aborting (NOT_RUN/FAIL, never PASS) on any failure.
- Compares, per observation, 32x32 signals, 128x128 NCHW tensors, recorded
  reference predictions vs runtime predictions, invocation decisions, states,
  change scores (tolerance 1e-6), inferred reasons (change precedence on
  coincidence), and audit counters; missing crops fail the run.
- Runs a separate deterministic audit-control (one repeated crop x10) proving
  initial classification, seven retained observations, periodic audit at
  exactly the 9th observation, and counter reset.
- Reports `status` PASS/FAIL/NOT_RUN with selected/compared counts; `match` is
  true only when at least one observation was compared and everything matched.

Host-side regression coverage lives in
`tests/unit/test_conformance_helpers.py` (synthetic, no Jetson/CUDA/weights).
The `smallcnn` import-boundary test now uses a subprocess-isolated check.

Still absent: CSI/GStreamer adapter; no real ROI polygons; no live-camera, FPS,
power, or deployment validation. Bounded Nano parity (Phase 4.4C) does not
imply general accuracy, throughput, or readiness.

Phase 4.3.2 (correctness-only, NOT RUN) fixed harness diagnostics without
touching policy, model, preprocessing, or sample selection: execution failures
stay FAIL even with zero compared observations (NOT_RUN is pre-start only,
stage reasons preserved), comparison/failed counts are split per dataset vs
audit control with `total == dataset + audit_control`, and predictions are
strictly typed (booleans rejected). Host-side regression coverage added; see
`tests/unit/test_conformance_helpers.py`.

Phase 4.3.3 (correctness-only, NOT RUN) moved every per-observation diagnostic
step into the exception boundary, aborts a sequence at the first failed
observation (failed point + unprocessed tail counted once as failed, never
compared, controller state untouched, fresh controller for the next sequence),
and wraps dependency/model/reference-module/weight/CUDA/adapter setup as
`NOT_RUN` with structured stage errors. Reference signal and reference-policy
failures now always produce JSON reports. No policy/model/preprocessing/
selection/audit-protocol change; Nano execution remained NOT RUN at this phase
(see Phase 4.4C for the bounded PASS).

Phase 4.3.4 (correctness-only, NOT RUN) makes environment metadata non-fatal
(`safe_module_version` handles `ImportError`/`OSError`/`RuntimeError` without
importing optional dependencies before setup), converts dataset `imread`
`None`/exceptions into structured `dataset_crop_read` failures, protects
dataset and audit-control controller construction with exact all-failed
accounting, and normalizes invalid CLI arguments into `NOT_RUN` JSON
(`error.stage="arguments"`, non-zero exit). Nano execution remained NOT RUN at
this phase (see Phase 4.4C for the bounded PASS).

Phase 4.4B (explicit pre-execution protocol amendment, NOT RUN) corrects the
sample-selection contract without touching policy, model, preprocessing,
thresholds, audit interval, or comparison semantics: read-only Phase 4.4A
forensics proved the device `full_days.json` holds one wrapped sequence per
top-level key (960 keys / 18,982 observations), so the original "first 2
segments under the first key" rule is replaced by "first 2 sorted keys, one
unwrapped sequence each" (expected 18 observations at `--limit 9`).
`segment_index` is renamed to `sequence_index` in reports and tests.
Forensic record: `reports/consolidation/phase44a_manifest_forensics.md`.

Phase 4.4C (bounded execution, PASS 2026-11-25) provisioned exact revision
78e3dfb via Git bundle to the isolated Nano directory
`<device-home>/jetson-cv-conformance-78e3dfb`, verified all prerequisites
(model/reference SHAs, frozen `thr` 12.0 / `audit` 8, manifest, 18/18 crops),
and ran the amended harness once (`--limit 9`): 18 dataset + 10
audit-control comparisons, all matched, exit 0, empty stderr. Evidence:
`reports/device_audit/phase44c_preflight.md` +
`reports/device_audit/phase44c_conformance.json`. Bounded parity only; no
accuracy, FPS, power, or deployment claim.

Phase 4.5A (CSI frame source + bounded capture smoke test, PASS 2026-11-25)
adds `src/jetson_cv/runtime/csi.py` (`CsiCameraFrameSource`: explicit
open/close, strict config validation, testable `nvarguscamerasrc` pipeline
builder, bounded `appsink max-buffers=1 drop=true sync=false`, lazy OpenCV,
source-owned indices, monotonic capture timestamps, `FrameReadError` with
deterministic release and no stale frames; 3.6-compatible, no Flask/ROI/B2/
threading additions). Exact revision 0686f9d was provisioned to the isolated
Nano directory `<device-home>/jetson-cv-csi-0686f9d` and a bounded capture
smoke test ran once (IMX219 sensor, 30/30 valid BGR 720x1280 frames, exact
indices 0-29, monotonic timestamps, clean close, exit 0). Evidence:
`reports/device_audit/phase45a_csi_smoke.md` +
`reports/device_audit/phase45a_csi_smoke.json`. Capture smoke test only; no
FPS, latency, power, ROI, B2 live inference, or deployment claim.

## Phase 4.8B live-frame consumer (host-only, 2026-11-30)

Host-testable wiring `AcquisitionWorker -> LatestFrameMailbox -> LiveFrameConsumer
-> FrameProcessor` is implemented and tested with synthetic frames only (no CSI,
no Jetson). `LiveFrameConsumer` (`src/jetson_cv/runtime/live_consumer.py`) is a
synchronous single-consumer loop owned by the caller: it never opens cameras,
starts workers, closes mailboxes, reads files, or creates threads. Frame
identity is canonical (`frame.index` + SHA-256 over shape/dtype/pixels →
`f<ordinal>-<12hex>`; logical ref `live/frame_NNNNNN`, never a path). Overwritten
mailbox frames are not decode failures: the cadence sampler keys on source
index (`index % stride == 0`), `note_failed_read()` is never called for skips,
and stride semantics match replay on the surviving subsequence. Set
`event_sink` and `retain_events=False` on the processor for live operation
with bounded event memory. The sink receives each event synchronously in sequence
order. The summary uses a running count of successful emissions.

The summary reports `frames_consumed/processed/failed`, `mailbox_overwritten`,
`classifier_invocations`, `observations_due/succeeded/failed`,
`events_emitted`, `callback_errors`, `status`, `producer_error`, and
`last_error`. Producer failure (via `run(worker=...)`),
interruption (`stop_event`), and closure drain have explicit outcomes.
Callback, processing, sink, and worker snapshot exceptions propagate and
leave the consumer in the terminal `failed` state. See the
[runtime contract](runtime_contracts.md#4f-live-frame-consumer-phase-48b-host-only)
and [quality report](../../reports/quality/README.md).
Device verification remains NOT RUN — intentionally host-only.

## Phase 4.8C live session composition (host-only, 2026-12-01)

`LiveSession` (`src/jetson_cv/runtime/live_session.py`) composes the
existing pieces — caller-supplied source, `AcquisitionWorker`,
`LatestFrameMailbox` (capacity 1), `LiveFrameConsumer`, and
`FrameProcessor` — without reimplementing any of them and without new
threads. All dependencies are explicit and injectable (a ready processor
may be supplied, otherwise the session builds one with the caller's
`event_sink` and `retain_events=False`). A prebuilt processor declares
`retains_events=False` and `has_event_sink=True` through public properties.
The session reports `events_delivered=None` for that caller-owned sink.
A supplied worker must expose the identical source and mailbox used by the
session. The source must provide `open()`, `read()`, and `close()`.
The session owns the wiring and coordinated lifecycle: construct → `start()` (source opens
exactly once, one producer thread) → consumer loop on the calling thread
→ `request_stop()` → bounded worker join → exactly one worker snapshot →
final summary. The source is closed exactly once: by the worker when its
thread ran, by the session only when `start()` failed before thread
creation (never concurrently with a live worker thread).

Failure outcomes are explicit and non-overwriting: source open failure
(`failed`/`start`, session closes the source); read/producer/`end_of_stream`
failures (`producer_failed`, preserving the worker's `end_of_stream`
meaning); consumer/processor/sink/callback errors (terminal `failed`/
`consume`, original error re-raised); snapshot errors (`failed`/`snapshot`);
stop (`interrupted`, taking precedence over producer failure); join timeout
(`failed`/`shutdown` with `join_timed_out`, thread left to finish).
Cleanup errors are recorded alongside — never over — the primary error.
`shutdown_ok` tracks confirmed teardown independently of processing status.
After a successful join, the worker's public cleanup outcome can confirm
source close even if the telemetry snapshot fails.
A slow synchronous sink back-pressures the consumer and increases mailbox
overwrites. Host-tested only (fake sources, synthetic frames); no CSI
execution, no real ROI polygons, no Jetson run.
Device verification remains NOT RUN — intentionally host-only.

## Phase 4.9 CSI adapter host integration

The existing CSI source composes directly with `LiveSession`. The host test
substitutes a scripted `cv2.VideoCapture` and verifies the GStreamer backend
argument, ordered frames, producer failure propagation, sink delivery, and
bounded shutdown. Downstream cropping and processing use the normal path.
Camera identity, target mode, software status, and device capture require the
future gates in the [CSI acceptance protocol](../operations/csi_device_acceptance.md).
Device verification **NOT RUN — intentionally host-only**.

## Suggested order (live baseline before B3)

1. Frame acquisition + stable buffering — adapter implemented (Phase 4.5A,
   `CsiCameraFrameSource`, bounded appsink, no import-time camera open);
   buffering stays in GStreamer by design, no Python queue.
2. ROI configuration + validation (schema/validator exist; real annotations and
   overlay review pending).
3. Use the host-tested CSI adapter and `LiveSession` for the separately
   approved camera and live baseline gates.
4. Per-slot state + periodic audit + structured event output (controller state
   and audit counters exist offline; event log and telemetry pending).
5. Performance/resource telemetry.
6. B3 controller prototype (only after the B3 decision record + frozen protocol).
7. Controlled B3 vs B0/B1/B2/P1 comparison on held-out data.
8. Demo + reproducibility package.

No new web/backend architecture: the existing Flask workbench is the
monitoring interface; live work adds a frame/ROI path, not a new stack.
