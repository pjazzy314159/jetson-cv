# Runtime architecture target (Jetson Nano A02)

Live system target. Status per component below; only the offline replay path
is verified. Do not confuse replay metrics with live performance.

| # | Stage | Status | Notes |
|---|---|---|---|
| 1 | Camera / video input | Partially implemented (no live adapter) | Platform-independent frame-source contract + deterministic in-memory/video-file adapters implemented and tested (Phase 4.1, `src/jetson_cv/runtime/`); CSI streamer `app.py` still opens the camera at import and has no buffering, recording, ROI support, or CSI adapter |
| 2 | Parking-space ROI configuration | Partially implemented (schema only) | Versioned normalized-coordinate schema v1 + validator implemented (polygon geometry, self-intersection, duplicate IDs); no real ROI polygons supplied; no masking or crop extraction |
| 3 | Low-cost per-space change signal | Implemented and verified (offline) | 32x32 grayscale abs-diff, 0.074 ms p50 component measurement; live integration pending |
| 4 | Inference scheduling controller | Partially implemented | B0/B1/B2/P1 replay logic verified offline; frozen B2 per-slot controller implemented and golden-tested offline with an injected classifier (Phase 4.2); live scheduler/model integration + B3: planned |
| 5 | Occupancy classifier | Implemented and verified (offline) | SmallCNN `cls_full.pt`, 5.57 ms p50 component measurement; TensorRT engine provenance NOT VERIFIED |
| 6 | Per-space state manager | Planned | Last-verified label/timestamp/state machine; replay-only today |
| 7 | Periodic verification | Partially implemented | B2 audit logic verified in replay; per-slot audit counter implemented offline (Phase 4.2); live audit loop: planned |
| 8 | Event log and telemetry | Planned | Structured per-space events + resource telemetry; nothing collected live yet |
| 9 | Local monitoring interface | Partially implemented | Flask workbench reads stored records (verified offline); live stream view: planned |

## Phase 4.1 implemented foundation (2026-11-24)

Implemented and tested offline on Windows (no camera, no Jetson run):

- `jetson_cv.runtime.frame_source`: BGR `uint8` frame contract, monotonic
  indices/capture timestamps, explicit EOF and `FrameReadError` behavior,
  deterministic close.
- `jetson_cv.runtime.adapters`: deterministic in-memory source and lazy-OpenCV
  video-file source with mocked-capture tests. No CSI/GStreamer adapter.
- `jetson_cv.runtime.roi`: versioned normalized-coordinate ROI schema v1 with
  duplicate-ID, range, degeneracy, and self-intersection validation. No real
  ROI polygons and no masking/cropping.
- `jetson_cv.runtime.cadence`: explicit `frame_stride` / `time_interval`
  observation contract with separate observation, skip, and failed-read
  counters. The deployment cadence is deliberately unset.
- Python 3.6 static grammar/import-boundary check for the runtime package.

Still planned: CSI adapter, stable buffering, real ROI annotation, crop
extraction, B2 live scheduler/classifier integration, per-slot state, live
telemetry, and any live test. See `docs/research/runtime_contracts.md`.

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

## Suggested order (live baseline before B3)

1. Frame acquisition + stable buffering (fix import-time camera open;
   frame-source contract/adapters exist, CSI + buffering pending).
2. ROI configuration + validation (schema/validator exist; real annotations and
   overlay review pending).
3. B2 live inference integration (first working live baseline; the per-slot
   controller/audit logic exists offline, model and camera wiring pending).
4. Per-slot state + periodic audit + structured event output (controller state
   and audit counters exist offline; event log and telemetry pending).
5. Performance/resource telemetry.
6. B3 controller prototype (only after the B3 decision record + frozen protocol).
7. Controlled B3 vs B0/B1/B2/P1 comparison on held-out data.
8. Demo + reproducibility package.

No new web/backend architecture: the existing Flask workbench is the
monitoring interface; live work adds a frame/ROI path, not a new stack.
