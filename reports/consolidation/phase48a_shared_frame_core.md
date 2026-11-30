# Phase 4.8A — Shared Frame Processing Core

- **Branch**: `research/phase48a-shared-frame-core` (not merged into `main`)
- **Starting commit**: `aea40abca5dd24bea5cbff606fb8d62dc988dbbd`
- **Device verification**: `NOT RUN — intentionally host-only`

## Architecture Before / After

- **Before**: `run_image_replay()` in `src/jetson_cv/runtime/image_replay.py` owned both manifest/file orchestration and per-frame ROI crop, cadence, B2, classifier, state, and event logic.
- **After**: `FrameProcessor` and `FrameProcessResult` in `src/jetson_cv/runtime/processor.py` own the per-frame ROI -> cadence -> B2 -> classifier -> state -> event core. `run_image_replay()` remains the image-sequence orchestrator (manifest validation, hashing, run identity, frame reads, corrupt-frame accounting, report assembly) and delegates decoded frames to `FrameProcessor.process_frame()`.

## Ownership Boundaries

- `FrameProcessor` owns: validated `ROIConfig`, `ObservationCadenceSampler`, per-slot `B2SlotController`, bound classifier + `CountingClassifierWrapper`, `SlotStateManager`, event sequence, observation counters, optional `preview_writer`, and immutable `run_id` / `run_fingerprint`.
- `FrameProcessor` does **not** own: frame-source lifecycle, image-file paths, manifest loading, camera lifecycle, mailbox lifecycle, or replay-specific `expected/attempted/not_attempted` accounting.
- Single-consumer ownership: `process_frame()` is not thread-safe and is designed for one consumer thread.

## Verification

- `tests/unit/test_frame_processor.py` + `tests/unit/test_runtime_py36_syntax.py`: 16 passed (7 new Phase 4.8A tests covering direct processor behavior, metadata/size/monotonicity validation, preview & partial slot failures, replay parity, `InMemoryFrameSource`, and `LatestFrameMailbox` handoff/closure; 9 Python 3.6 syntax & import-boundary tests).
- Existing replay/event/provenance/binding/invariants/portability suite: 223 passed.
- Supplemental host-only pytest gate (`-m "not jetson and not infra" -k "not test_reference_architecture_structure_real_torch"`): 923 passed, 1 deselected (`test_reference_architecture_structure_real_torch` blocked by Windows Application Control on `.venv\Lib\site-packages\torch\lib\shm.dll`), and 2 consistency audit failures prior to updating `reports/quality/README.md` to `925` (`818` unit + `107` integration).

## Limitations

- `FrameProcessor` is not yet wired to a live `AcquisitionWorker` / `LatestFrameMailbox` consumer loop (deferred to Phase 4.8B).
- Device verification was intentionally not run (`NOT RUN — intentionally host-only`).
