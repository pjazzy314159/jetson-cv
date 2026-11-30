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

## Dependency Boundary Recommendation (Phase 4.8B)

- `processor.py` currently imports `CLASSIFIER_ACTUAL`, `CLASSIFIER_TEST_DOUBLE`, `CountingClassifierWrapper`, `bind_classifier_descriptor`, `derive_classifier_descriptor`, `validate_classifier_descriptor`, and `ImageSequenceError` from `src/jetson_cv/runtime/image_replay.py`.
- All of those except `ImageSequenceError` are shared runtime/classifier-binding primitives rather than replay-specific logic. In Phase 4.8B, moving them into a neutral `runtime/classifier_binding.py` module will cleanly decouple `processor.py` from `src/jetson_cv/runtime/image_replay.py`.

## Verification

- **Superseded historical run** (prior to consistency-audit lifecycle separation): 923 passed, 1 deselected, 2 consistency audit failures (`test_consistency_audit_passes`, `test_audit_is_location_independent`) due to reading stale `reports/quality/junit.xml` in-session.
- **Final supplemental host-only pytest gate** (`.\.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" -k "not test_reference_architecture_structure_real_torch" --junitxml=E:\LAB\junit_supplemental.xml`): **927 passed, 1 deselected** (`819` unit + `108` integration; `test_reference_architecture_structure_real_torch` deselected due to Windows Application Control blocking `.venv\Lib\site-packages\torch\lib\shm.dll`), `0` failed, `0` errors, `0` skipped.
- **Post-run JUnit audit** (`.\.venv\Scripts\python.exe reports/consolidation/consistency_audit.py`): `junit tests=927 failures=0 errors=0`, `CONSISTENT`.
- **Focused `test_frame_processor.py` + `test_runtime_py36_syntax.py`**: 17 passed (8 in `test_frame_processor.py`, 9 in `test_runtime_py36_syntax.py`).

## Limitations

- `FrameProcessor` is not yet wired to a live `AcquisitionWorker` / `LatestFrameMailbox` consumer loop (deferred to Phase 4.8B).
- Device verification was intentionally not run (`NOT RUN — intentionally host-only`).
