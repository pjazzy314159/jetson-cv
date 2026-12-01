# Phase 4.8B — Live frame consumer integration (host-only evidence)

<a id="phase48b-live-frame-consumer"></a>
## Phase 4.8B — Live Frame Consumer Integration

_Source: `reports/consolidation/phase48b_live_frame_consumer.md`; original evidence section retained._

- **Branch**: `research/phase48b-live-frame-consumer` (not merged into `main`)
- **Starting SHA**: `5eec895473bfc161b7575aaad6daef6a4673cfc8` (Phase 4.8A, accepted)
- **`main`**: `4908e441494e100dfbb3e51e68931b98b84690ac` (untouched)
- **Device verification**: `NOT RUN — intentionally host-only`

This report records the original Phase 4.8B run. See the
[current quality report](../quality/README.md) for the hardened branch and
its canonical JUnit, and the
[runtime contract](../../docs/research/runtime_contracts.md#4f-live-frame-consumer-phase-48b-host-only)
for current behavior.

## 1. Initial architecture and API audit (actual APIs, not assumptions)

Inspected at the starting SHA before any change:

- **`runtime/processor.py`** — `FrameProcessor(roi_config, classifier, classifier_kind, classifier_descriptor, run_id, run_fingerprint, stride, preview_writer)`; `process_frame(frame, image_id, image_ref) -> FrameProcessResult`; `note_failed_read()`; `events()`, `observation_counters()`, `slot_states()`, `classification_count()`, `cadence_stats()`, `controller_stats()`; `classifier_invocations` property. Rejects non-`Frame`, non-monotonic `frame.index` (`ValueError`), size mismatch vs ROI (`ImageSequenceError`), bad `image_id` ordinal/format (`ValueError`), non-portable `image_ref` (`ValueError`). Per-frame B2/classifier/crop/preview failures are captured as `result.failed`, not raised.
- **`runtime/image_replay.py`** — `run_image_replay(...)` orchestration (manifest validation, `file_sha256` hashing, `compute_run_identity`, `FrameProcessor` delegation, `ERROR_FRAME_READ` accounting with `note_failed_read()` on decode failure). Owned `CLASSIFIER_*`, `CountingClassifierWrapper`, `bind/derive_classifier_descriptor`, `ImageSequenceError` at 4.8A.
- **`runtime/mailbox.py`** — `LatestFrameMailbox` capacity exactly 1 (`MAILBOX_CAPACITY`); `publish(frame)` overwrites pending and increments `overwritten`, returns replaced flag; `consume(timeout)` waits on a condition predicate loop (spurious-wake safe, monotonic deadline), returns the pending frame at most once, returns `None` on timeout **or** on closed-and-drained; `close()` wakes waiters, is idempotent, preserves one pending frame for a final drain; `publish` after `close` raises `MailboxClosedError`; `publish(None)` and negative timeout rejected. Counters: `published/consumed/overwritten/depth/max_depth/closed`.
- **`runtime/live.py`** — `AcquisitionWorker(source, mailbox, clock, thread_name)`; `start()` opens the source once in the calling thread then starts one daemon producer thread; `request_stop()` / `stop(timeout)` / `join()`; single-use (restart raises `WorkerStateError`). Producer loop publishes every decoded `read()`; `FrameReadError` / `FrameSourceClosedError` / unexpected exception / `None` (end-of-stream) each record `last_error` (`read` / `closed_source` / `unexpected` / `end_of_stream`) and break — except a read aborted by our own shutdown, which exits cleanly with no failure. `finally` always closes the source (records `cleanup_error`) **and** closes the mailbox (drain-once), then marks `running=False`. Telemetry via `snapshot()` (frames_read/published/overwritten/consumed, buffer depth/max, read_failures, running, stop_timed_out, last indices/timestamps, interval stats, last_error/cleanup_error, mailbox_closed).
- **`runtime/frame_source.py`** — `Frame(index, image, capture_timestamp, source_timestamp)` validates non-negative int index (bool rejected), BGR `uint8` `(H,W,3)`, finite timestamps; `width/height` derived; `FrameSource` abstract `read()->Frame|None`, `FrameReadError` on failure (no stale frame), `FrameSourceClosedError` after `close()`, idempotent `close()`.
- **`runtime/adapters.py`** — `InMemoryFrameSource` (eager snapshot, owned 0..N indices, `None` at EOF) and `VideoFileFrameSource` (lazy `cv2`, `grab`/`retrieve` EOF/decode contract). No camera.
- **Existing tests** — `test_live_mailbox.py` (16: capacity, overwrite, drain-once-after-close, wake-on-close on every termination path, spurious-wake safety, no duplicates); `test_live_worker.py` (29: open-once, read/publish, failure propagation, `None`-as-failure, blocked-consumer wake on normal stop **and** on every failure path, pending-drain ≤1, cleanup-exception still closes mailbox); `test_frame_processor.py` (8: direct core, bad-metadata/size/monotonic rejection, preview failure, partial slot failure, replay parity, in-memory source, mailbox handoff, image_id validation with no index advance on failure).

Established semantics (Q&A):

1. `consume()` **does** drain a pending frame after closure, then returns `None`.
2. `consume()` returns `None` for **both** timeout and closed-and-drained; callers distinguish via `mailbox.closed`.
3. `close()` **does** wake blocked consumers (`notify_all`).
4. Overwritten counts are exposed via `mailbox.overwritten` (and `stats()` / worker `snapshot()["frames_overwritten"]`).
5. `AcquisitionWorker` closes the mailbox on **all** termination paths (`finally` in `_run`: normal stop, read failure, closed source, unexpected exception, `None`, cleanup exception).
6. The cadence sampler advances on **source frame index** (`frame_stride`: due iff `index % stride == 0`), not on consumed count.
7. Skipped indices affect B2 observation cadence only by absence: no observation is emitted for a skipped index, no failure is recorded, stride semantics are unchanged (see §5).

## 2. Cleaned shared dependency boundary

Created:

- **`runtime/classifier_binding.py`** — `CLASSIFIER_ACTUAL`, `CLASSIFIER_TEST_DOUBLE`, `CountingClassifierWrapper`, `bind_classifier_descriptor`, `derive_classifier_descriptor`, `validate_classifier_descriptor` (re-exported from `events`). Concrete classifier types imported lazily inside helpers, so no module-level torch/cv2/TensorRT/camera imports and no circular import (`image_replay` is imported only inside `_mean_intensity_classifier_type()`).
- **`runtime/errors.py`** — neutral `ImageSequenceError(FrameSourceError)`. Same base class, same messages.

Preserved compatibility:

- `src/jetson_cv/runtime/image_replay.py` imports/re-exports all six classifier symbols (five from `classifier_binding`, `validate_classifier_descriptor` via the same path) plus `ImageSequenceError` from `errors`; `ImageReadError(FrameReadError, ImageSequenceError)` unchanged. No caller or test import path breaks; exception messages and categories unchanged.
- `processor.py` imports the six symbols from `classifier_binding` and `ImageSequenceError` from `errors`; the `from .image_replay import ...` dependency is gone.
- Static checks: `processor.py` contains no `image_replay` import; `classifier_binding.py` has no top-level `image_replay` import; `src/jetson_cv/runtime/image_replay.py` shows the explicit `from .classifier_binding import` / `from .errors import` boundary. Importing `processor`, `live_consumer`, `classifier_binding`, or `errors` pulls no `torch/torchvision/tensorrt/cv2/gi/gst/pycuda` (subprocess-isolated test).

## 3. LiveFrameConsumer architecture

New module **`runtime/live_consumer.py`** (stdlib + `hashlib` + `events.image_id` + `Frame` only):

- `live_frame_digest(frame)` — SHA-256 over `shape|dtype|` header plus raw bytes.
- `make_live_image_id(frame)` — `events.image_id(frame.index, digest)` (`f<ordinal>-<12hex>`, `IMAGE_ID_PATTERN`-compliant).
- `make_live_image_ref(frame)` — `live/frame_<zero-padded index>` (e.g. `live/frame_000042`): relative, portable, never a filesystem path, never implying persistence. (A `live://` form was rejected because `sanitize_image_ref` treats the empty `//` component as non-portable; the single-slash form passes both the processor validator and `sanitize_image_ref`.)
- `class LiveFrameConsumer(mailbox, processor, consume_timeout=0.05, on_result=None)` — validates the mailbox (`consume/closed/overwritten`) and processor (`process_frame/observation_counters/events`) duck contracts; owns no threads, never closes the mailbox, never touches cameras/files.
- `run(stop_event=None, max_frames=None, worker=None)` — synchronous single-consumer loop: honour `stop_event`/`max_frames`; `consume(timeout)`; `None` + `closed` → break (drained), `None` + open → keep waiting; reject non-`Frame` with `TypeError`; build canonical ID/ref; `process_frame` exactly once per accepted frame; count `processed` vs `failed`; forward each result to `on_result` (bounded — no result list retained); re-raise `process_frame` exceptions (counted, `last_error` set) and callback exceptions (counted as `callback_errors`, `last_error` set). Returns `summary(worker=worker)`.
- `summary(worker=None)` — bounded counters only (see §6).

The application/test owns producer, mailbox, processor, and consumer; the worker is passed to `run()` **only** for status reporting and is never started/stopped/joined by the consumer.

## 4. Frame identity and cadence policy

Identity:

- Keyed by the actual `frame.index` (preserved end-to-end: source → mailbox (object identity) → consumer → processor, which enforces strict monotonicity, so discontinuous indices from overwrites are accepted and duplicates would raise).
- Digest covers shape + dtype + pixels (deterministic for identical content; distinct across shapes/dtypes). `make_image_id` enforces the established `f<ordinal>-<12hex>` format; ordinal mismatch is rejected by `FrameProcessor`.
- References are logical (`live/frame_NNNNNN`), portable, and documented; no path is fabricated and no persistence implied.
- Invalid frames are rejected, never repaired: non-`Frame` → `TypeError`; size mismatch / non-monotonic / bad metadata → `FrameProcessor` raises (`ImageSequenceError`/`ValueError`); the consumer counts the failure, records `last_error`, and re-raises.

Cadence / overwritten-frame policy:

- `LatestFrameMailbox` overwrites are **not** decode failures and **not** failed reads. The consumer never calls `note_failed_read()` for skipped indices (that counter remains reserved for genuine source decode failures, as in replay).
- The sampler keys on `frame.index`: under `frame_stride`, frame `i` is due iff `i % stride == 0`, regardless of how many predecessors were overwritten. Skipped indices simply yield no observation; chronological order is preserved, no observation duplicates, and stride semantics match replay evaluated on the same index subsequence.
- No sampler API addition was needed; an explicit `note_skipped` hook was deliberately not introduced. Tests pin `failed_reads == 0` after overwrites and verify due-counts for surviving indices.

## 5. Lifecycle and error handling

`summary()` counters: `frames_consumed`, `frames_processed`, `frames_failed`, `mailbox_overwritten`, `classifier_invocations`, `observations_due`, `observations_succeeded`, `observations_failed`, `events_emitted`, `callback_errors`, plus `status` (`completed` | `interrupted` | `producer_failed`), `producer_error`, `last_error`. No replay-only `expected/attempted/not_attempted` counters; no per-frame record retention. Invariant: `frames_consumed == frames_processed + frames_failed` once drained.

Behaviour:

- Per-frame B2/classifier/crop/preview failure → failed result, counted, forwarded to `on_result`, loop continues.
- `process_frame` exception → counted as failed, `last_error` set, re-raised (caller sees the rejection; `summary()` still reflects the count).
- `on_result` exception → `callback_errors` incremented, `last_error` set, re-raised.
- Mailbox closure → pending frame drains once, then `None` + `closed` ends the loop.
- Producer failure → supply `worker` to `run()`; any `snapshot()["last_error"/"cleanup_error"/"read_failures"]` yields `status="producer_failed"` with `producer_error` set — a clean `completed` is never reported when the producer failed. (Note: `InMemoryFrameSource` EOF surfaces as `end_of_stream` producer failure because a live camera has no EOF; clean-shutdown tests use blocking sources or omit `worker`.)
- Normal shutdown (closed + drained, no interruption, no producer error) → `completed`.
- Interruption (`stop_event` set) → prompt break, `status="interrupted"`.
- Events and slot states are read from `FrameProcessor`, never duplicated.

## 6. Test results (host-only)

New `tests/unit/test_live_consumer.py`: 22 tests — 4 boundary (re-exports + binding behaviour + static no-circular + subprocess heavy-import freedom) and 18 live-consumer areas (§7 items 1–18). All deterministic; only bounded `consume_timeout`/join waits; synthetic frames only.

Full supplemental gate:

- Command: `.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" -k "not test_reference_architecture_structure_real_torch" --junitxml=junit_48b.xml`
- **collected 950, deselected 1, passed 949, failed 0, errors 0, skipped 0**
- JUnit: `tests=949 failures=0 errors=0 skipped=0`
- Unit 841 (incl. `live_consumer` 22) + integration 108 = 949.
- Existing suites preserved: `test_frame_processor` 8, `test_image_replay` 26, cadence/B2/event/provenance/invariant/binding/py36 suites all pass; replay parity unchanged.

Additional gates: Python 3.6 grammar check OK (18 runtime modules); `git diff --check` clean; B2 golden + replay-parity subsets pass; post-run consistency audit `CONSISTENT` (see §7).

## 7. JUnit / consistency audit

- Temporary JUnit: `junit_48b.xml` (`tests=949 failures=0 errors=0 skipped=0`).
- Quality README updated to 949 (841 unit + 108 integration); committed `reports/quality/junit.xml` intentionally left as the Phase 4.8A evidence (927).
- Post-run audit: `.\.venv\Scripts\python.exe reports/consolidation/consistency_audit.py --junit junit_48b.xml --readme reports/quality/README.md` → `junit tests=949 failures=0 errors=0`, `CONSISTENT`.
- At this revision, the default audit read the 4.8A JUnit (927 tests). The
  cleanup branch refreshed that path with its own completed run.

## 8. Documentation

- Created: `reports/consolidation/phase48b_live_frame_consumer.md` (this file).
- Updated: `reports/quality/README.md` (949 counts + temp JUnit provenance); `docs/research/runtime_architecture.md` (Phase 4.8B live-consumer wiring, ownership, identity/cadence policy); `docs/research/runtime_contracts.md` (live-consumer module row + lifecycle/identity/cadence/reporting contracts); `CHANGELOG.md` (Phase 4.8B entry).
- Producer/consumer ownership, mailbox overwrite behaviour, skipped-frame cadence policy, logical image references, shutdown semantics, error handling, and live-session counters are documented in the module docstrings and §§3–5 above.

## 9. Known limitations

- Host-only synthetic frames; no CSI/GStreamer capture, no Jetson execution, no FPS/power/latency validation.
- `InMemoryFrameSource` EOF is modelled as producer failure (`end_of_stream`); live cameras have no EOF — callers that need a clean EOF semantic must use a blocking source with `request_stop()`.
- `max_frames` with a fast concurrent producer is inherently racy (capacity-1 overwrites); deterministic bounding is tested with closed mailboxes and `max_frames=0/1`.
- Logical refs (`live/frame_NNNNNN`) are portable identifiers, not persistent storage; no live log sink, database, or resource telemetry is added.
- The original 4.8B run used temporary JUnit evidence. The cleanup run is
  recorded in the [current canonical JUnit](../quality/junit.xml).

## 10. Device verification

`NOT RUN — intentionally host-only`

## 11. Commit SHAs

(To be filled at commit time; branch ancestry verified from `5eec895473bfc161b7575aaad6daef6a4673cfc8`, `main` untouched at `4908e441494e100dfbb3e51e68931b98b84690ac`, no push/merge.)

## 12. Verdict

`PASS` (host-only gate green, boundaries preserved, no 4.8A regressions; device verification explicitly not run).
