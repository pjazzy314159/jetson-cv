# Runtime host-validation evidence (Phases 4.7B–4.8A)

This archive consolidates the phase-specific host validation records. Each section retains its original scope, inputs, checks, results, and limitations. All listed tests used host-side synthetic fixtures or doubles; these records do not establish camera deployment or real-scene accuracy.

## Contents
- [phase47b_image_replay](#phase47b-image-replay)
- [phase47c_slot_events](#phase47c-slot-events)
- [phase47d_replay_provenance](#phase47d-replay-provenance)
- [phase47e_invariants](#phase47e-invariants)
- [phase47f_portable_errors](#phase47f-portable-errors)
- [phase47g_classifier_binding](#phase47g-classifier-binding)
- [phase47h_verified_metadata_guard](#phase47h-verified-metadata-guard)
- [phase48a_shared_frame_core](#phase48a-shared-frame-core)

---

<a id="phase47b-image-replay"></a>
## Phase 4.7B — Host image-sequence replay (evidence)

_Source: `reports/consolidation/phase47b_image_replay.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH, no device files.

## Input provenance

| Item | Detail |
|---|---|
| Images | **Synthetic full-frame fixtures**, generated at run time into `%TEMP%\phase47b_replay\frames` (320×240 PNG, two drawn slots). Nothing committed. |
| Manifest | 9 explicit paths in order: 4 unchanged, 1 with slot A2 changed, 4 unchanged again |
| ROI config | Synthetic schema v1, `reference_frame` 320×240, two slots `A1`/`A2` (100 px squares at 40,40 and 180,40); `camera_id` = `synthetic-fixture-phase47b` |
| Cadence | explicit `frame_stride`, stride 1 |
| Weights (run C only) | `D:\credit_submission\parking_thesis_credit_20261016\laptop\models\cls_full.pt`, SHA-256 `427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc` (matches the provenance record); read-only, not copied |

No CNRPark-EXT **full-frame** image sequence is available on the host, so the
integration path was exercised with synthetic full frames. The only real
parking imagery in this project is the 150×150 per-slot crop set on the Jetson
(`<device-home>/spotfull`), which is *not* a full scene and is not used here.
No real-scene ROI or accuracy claim follows from these runs.

## Runs

| Run | Classifier | Command | Exit | Result |
|---|---|---|---|---|
| A | `injected_test_double` (`MeanIntensityTestClassifier`, threshold 127.5) | `tools/image_replay.py --manifest … --roi … --stride 1 --out report_a.json --preview-dir previews` | 0 | 9 frames, 18 observations, 0 errors, 9 annotated previews |
| B | same as A, rerun | identical command, separate output file | 0 | byte-identical to A (`sha256 c1276c792ae3adf589b7dd51d9dd7530e9062083fe18b327ca69f50af588b87f`, 9,367 B) |
| C | `actual_smallcnn` (weights verified, `--device cpu`) | `… --weights cls_full.pt --weights-sha256 427ddc08… --device cpu` | 0 | 9 frames, 18 observations, 0 errors, 5 classifier invocations |

Committed reports: `reports/consolidation/phase47b_replay_test_double.json`,
`reports/consolidation/phase47b_replay_actual_smallcnn.json`.
Previews (`previews/frame_000..008.png`) stayed in `%TEMP%` and are **not**
committed.

## Observed behaviour (identical invocation pattern in both classifier modes)

| Frame | A1 | A2 |
|---|---|---|
| 0 | `first_observation` (invoked) | `first_observation` (invoked) |
| 1–3 | `retained` | `retained` |
| 4 | `retained` | `change` (invoked) |
| 5 | `retained` | `change` (invoked, change back) |
| 6–7 | `retained` | `retained` |
| 8 | `periodic_audit` (invoked) | `retained` |

- A1: 9 observations, 2 invocations (first + audit at observation index 8).
- A2: 9 observations, 3 invocations (first, two changes); its audit counter was
  reset by those classifications, so no audit fired at index 8 — slots are
  genuinely independent.
- All crops 150×150 (`cropping.roi_to_classifier_crop` on 60×60 px bboxes).
- The **invocation pattern is classifier-independent**, as the frozen B2 policy
  requires; only the predictions differ.

## Classifier modes

- `injected_test_double`: `MeanIntensityTestClassifier`, a deterministic
  brightness rule, labelled as a test double everywhere.
- `actual_smallcnn`: the real `cls_full.pt` behind the unchanged 128×128
  preprocessing. It predicted class 0 for every synthetic solid-colour crop,
  which is expected for out-of-distribution synthetic input and is **not**
  an accuracy measurement.

## Limitations

- No real full-scene parking image sequence was available host-side, so the
  full-frame ROI pipeline is validated only on synthetic frames.
- No ground-truth occupancy labels for these frames: no accuracy, F1, or
  recognition claim.
- Replay timestamps come from the wall clock and are explicitly flagged
  synthetic; cadence is `frame_stride`, so no FPS is derived.
- Device verification: **NOT RUN — intentionally host-only**.

---

<a id="phase47c-slot-events"></a>
## Phase 4.7C — Per-slot state, structured events, replay status (evidence)

_Source: `reports/consolidation/phase47c_slot_events.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH, no device files.

## Inputs

| Item | Detail |
|---|---|
| Images | **Synthetic full-frame fixtures** generated into `%TEMP%\phase47c_replay\frames` (320×240 PNG, two drawn slots). Not committed. |
| Manifest | 9 explicit paths: 4 unchanged, 1 with slot `A2` changed, 1 changed back, 3 unchanged |
| ROI | Synthetic schema v1, `reference_frame` 320×240, slots `A1`/`A2` (60×60 px at 40,40 and 180,40), `camera_id` `synthetic-fixture-phase47b` |
| Cadence | `frame_stride`, stride 1 |
| B2 | frozen defaults: threshold `12.0`, audit interval `8`, `frame_stride` cadence |
| Weights (run C) | `cls_full.pt`, SHA-256 `427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc` (verified; read-only, not copied) |

No real full-scene parking sequence exists on the host, so these runs validate
the pipeline, state machine and event contract — not recognition.

## Runs

| Run | Classifier | Status | Exit | Report | JSONL |
|---|---|---|---|---|---|
| A | `injected_test_double` | COMPLETE | 0 | `phase47c_replay_test_double.json` (13,258 B) | `…jsonl` (2,401 B) |
| A′ | same inputs, rerun | COMPLETE | 0 | byte-identical to A (`sha256 fced5eef…40db0`) | byte-identical (`sha256 4381ac16…0f9af`) |
| B | `actual_smallcnn` (cpu) | COMPLETE | 0 | `phase47c_replay_actual_smallcnn.json` | `…jsonl` (`sha256 89e3c390…e867d`) |
| C | test double, `frame_004.png` corrupted | **PARTIAL** | **1** | `phase47c_replay_partial_frame_read.json` | — |

`run_id` A = `run-d9ce7aa02460e997`; B = `run-aeba815643b9ba01` (different
classifier kind ⇒ different fingerprint, as designed).

## Counters (run A) — 9 frames, 2 slots

```
frames_expected 9   frames_processed 9   frames_failed 0
observations_due 18 observations_succeeded 18 observations_failed 0
classifier_invocations 5
```

## Events (run A, test double)

| # | frame | slot | type | prev → curr | B2 reason | event_id |
|---|---|---|---|---|---|---|
| 0 | 0 | A1 | `slot_state_initialized` | null → 1 | `first_observation` | `evt-5483006cb51fb5a1` |
| 1 | 0 | A2 | `slot_state_initialized` | null → 0 | `first_observation` | `evt-3c47695f112f0b2a` |
| 2 | 4 | A2 | `slot_state_changed` | 0 → 1 | `change` | `evt-9196b488b7326d20` |
| 3 | 5 | A2 | `slot_state_changed` | 1 → 0 | `change` | `evt-6b6153d452064cd3` |
| 4 | 8 | A1 | `slot_state_confirmed` | 1 → 1 | `periodic_audit` | `evt-88dc14637a704fd5` |

Event counts: initialized 2, changed 2, confirmed 1. Final state snapshots:
`{"A1": 1, "A2": 0}`.

## Events (run B, real SmallCNN)

Same 5 invocations and the same shapes, but every prediction was class `0`, so
the three later invocations are `slot_state_confirmed 0 → 0` rather than
`changed`. This is the intended distinction: **a B2 invocation is not a state
change** — only a differing prediction is.

## Partial run (C)

`frame_004.png` was replaced with non-image bytes. Result: `status: PARTIAL`,
exit **1**, `frames_processed 4`, `frames_failed 1`,
`observations_succeeded 8`, and a structured error
`{"category": "frame_read", ...}`. The two events produced by frame 0 were
retained in the report — earlier successful work is never discarded.

## Interpretation rules for partial runs

- The JSON report is the primary record; a PARTIAL report is still written.
- `summary.counters` distinguishes expected/processed/failed frames and
  due/succeeded/failed observations; failed observations are never counted as
  successful.
- `summary.errors` entries carry `category` ∈ {`frame_read`, `crop_geometry`,
  `classifier`, `preview`} plus frame/slot where applicable.
- An events file from a partial run contains only events from observations that
  actually succeeded; it must be read together with the report's status.

## Limitations

Synthetic imagery only; no ground truth; test-double predictions are not
accuracy; `actual_smallcnn` predictions on this synthetic input are equally
non-indicative; no live CSI wiring; no FPS/power claim. Device verification:
**NOT RUN — intentionally host-only**.

---

<a id="phase47d-replay-provenance"></a>
## Phase 4.7D — Replay provenance and event contract hardening (evidence)

_Source: `reports/consolidation/phase47d_replay_provenance.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH. Fixtures are synthetic 320×240
full frames generated in two *different* temporary directories; nothing is
committed but the reports below.

## Inputs

| Item | Detail |
|---|---|
| Frames | 9 synthetic PNGs (two drawn slots `A1`/`A2`), identical bytes in `location_one/` and `second-location/` |
| Manifest | `frames/frame_000.png` … `frame_008.png` (relative entries; the label is what reports carry) |
| ROI | schema v1, 320×240, `camera_id` `synthetic-fixture-phase47d` |
| Cadence | `frame_stride`, stride 1 |
| B2 | frozen defaults: threshold 12.0, audit interval 8 |

## Path independence

| Artifact | `location_one` | `second-location` |
|---|---|---|
| report | `sha256 efee907d93b2fee9681a59a859f80bf131c5c7cc4eb06b1e72d8474e00fde98c` | **identical** |
| events JSONL | `sha256 085d3a0ce37c29afc66646d1cee7f2d55b30b8756ea60afcc69b3118e6e31eb7` | **identical** |
| `run_id` | `run-1087de2f1472eb8c` | identical |

Serialized reports contain **no** `AppData`, `Users`, drive letter or temporary
path; frames carry `image_id` (`f0000-<content sha prefix>`) and `image_ref`
(`frames/frame_000.png`). The only `phase47d` string in the output is the
configured `camera_id`, not a path. Error messages reference the manifest label
and frame index only.

## Classifier descriptor and identity

| Run | Descriptor | run_id |
|---|---|---|
| A (default test double) | `{"kind":"injected_test_double","threshold":127.5}` | `run-1087de2f1472eb8c` |
| B (threshold 200) | `{"kind":"injected_test_double","threshold":200.0}` | `run-46e88619a9d4a7f0` |
| C (real SmallCNN, cpu) | `{"kind":"actual_smallcnn","weight_sha256":"427ddc08…","device":"cpu"}` | `run-f521e6f5ead22041` |

A and B differ in every event id as well, proving the classifier configuration
is inside the fingerprint. Run C is `reproducible: true`; a classifier without a
describable configuration would be reported `{"opaque": true}` and
`reproducible: false`.

## Counters (run A — COMPLETE)

```
frames_expected 9  frames_processed 9  frames_failed 0  frames_not_attempted 0
observations_due 18  observations_succeeded 18  observations_failed 0
classifier_invocations 5
```

## Partial run (corrupted `frame_004.png`)

Exit **1**, `status: PARTIAL`:

```
frames_expected 9  frames_processed 4  frames_failed 1  frames_not_attempted 4
observations_due 8  observations_succeeded 8  observations_failed 0
```

`4 + 1 + 4 = 9`; the two events produced by frame 0 are retained, and the error
is `{"category": "frame_read", "frame_index": 4, "error": "frame_read: could not
decode image 'frames/frame_004.png' …"}` — portable, no absolute path.

## Event streams

Run A (test double): init A1 (1), init A2 (0), A2 changed 0→1 (frame 4), A2
changed 1→0 (frame 5), A1 confirmed by periodic audit (frame 8).

Run C (real SmallCNN): same five invocations, predictions all class 0, so the
three later events are `slot_state_confirmed` — a B2 invocation is not a state
change. JSONL `sha256 3c40d7e1…8e2e`.

Every report above passes `validate_event_sequence()`; the committed JSONLs are
canonical (sorted keys, no spaces) and match the reports line for line.

## Artifacts

`phase47d_replay_test_double.json/.jsonl`, `phase47d_replay_threshold_200.json`,
`phase47d_replay_actual_smallcnn.json/.jsonl`,
`phase47d_replay_partial_frame_read.json`.

`phase47c_*` artifacts remain as historical evidence in the pre-4.7D format
(they contain absolute paths and an `image` field); these 4.7D files supersede
them for portability.

## Limitations

Synthetic imagery, no ground truth, no accuracy/FPS/power claim; the camera is
not calibrated and no production ROI exists; the replay chain is not wired to
the CSI acquisition path. Device verification: **NOT RUN — intentionally
host-only**.

---

<a id="phase47e-invariants"></a>
## Phase 4.7E — Replay accounting and event identity invariants (evidence)

_Source: `reports/consolidation/phase47e_invariants.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH. Synthetic 320×240 full frames, two
slots, nine frames, generated into `%TEMP%\phase47e`; only reports are
committed.

## Frame accounting

Mutually exclusive dispositions, with `frames_decoded` as a diagnostic
overlay:

```
frames_expected      = attempted + not_attempted
frames_attempted     = processed + failed
frames_processed     = completed every due slot and the preview with no error
frames_failed        = attempted entries with >=1 error (unique entries)
frames_decoded       = successfully decoded (may overlap processed/failed)
frames_not_attempted = manifest tail after an early stop
```

| Run | expected | attempted | decoded | processed | failed | not_attempted |
|---|---:|---:|---:|---:|---:|---:|
| COMPLETE (9 frames) | 9 | 9 | 9 | 9 | 0 | 0 |
| corrupt `frame_004` | 9 | 5 | 4 | 4 | 1 | 4 |

Both satisfy `9 = 5 + 4` and `5 = 4 + 1`. Observations stayed separate:
`observations_due 8`, `succeeded 8`, `failed 0`, `classifier_invocations 2`.

Covered by tests: two crop failures on one frame (2 errors, 1 failed frame),
one slot failing while another succeeds (event from the successful slot kept),
preview failure after classification (events kept, frame marked failed),
corrupt first frame (FAILED, stable failed-frame record), corrupt middle frame,
classifier exception after entry, B2 failure before entry, and a clean run.

## Portable references

| Manifest style | Report sha256 | JSONL sha256 |
|---|---|---|
| relative, `rel-one` | `4b3c585e2c755d05fd326d42f5ae7ebe…` | `c9e0f71659682a49869a6573895347a1…` |
| relative, `rel-two` | identical | identical |
| absolute, `abs-one` | `dcfd6f44edf85bffa95fdb927d33dc7d…` | `26d6db5c3e7e1af17d832dc6e1e4bb78…` |
| absolute, `abs-two-deeper` | identical | identical |

Absolute Windows manifest entries become `frame_0000-frame_000.png` labels
(ordinal + sanitized basename); no drive letter, username, `AppData` or
temporary root appears in reports, events or error text. Non-portable
`image_labels` passed to the API are rejected; `../`, drive-letter, UNC,
POSIX-absolute, empty, double-slash and non-string labels all fail the
sanitizer. Duplicate basenames remain distinguishable because `image_id`
carries the content hash.

## Event identity

`validate_event()` now checks `run_id == "run-" + fingerprint[:16]`, recomputes
`event_id` from `run_id|event_index|frame|slot|type`, enforces the
`f<ordinal>-<12 lower hex>` image-id format and portable `image_ref`; the
sequence validator additionally requires contiguous indices from zero,
non-decreasing frame indices, at most one event per (frame, slot), and ROI slot
order when `slot_order` is supplied. All committed Phase 4.7D artifacts validate
unchanged.

## Classifier descriptor

Threshold 200 → `run-b4fb23c8b739fee1` versus `run-7f7d604c01a475b2` for 127.5,
with different event ids. Real SmallCNN run `run-446320a617503bdb` records
`{"kind":"actual_smallcnn","weight_sha256":"427ddc08…","device":"cpu"}` and is
`reproducible: true`. Descriptor validation rejects a threshold that
contradicts the classifier object, NaN/inf/non-numeric thresholds, malformed or
uppercase weight SHAs, unsupported devices, kind mismatches and unknown keys;
an undescribable classifier is explicitly `{"opaque": true}` and
non-reproducible.

## Artifacts

`phase47e_replay_relative.json/.jsonl`, `phase47e_replay_absolute.json`,
`phase47e_replay_threshold_200.json`,
`phase47e_replay_actual_smallcnn.json/.jsonl`,
`phase47e_replay_corrupt_failed_frame.json`.

## Limitations

Synthetic imagery, no ground truth, no accuracy/FPS/power claim; no production
ROI; the replay chain is still not wired to CSI acquisition. Device
verification: **NOT RUN — intentionally host-only**.

---

<a id="phase47f-portable-errors"></a>
## Phase 4.7F — Portable error boundaries and provenance completeness (evidence)

_Source: `reports/consolidation/phase47f_portable_errors.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH.

- Starting SHA: `c8a78b6359fa3dc584c43c038d3c4942c79c2e9d`
- Branch: `research/phase47f-portable-errors-provenance`
- Device verification: **NOT RUN — intentionally host-only**

## Defects and fixes

### 1. Local paths in error messages

| Path | Before | After |
|---|---|---|
| rejected explicit `image_labels` | `image label 0 ('C:\Users\…\f.png') is not a portable relative reference` | `image label 0 is not a portable relative reference (absolute, drive-qualified, UNC, parent-traversal or control-character labels are rejected)` |
| missing image file | `manifest image(s) not found: 'C:\Users\…\gone.png'` | `manifest image(s) not found: frame 0 (frame_0000-gone.png)` |
| manifest entry type | `manifest entry 0 must be a non-empty path string, got 123` | `manifest entry 0 must be a non-empty path string` |

A third leak was found during the audit: `run_image_replay()` hashed content
**before** `source.open()` existence checks, so a missing image surfaced as a
raw `FileNotFoundError` carrying the absolute path through the CLI. The source
is now opened (and its portable error raised) before any hashing; hashing then
happens inside the `try`/`finally` that closes the source.

Portable labels keep the basename by design (`frame_0000-gone.png`); they never
contain a drive letter, username, home directory, temporary root or UNC share.

### 2. `sanitize_image_ref()` control characters

Control characters are now checked on the **raw** value before trimming, so
leading/trailing `\t`, `\n`, `\r`, `\x00` and `\x07` are rejected instead of
being stripped away. Only ordinary surrounding spaces are trimmed; ordinary
normalizations (`./frames/a.png` → `frames/a.png`, `frames\a.png` →
`frames/a.png`) are unchanged.

### 3. `actual_smallcnn` descriptor completeness

| Input | Result |
|---|---|
| valid SHA + `cpu` / `cuda` | reproducible descriptor |
| valid SHA, **no device** | auto-build → `{"kind": "actual_smallcnn", "opaque": true}` (non-reproducible); explicit descriptor → `ValueError: actual_smallcnn descriptor requires an explicit execution device (cpu, cuda)` |
| no SHA | same split: auto-build opaque, explicit rejected |
| unsupported device | `ValueError: unsupported device 'tpu' (expected one of cpu, cuda)` |
| uppercase/short/non-hex SHA | `ValueError` |

Documented policy: `build_classifier_descriptor()` **degrades to opaque** when
it cannot describe the classifier; `validate_classifier_descriptor()` **rejects**
a supplied descriptor that claims more than it can support. Callers cannot
bypass either by calling `compute_run_identity()` directly — it validates every
descriptor (including rejecting `NaN`/`Infinity` via `json.dumps(allow_nan=False)`).

## Event ordinal consistency

`image_id` ordinals must equal `frame_index`:

```
image_id ordinal 5 does not match frame_index 2
```

This is additive: the schema version and `event_id` algorithm are unchanged, and
all committed Phase 4.7D/4.7E artifacts still validate.

## Determinism

Successful replays fed by **absolute** manifest entries in two different
directory roots remain byte-identical (reports and JSONL) — asserted in
`test_absolute_manifest_replay_still_byte_deterministic`, which also proves the
run id is content-based rather than path-based.

## Tests

| Suite | Result |
|---|---|
| `tests/unit/test_portable_errors.py` (new) | 52 passed |
| Full host gate (`-m "not jetson and not infra"`) | see quality README / JUnit |

JUnit: `reports/quality/junit.xml`.

## Limitations

Synthetic imagery; no ground truth; no accuracy/FPS/power claim; no production
ROI; the replay chain is still not wired to CSI acquisition.

---

<a id="phase47g-classifier-binding"></a>
## Phase 4.7G — Runtime classifier descriptor binding (evidence)

_Source: `reports/consolidation/phase47g_classifier_binding.md`; original evidence section retained._

Host only: no camera, no Jetson, no SSH.

- Starting SHA: `03432e25f687786c029e65c4a923d1b2c0ee0785`
- Branch: `research/phase47g-classifier-binding`
- Device verification: **NOT RUN — intentionally host-only**

## Defect and fix

Phase 4.7F validated descriptor *structure* but never proved that the descriptor
described the callable actually used by `run_image_replay()`:

1. a custom callable without `threshold` passed validation with a plausible
   `injected_test_double` descriptor;
2. any callable could be labelled `actual_smallcnn` with a syntactically valid
   SHA/device pair;
3. `SmallCNNClassifier` did not retain the digest that `verify_weight_file()`
   had verified.

Fix: separation of concerns plus a binding check.

| Layer | Function | Responsibility |
|---|---|---|
| Schema | `events.validate_classifier_descriptor` | kinds, exact keys, strict JSON (`allow_nan=False`), finite threshold, lowercase 64-hex SHA, explicit device, opaque semantics |
| Derivation | `image_replay.derive_classifier_descriptor` | descriptor built **only** from the runtime object (exact type check, instance metadata) |
| Binding | `image_replay.bind_classifier_descriptor` | proves the object is a supported implementation whose own metadata matches the descriptor |

`compute_run_identity()` remains a descriptor/identity helper: it validates the
schema but receives no classifier, so it cannot independently prove runtime
behaviour. That limitation is now documented in the contracts.

## Binding matrix (verified by tests)

| Runtime classifier | Descriptor | Result |
|---|---|---|
| `MeanIntensityTestClassifier(127.5)` | matching | reproducible |
| `MeanIntensityTestClassifier(140.0)` | threshold 127.5 | rejected |
| subclass of the supported double | matching | rejected (exact type check) |
| unknown lambda | none | opaque, `reproducible: false` |
| custom callable with `.threshold = 127.5` | none / matching | opaque / **rejected** |
| unknown lambda | plausible actual-SmallCNN descriptor | rejected |
| loaded SmallCNN (verified SHA, cpu) | matching cpu | reproducible |
| loaded SmallCNN (verified SHA, cuda, fake torch) | matching cuda | reproducible |
| loaded SmallCNN (cpu) | descriptor says cuda | rejected |
| loaded SmallCNN | different valid SHA | rejected |
| `SmallCNNClassifier` with no verified SHA | any | never reproducible; explicit claim rejected |
| impostor object exposing `weight_sha256`/`device` | actual-SmallCNN descriptor | rejected (not the supported type) |

Representative rejection messages (no paths, no secrets):

```
reproducible injected_test_double requires the supported
MeanIntensityTestClassifier implementation; the supplied callable is 'Sneaky'
(pass an opaque descriptor for test doubles)

reproducible actual_smallcnn requires a loaded SmallCNNClassifier;
the supplied callable is 'function'

descriptor device 'cuda' does not match the classifier device 'cpu'
```

## Verified metadata from synthetic loader fixtures

```
verified sha == 188889c978c8a536e54c50e0c5e04aa460c5f2135705ed08c6a96f9354375bf0
device        == 'cpu'
derived       == {'kind': 'actual_smallcnn',
                  'weight_sha256': '188889c9…5bf0', 'device': 'cpu'}
SmallCNNClassifier(FakeModel(), FakeTorch(), 'cpu').weight_sha256 is None
```

`load_smallcnn_classifier()` stores exactly the digest returned by
`verify_weight_file()`; a mismatching expectation raises before any classifier
exists, so an unverified SHA can never become instance metadata.

## CLI

`tools/image_replay.py` derives the descriptor from the loaded object
(`derive_classifier_descriptor`), not from `--weights-sha256` / `--device`
arguments, so the CLI cannot assert metadata the object does not carry.

## Tests

| Suite | Result |
|---|---|
| `tests/unit/test_classifier_binding.py` (new) | **23 passed** |
| Full host gate | **913 passed, 0 failed** (unit 806, integration 107) |
| JUnit | `reports/quality/junit.xml` (counts read from the XML, not copied) |

Negative coverage: type substitution, fabricated threshold attribute, impostor
SHA/device object, SHA mismatch, device mismatch, missing verified SHA, and
lambda-as-SmallCNN. Existing 4.7B–4.7F replay, provenance, event, portability
and descriptor tests remain unchanged in intent and pass; the B2 golden tests
are untouched.

## Unchanged

B2 controller, event schema and event-id algorithm, frame counters, image
references, replay status semantics and CLI exit codes.

## Limitations

Synthetic weights and fake torch/model doubles only — no real checkpoint was
loaded in this phase (the real path still requires a verified weight file).
No ground truth, accuracy, FPS or power claim; no production ROI; the replay
chain is still not wired to CSI acquisition.

---

<a id="phase47h-verified-metadata-guard"></a>
## Phase 4.7H — Verified SmallCNN Metadata Construction Guard

_Source: `reports/consolidation/phase47h_verified_metadata_guard.md`; original evidence section retained._

- **Branch**: `research/phase47h-verified-metadata-guard` (not merged into `main`)
- **Starting commit**: `624a73241295ae1f4d5bf67bda6b87a09d0b7243`
- **Device verification**: `NOT RUN — intentionally host-only`

## Problem

`SmallCNNClassifier.__init__(self, model, torch_module, device, weight_sha256=None)` previously accepted an optional `weight_sha256` argument from any caller. Although it validated hex format, it did not verify any weight file, allowing a direct caller to construct an exact `SmallCNNClassifier` with an arbitrary valid-looking SHA-256 and pass runtime binding as reproducible.

## Solution

1. **Removed `weight_sha256` from `SmallCNNClassifier.__init__`**:
   - `SmallCNNClassifier(model, torch_module, device)` always initializes `self._weight_sha256 = None`.
   - Passing `weight_sha256=...` to the public constructor raises `TypeError`.
   - `weight_sha256` remains a read-only `@property`.
2. **Added loader-only internal factory**:
   - `SmallCNNClassifier._from_verified_weights(model, torch_module, device, verified_sha256, _token=None)` checks a module-private `_VERIFICATION_TOKEN = object()` sentinel before attaching the verified digest.
   - `load_smallcnn_classifier()` is the sole caller passing `_token=_VERIFICATION_TOKEN` with the digest returned by `verify_weight_file(weight_path, expected_sha256)`.

## Verification

- `tests/unit/test_classifier_binding.py`: 29 tests (23 existing Phase 4.7G + 6 new Phase 4.7H tests covering public constructor rejection, read-only `weight_sha256`, internal token guard, loader digest provenance from `verify_weight_file()`, mismatching SHA rejection, and failed model load).
- `tests/integration/test_consistency.py`: passes after updating `reports/quality/README.md` to `919` (`812` unit + `107` integration).
- Full host-only pytest gate (`.\.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" --junitxml=reports/quality/junit.xml`): 919 total tests in `reports/quality/junit.xml`. On this Windows host, `test_reference_architecture_structure_real_torch` fails with `OSError: [WinError 4551]` due to an Application Control policy blocking `.venv\Lib\site-packages\torch\lib\shm.dll`; all 918 other host-only tests pass.

## Limitations

- This is an API/provenance integrity guard against accidental or caller-asserted metadata, not a security boundary against arbitrary Python code with module introspection.
- Device verification was intentionally not run (`NOT RUN — intentionally host-only`).

---

<a id="phase48a-shared-frame-core"></a>
## Phase 4.8A — Shared Frame Processing Core

_Source: `reports/consolidation/phase48a_shared_frame_core.md`; original evidence section retained._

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
