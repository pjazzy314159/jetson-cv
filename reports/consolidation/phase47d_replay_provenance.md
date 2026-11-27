# Phase 4.7D — Replay provenance and event contract hardening (evidence)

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
