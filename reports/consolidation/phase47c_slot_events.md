# Phase 4.7C — Per-slot state, structured events, replay status (evidence)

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
