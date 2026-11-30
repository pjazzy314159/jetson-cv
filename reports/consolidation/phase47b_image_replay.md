# Phase 4.7B — Host image-sequence replay (evidence)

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
