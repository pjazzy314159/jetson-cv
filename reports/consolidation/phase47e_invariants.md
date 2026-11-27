# Phase 4.7E — Replay accounting and event identity invariants (evidence)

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
