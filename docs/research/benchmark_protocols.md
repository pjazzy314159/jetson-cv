# Benchmark protocols (pinned for this workbench)

## Task separation (durable rule)

Evaluate each task separately with its own ground truth and metric. Never
combine tasks into one generic system-accuracy score, and never report a
metric whose required ground truth or measurement evidence is absent.

| Task | Required ground truth | Primary metric | Also allowed |
|---|---|---|---|
| Vehicle detection | annotated frame-level boxes/classes | AP/mAP at stated IoU thresholds | precision, recall, F1, per-class AP |
| Parking occupancy | spot geometry + occupied/free labels | MetaPKLot Macro-F1 where prescribed | accuracy, per-class precision/recall/F1 (labelled secondary) |
| Tracking | ordered sequences + persistent GT IDs | official evaluator + identity metrics | IDF1, HOTA, MOTA, ID switches |
| Dwell time | persistent vehicle IDs + timestamps | paper-defined temporal metric | MAE/RMSE and timing errors as supplementary only |
| Parking-spot extraction | geometric ground truth (polygons/rotated boxes) | applicable geometric matching protocol | AP50, AP@[.50:.95], IoU distribution |
| Runtime | measured latency/throughput stages | percentiles over repeated runs | FPS, p95, memory/CPU/GPU, energy only if instrumented |

## Comparison rules

- Cite the primary source with exact table/section; match task, metric
  definition, data split, and hardware before comparing values.
- Model benchmark figures from desktop GPUs are not deployment predictions
  for the Nano; no cross-hardware comparison without a same-protocol run.
- Distinguish verified runs, secondary extractions, historical unverified
  figures, and synthetic fixtures. Historical figures stay quarantined and
  are never revived as current measurements.

## Cross-dataset (LODO) protocol

- Verify the official protocol against the original paper and challenge
  materials before running or reporting anything.
- Hold out an entire dataset/domain for testing and rotate the held-out
  dataset. No target-domain leakage in training or tuning.
- Record exclusions and potential selection bias; report per-fold results and
  variability, not a single pooled number.
- PLds access limitations stay explicit: never silently substitute another
  dataset and claim complete LODO compliance.

## Occupancy replay (from credit package, frozen rules R1-R5)

Pre-filtered eligible observations, day-separated splits, identical initial
states and classifier outputs across policies. Trigger decisions label-blind
(images only). Report per policy: n, invocations, avoided_frac, precision,
recall, F1 (= Macro-F1 for the binary task), state_flips,
false_transition_rate, retained_wrong_rate, labelled_transitions, missed_rate.

## Latency methodology (10-step, detailed below)

1. Pin model hash, code SHA, config, dataset manifest. 2. Fix resolution,
   batch (=1 for realtime), backend, precision, thresholds. 3. Warmup, record
   count. 4. Repeated iterations → median + p90/p95 (+mean/std). 5. Separate
   preprocess / transfer / inference / postprocess / application stages.
6. Report effective FPS, drops, queue policy. 7. Record device identity,
   power mode, temperature, throttling. 8. Memory/CPU/GPU via validated tools;
   power only via real instrumentation. 9. Repeat per platform (Windows host vs
   Jetson Nano) as independent tables. 10. Persist raw samples, not aggregates.

## Current evidence status

- e2e_latency.json (credit): pre/inf/e2e p50/p95 on Jetson Nano — preprocessing
  INCLUDED (stated). Power via tegrastats log in credit package (not re-run).
- work_times_b1.json (Jetson home dir, fetched 2026-11-23): raw per-iteration
  TensorRT trace, steady-state compute ≈1.0 ms — engine filename, batch,
  warmup and command UNKNOWN → NOT VERIFIED, raw evidence only.
- Historical 320x320 FP16 ≈61 QPS / 16.27 ms: search target only, remains in
  `historical_unverified` quarantine. Not in any headline table.
