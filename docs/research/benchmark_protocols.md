# Benchmark protocols (pinned for this workbench)

## Occupancy replay (from credit package, frozen rules R1-R5)

Pre-filtered eligible observations, day-separated splits, identical initial
states and classifier outputs across policies. Trigger decisions label-blind
(images only). Report per policy: n, invocations, avoided_frac, precision,
recall, F1 (= Macro-F1 for the binary task), state_flips,
false_transition_rate, retained_wrong_rate, labelled_transitions, missed_rate.

## Latency methodology (10-step, see 03_RESEARCH_AND_METRICS_SPEC.md)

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
