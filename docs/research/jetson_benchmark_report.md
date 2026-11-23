# Jetson benchmark report (measured 2026-11-23, jetson-ts, MAXN)

## Device state (read-only preflight)

- Jetson Nano A02, L4T R32.6.1, Ubuntu 18.04, Python 3.6.9, torch 1.10.0 (CUDA),
  cv2 4.1.1, TRT 8.0.1.6. Power mode MAXN. Temp 46.5 C pre-run, 45.5 C post-run.
- Idle load 0.02 at start; no installs, no config changes, no reboots.
- Model `cls_full.pt` SHA-256 `427ddc08…1dc` (matches rerun provenance).

## What was measured (component benchmarks, batch=1, 128x128)

Raw samples: `experiments/benchmarks/jetson/bench_components.json`
(runner `reports/device_audit/raw/bench_components.py`).

| Component | n (warmup excl.) | median | p90 | p95 | mean +/- std |
|---|---|---|---|---|---|
| Change-signal diff (32x32 gray, CPU) | 1949 (50) | 0.0739 ms | 0.0756 ms | 0.0768 ms | 0.0747 +/- 0.0041 |
| Classifier-only (SmallCNN CUDA) | 480 (20) | 5.5741 ms | 10.6986 ms | 10.8647 ms | 6.4187 +/- 1.9211 |

## Full-policy evidence (same device, same day)

- Per-observation rerun dump (18,982 obs x 4 policies, frozen config):
  `experiments/benchmarks/jetson/rerun_full_corrected.json` (843 KB).
- Corrected aggregates: `experiments/results/metrics_full_test.v3.json`.
- B2 vs B0: macro-F1 diff +0.00006, 95% CI [-0.00086, +0.00104] — no
  significant difference at 48.7% fewer invocations (B2 9,732 vs B0 18,982).
- P1 vs B0: macro diff -0.0017 [-0.00338, -0.00018] — tiny significant dip.
- B1 vs B0: macro diff -0.127 — fixed-period sampling clearly worse.

## Honest scope labels

- `component`: signal-only and classifier-only rows above.
- `end-to-end`: e2e per-spot p50 7.55 ms is HISTORICAL (credit log, method gaps).
- Compute-time saving from avoided 5.6 ms inferences vs 0.07 ms checks is
  quantified; ENERGY saving is NOT claimed (no power instrumentation; the
  historical tegrastats log was not re-measured in this pass).
- Classifier QPS (~179 from median) is NOT system FPS.
- TensorRT engine rows (`work_opt_*`, ~1 ms trace) remain NOT VERIFIED.

## Grouping sensitivity (accuracy CIs, same rerun)

Primary: parking-space sequence (n=960). B2-B0 macro-F1 diff +0.00006,
95% CI [-0.00086, +0.00104] (includes 0; descriptive only).

Sensitivity: camera-level (n=9, EXPLORATORY - too few groups for
inference) CI [-0.00058, +0.00078]; camera-day (n=27) CI [-0.00056,
+0.00073]. Both include 0, consistent with the primary result.
960 spaces are NOT claimed as 960 independent environments.
Source: `experiments/statistics/full_test_grouping_sensitivity.json`.
