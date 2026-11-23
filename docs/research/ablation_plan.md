# Ablation plan (reproducible; runner: `src/jetson_cv/replay/ablate.py`)

## Primary ablation table

| Experiment | Configuration | Status |
|---|---|---|
| Baseline | B0 always-on | runnable (needs obs source) |
| Fixed sampling | B1 period {2, 4, 8} | runnable |
| Trigger only (no audit) | B2 `thr` 12, `audit`=1e9 | runnable |
| Trigger + audit | B2 `thr` 12, `audit` 8 | runnable |
| Audit sensitivity | B2 `audit` in {2, 4, 8, 16} | runnable; historical val-grid + T2a/T2b points exist |
| Threshold sensitivity | B2 `thr` in {8, 12, 16} (+P1 hi/lo) | runnable; historical T2a/T2b points exist |
| Adaptive interval | P1 default vs tight (`audit_min` 2â†’4, `ns` 1â†’2) | runnable |
| Hysteresis on/off | P1 (stabilization) vs B2 (single threshold) same audit | runnable |

## What the runner saves per config

Config, policy, code commit SHA, dataset-manifest ref, model id, raw
per-observation decisions (+SHA-256), aggregated corrected metrics.
Command: `python -m jetson_cv.cli ablate --synthetic --outdir <dir>`
(synthetic fixtures labelled; real crops needed for evidence runs).

## Energy-vs-invocation rule

A 50% invocation cut is NOT a 50% energy saving: the change detector
(32Ã—32 grayscale diff per space per observation) and periodic audit cost must
be measured separately. Claim energy only from `nano_power.py`/tegrastats
instrumentation, never from invocation counts.

## Current evidence (historical, tuning split)

Val grids (`grid_full_val.json` 24 configs, `grid_pklot_val.json` 24) hold
occupied-F1 + avoided per config â€” exact from records, tuning split only,
true macro NOT VERIFIED. T2a/T2b frozen configs (thr 16/audit 16) are the
high-threshold operating points. Test-split ablations require image reruns
(full CNR-EXT frozen-config comparison COMPLETED 2026-11-23 via Nano rerun: B0/B1/B2/P1 measured, not tuned. Threshold/audit sensitivity on the held-out test NOT performed - would be tuning on test; val-grid/T2 points remain the tuning-split evidence. PKLot BLOCKED).

