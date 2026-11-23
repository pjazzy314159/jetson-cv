# Changelog

## Unreleased (branch `research/consolidation-20261123`)

- fix: true binary Macro-F1 in occupancy replay (2026-11-23 audit). The old
  `summarize()` returned the pooled occupied-class F1 under the name `macro_f1`.
  Corrected: occupied/free P/R/F1, true unweighted macro-F1, accuracy,
  confusion matrix, support; empty/invalid input refused. `precision/recall/f1`
  keys remain occupied-class (documented).
- Corrected artifacts `experiments/results/*.v2.json`: old numbers carried as
  occupied-F1 (unchanged); pilot B0 true macro 0.9833 / acc 0.9869 recomputed
  from per-observation labels; gated-policy macro/accuracy NOT VERIFIED.
- fix: latency stats materialize iterables once (generator-safe).
- Dashboard shows occupied/free/macro/accuracy + invocation, avoidance,
  missed/false-transition rates with definitions; history stays quarantined.
- test: now 57 tests (golden + macrofix regression + generator + dashboard smoke).
- docs: project recovery and preflight baseline (specs, inventory, device audit).
- feat: `src/jetson_cv` evaluation toolkit — confusion/occupancy, box+polygon
  geometry, detection AP, dwell errors, benchmark percentiles, run-record schema,
  vendored change-triggered replay harness (provenance-noted copy).
- test history: 41 golden + integration tests incl. FR-06 no-GT refusal and dashboard smoke (superseded by 57 above).
- feat: Flask research dashboard (`dashboard/app.py`) with honest
  NOT MEASURED / NOT AVAILABLE / NOT VERIFIED states + CSV/JSON/Markdown export.
- research: literature, benchmark-protocol, license, novelty and baseline records.
