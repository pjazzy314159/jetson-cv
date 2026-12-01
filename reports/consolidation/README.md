# Consolidation scripts — repeatable workflow utilities

These scripts are part of the reproducible workflow (not one-off edits).
One-time migration/edit helpers were removed after use.

- `consistency_audit.py` — lightweight consistency gate (stale phrases,
  JUnit health, README/JUnit count agreement via live collection, v3
  headline values, manifest timestamps). Location-independent.
- `count_tests.py` — per-file test counts from JUnit XML (location-independent).
- `compute_rerun_metrics.py` — regenerates `metrics_full_test.v3.json`
  (corrected metrics + paired bootstrap) from the raw Nano dump.
- `gen_full_stats.py` — regenerates
  `experiments/statistics/full_test_policy_comparison.json`.
- `group_sensitivity.py` — regenerates
  `experiments/statistics/full_test_grouping_sensitivity.json`.
- `pilot_ci.py` — regenerates the pilot B0 bootstrap CI artifact.
- `sum_bench.py` — summarizes `bench_components.json` into the benchmark table.
- `forensic1.py`, `forensic2.py` — read-only forensic sweeps over the credit
  package (schema/count/hash evidence for the reconstruction report).
- `preflight.md`, `source_inventory.csv` — Phase 0 recovery baseline.

- Consolidated host runtime evidence: `runtime_host_validation.md` (Phases
  4.7B–4.8A); bounded device history is in
  `../device_audit/device_validation_history.md`. Original phase-specific
  Markdown records are combined into these documents to reduce navigation
  overhead while retaining their report sections and evidence details.
