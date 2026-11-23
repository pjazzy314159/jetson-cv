# Quality report — 2026-11-23 (branch `research/consolidation-20261123`)

## Command

`.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" --junitxml=reports/quality/junit.xml`

## Result

- **Result: 84 passed**, 0 failed, 0 errors. Unit: 44 (benchmark_generators 4, geometry 8, metrics_detection 6, metrics_dwell_benchmark 7, metrics_occupancy 5, run_schema 5, statistics 9). Integration: 40 (cli 10, consistency 2, dashboard_data 4, dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8). Total 84. Counts verified programmatically from junit.xml testcase classnames (see reports/consolidation/count_tests.py).
- Machine XML: `reports/quality/junit.xml`.

## Coverage by acceptance area

- Detection metrics (IoU, greedy matching, AP all-point, AP50:95): hand-tested golden values.
- Occupancy metrics (confusion, P/R/F1, Macro-F1): golden-tested; replay `summarize` cross-checked.
- Tracking: gated — no GT in repo; harness refuses (ValueError path covered for detection/occupancy analogues).
- Dwell: MAE/RMSE + censoring golden-tested; event-boundary decomposition documented as needing labels.
- Spot extraction: convex polygon IoU golden-tested; non-convex raises (NOT COMPARABLE).
- Benchmark stats: percentile + warmup-exclusion golden-tested.
- Dashboard: smoke-tested offline (all routes 200, NO_GT token, NOT VERIFIED quarantine, 404 on bad format).
- FR-06: automated — accuracy without ground truth raises; UI shows token.

## Skipped / blocked (honest, not silent)

- `jetson` marker: no tests collected (device audit done via SSH, no on-device pytest run in this pass).
- `infra` marker: no DB/service in project — nothing to test.
- Lint/typecheck: no ruff/mypy config in repo; skipped (not applicable).

## Git/staging hygiene (this pass)

- Staged only: `src/`, `dashboard/`, `tests/`, `experiments/`, `docs/research/`,
  `references/`, `AGENTS.md`, `CHANGELOG.md`, `README.md`, `requirements-dev.txt`,
  `pytest.ini`, `reports/quality/`. No datasets, weights, engines, venv, secrets.

