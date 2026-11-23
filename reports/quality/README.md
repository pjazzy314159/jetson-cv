# Quality report â€” 2026-11-23 (branch `research/consolidation-20261123`)

## Command

`.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" --junitxml=reports/quality/junit.xml`

## Result

- **Result: 77 passed**, 0 failed, 0 errors. Unit: 40 (incl. statistics +
  generator goldens). Integration: 31 (replay 6, macrofix 8, no-GT 4,
  dashboard 9, CLI 4).
- Machine XML: `reports/quality/junit.xml`.

## Coverage by acceptance area

- Detection metrics (IoU, greedy matching, AP all-point, AP50:95): hand-tested golden values.
- Occupancy metrics (confusion, P/R/F1, Macro-F1): golden-tested; replay `summarize` cross-checked.
- Tracking: gated â€” no GT in repo; harness refuses (ValueError path covered for detection/occupancy analogues).
- Dwell: MAE/RMSE + censoring golden-tested; event-boundary decomposition documented as needing labels.
- Spot extraction: convex polygon IoU golden-tested; non-convex raises (NOT COMPARABLE).
- Benchmark stats: percentile + warmup-exclusion golden-tested.
- Dashboard: smoke-tested offline (all routes 200, NO_GT token, NOT VERIFIED quarantine, 404 on bad format).
- FR-06: automated â€” accuracy without ground truth raises; UI shows token.

## Skipped / blocked (honest, not silent)

- `jetson` marker: no tests collected (device audit done via SSH, no on-device pytest run in this pass).
- `infra` marker: no DB/service in project â€” nothing to test.
- Lint/typecheck: no ruff/mypy config in repo; skipped (not applicable).

## Git/staging hygiene (this pass)

- Staged only: `src/`, `dashboard/`, `tests/`, `experiments/`, `docs/research/`,
  `references/`, `AGENTS.md`, `CHANGELOG.md`, `README.md`, `requirements-dev.txt`,
  `pytest.ini`, `reports/quality/`. No datasets, weights, engines, venv, secrets.

