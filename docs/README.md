# Documentation index

Start with `README.md` (project scope and verified results), `PROJECT.md`
(charter and current status), and `ROADMAP.md` (milestones, blockers, next
steps). Contributor, environment, test, and Git rules live in `AGENTS.md`.

## Research (`docs/research/`)

- `runtime_architecture.md` — live-system target and per-component status.
- `runtime_contracts.md` — frame source, ROI, cadence, B2, SmallCNN, and
  live-acquisition contracts.
- `benchmark_protocols.md` — task separation, comparison rules, LODO
  protocol, occupancy replay rules, and the 10-step latency methodology.
- `experimental_protocol_v2.md`, `data_reconstruction_report.md`,
  `ablation_plan.md`, `literature_review.md`, `novelty_assessment.md`,
  `dataset_licenses.md`, `baseline_comparison.csv` — protocol, reconstruction
  and ablation evidence, literature and novelty analysis, per-dataset
  licensing and access limits, and the verified baseline table.
- `b3_proposal.md`, `live_b2_preflight.md`,
  `jetson_benchmark_report.md` — B3 proposal (REVISE), live-B2 preflight
  audit, and Jetson benchmark notes.

## Operations (`docs/operations/`)

- `jetson_environment.md` — verified Jetson Nano A02 execution environment,
  Windows host environment, auxiliary YOLO-track limits, and what is
  verified versus historical. Raw device capture in
  `docs/jetson-yolo-base.txt` (auxiliary environment only).

## Evidence (`reports/`)

- `reports/consolidation/` — phase reports (naming: `phase<NN><letter>_<topic>.md`).
- `reports/device_audit/` — bounded on-device runs plus `raw/` reference
  scripts and captures (hash-pinned; do not edit casually).
- `reports/quality/` — host-only quality report and canonical JUnit artifact.

## History (`docs/history/`)

Superseded proposals, preserved verbatim. Not current scope.
