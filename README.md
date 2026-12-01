# Resource-Efficient Change-Triggered Parking-Slot Occupancy Monitoring on Constrained Edge Hardware

**Primary research contribution:** change-triggered temporal inference for
parking-slot occupancy monitoring on resource-constrained edge hardware,
evaluated on NVIDIA Jetson Nano A02.

**Research question:** what accuracy–classifier-invocation trade-off does a
per-space change-triggered policy with periodic audit achieve relative to
always-on classification on the CNRPark-EXT full-test set when executed on
NVIDIA Jetson Nano A02?

No accuracy preservation, equivalence or non-inferiority is claimed: the
B2−B0 confidence interval includes zero, which is descriptive only. There is
no pre-specified non-inferiority margin.

## Verified evidence (source of truth: committed artifacts)

Full CNRPark-EXT test on Jetson Nano A02 — 18,982 observations, 960
parking-space sequences, 3 test dates, SmallCNN (`cls_full.pt`), 128×128
crops, frozen configuration. Per-observation records persisted in
`experiments/benchmarks/jetson/rerun_full_corrected.json`; aggregates in
`experiments/results/metrics_full_test.v3.json`.

| Policy | Macro-F1 | Invocations | Avoided |
|---|---|---:|---:|
| B0 always-on | 0.9861527515 | 18,982 / 18,982 | 0% |
| B1 fixed-period | 0.85920699 | 4,928 / 18,982 | 74.04% |
| B2 change-trigger + periodic audit | 0.9862123624 | 9,732 / 18,982 | 48.73% |
| P1 adaptive interval | 0.98443535 | 9,715 / 18,982 | 48.82% |

- B2−B0 macro-F1 difference: +0.00005961, paired 95% CI [−0.00086387, +0.00103577]
  (10,000 paired cluster-bootstrap resamples, seed 20261123, 960 space clusters;
  sensitivity over camera (n=9, exploratory) and camera-day (n=27) groupings agrees).
- Component latencies (MAXN, batch=1): change-detection signal p50 ≈ 0.0739 ms;
  classifier-only p50 ≈ 5.5741 ms. Latencies keep component scope: classifier QPS
  is not system FPS, and no energy saving is claimed (power not measured).
- Historical end-to-end p50 7.55 ms and the raw TensorRT trace remain historical,
  not verified measurements.

## What is implemented and evaluated (primary)

- Per-space change signal: 32×32 grayscale absolute difference.
- SmallCNN occupancy classifier with verified `cls_full.pt` weights.
- Policies B0, B1, B2, P1 with identical inputs (R1–R5 frozen rules).
- Full CNRPark-EXT test evaluation on Jetson Nano A02 (verified device identity:
  L4T R32.6.1, torch 1.10.0 CUDA, MAXN).
- Corrected per-observation labels, states and invocation flags.
- Paired cluster-bootstrap evaluation with verified sequence identities.
- Local reproducibility: `python -m jetson_cv.cli recompute` regenerates the v3
  metrics from the persisted dump within tolerance.

## Auxiliary, blocked and future work (not the verified experiment)

- YOLOv5n/YOLOv8n detection comparison: auxiliary only (ultralytics/torchvision
  absent on the Nano); not part of the verified primary experiment.
- Vehicle tracking: not implemented/evaluated with ground-truth track annotations.
- Dwell-time estimation: no verified implementation-level accuracy result.
- Parking-space extraction: no verified extraction accuracy result.
- MetaPKLot: related benchmark and contextual literature; extracted baselines are
  secondary extractions pending primary-source spot-check — never compared as
  same-device/same-protocol results.
- PKLot: historical transfer evidence only (occupied-F1 0.9345); not a verified
  full Macro-F1 result.
- PLds LODO: blocked by dataset access (request from original authors).
- Power/energy: not measured (no instrumentation); invocation reduction is not
  an energy claim.
- Live parking-monitoring deployment: not verified and not part of the accepted
  prototype scope. Current Phase 5.0 checkout passed a bounded CSI capture
  (10/10 valid frames, one open/close, clean shutdown); this validates camera
  acquisition only. The host-tested `LiveSession` composition has not been run
  with CSI on the Jetson. Gate D (on-device LiveSession with real ROI and
  classifier) is intentionally NOT RUN; there are no deployment ROI polygons,
  real-viewpoint accuracy results, FPS or energy claims.
- B3 risk-and-staleness scheduler: specified candidate only
  (`docs/research/research_context.md#b3-proposal`, decision REVISE); not implemented, not validated.
- LLM/host-side reasoning, multi-camera setup: future work.

The original broad proposal (YOLO-first pipeline, tracking, dwell-time, LODO
plans) is preserved verbatim as a historical record in
`docs/history/superseded_thesis_proposal_2026-11-23.md` and is superseded by
this scope.

## Quick start (Windows, no Jetson or dataset required)

```text
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra"
.venv\Scripts\python.exe -m jetson_cv.cli recompute --help
.venv\Scripts\python.exe dashboard/app.py
```

Then open `http://127.0.0.1:5000`. The dashboard reads stored run records only;
missing evidence renders as NOT MEASURED / NOT AVAILABLE / NOT VERIFIED, never
as zero. Synthetic fixtures are labelled and excluded from headlines.

## Repository map

- `src/jetson_cv/` — evaluation toolkit (metrics, paired bootstrap, replay,
  ablation runner, CLI). Pure Python; Jetson-only deps never imported at load.
  `src/jetson_cv/runtime/` holds the frame-source contract, in-memory and
  video-file adapters, the CSI/GStreamer adapter (`CsiCameraFrameSource`;
  bounded Nano capture smoke-tested in Phase 4.5A), ROI schema and validator,
  observation cadence, the B2 per-slot controller + SmallCNN adapter
  (offline-tested; B2 live integration not implemented), the shared
  per-frame core (`FrameProcessor`, Phase 4.8A), and the host-testable
  live-frame consumer (`LiveFrameConsumer` wiring mailbox to processor on
  synthetic frames, Phase 4.8B; no camera, no Jetson run).
- `dashboard/app.py` — Flask workbench (overview, metrics, benchmark,
  literature, novelty, data quality, CSV/JSON/Markdown export).
- `experiments/results/` — result artifacts (v1 credit copies, v2 relabelled,
  v3 verified Nano rerun) + `manifests/` (runs, provenance, sequence keys).
- `experiments/statistics/` — paired bootstrap CIs (pilot, full test, grouping
  sensitivity).
- `experiments/benchmarks/jetson/` — raw per-observation rerun dump + component
  latency samples from the Nano.
- `docs/research/` — research context, data/evaluation protocol, runtime
  architecture, and runtime contracts.
- `docs/operations/jetson_prototype_acceptance.md` — current device acceptance,
  operating boundaries, and explicit prototype limitations.
- `docs/history/` — superseded proposal (historical, not current scope).
- `reports/consolidation/runtime_host_validation.md` — consolidated Phases
  4.7B–4.8A host evidence; `reports/device_audit/device_validation_history.md`
  — historical bounded Jetson device checks; `reports/quality/` — host quality.
- `D:\research-data`, `D:\credit_submission` — read-only source archives.

See the [project charter](PROJECT.md), [roadmap](ROADMAP.md), and
[repository conventions](AGENTS.md). Start with the [documentation index](docs/README.md)
for the research and operating records. The [Jetson prototype acceptance guide]
summarizes the current device evidence and limits. The [host quality report]
records the latest test run.

[Jetson prototype acceptance guide]: docs/operations/jetson_prototype_acceptance.md
[host quality report]: reports/quality/README.md

## Status labels used in this repo

- VERIFIED / MEASURED / RECOMPUTED — backed by committed evidence.
- SECONDARY_EXTRACTION_RECORDED — transcribed from a primary source, spot-check pending.
- HISTORICAL — pre-existing logs with method gaps, kept separate from new measurements.
- NOT VERIFIED / NOT AVAILABLE / NOT MEASURED / BLOCKED / FUTURE_WORK — honest
  absence markers, never zero or an estimate.
