# PROJECT.md — canonical project charter

## Purpose

Research and implement a resource-aware parking-slot occupancy monitoring
system for constrained edge hardware, using NVIDIA Jetson Nano A02 as the
target platform.

## Target hardware and constraints

- NVIDIA Jetson Nano A02, 4 GB shared RAM, Maxwell GPU, ~5–10 W envelope,
  Ubuntu 18.04 / L4T R32.6.1 software stack (verified live 2026-11-23).
- Torch 1.10.0 CUDA available; torchvision/ultralytics absent; TensorRT 8.0.1
  present. Jetson-only dependencies never enter the Windows dev environment.

## Current implementation status

Implemented and verified (committed evidence):
- Offline replay harness for B0/B1/B2/P1 with corrected binary Macro-F1,
  paired cluster bootstrap, reaggregation CLI, Flask workbench.
- Full CNRPark-EXT test on the Nano: 18,982 obs, 960 space sequences,
  per-observation dump + provenance + v3 metrics.
- Component latency evidence (trigger 0.074 ms p50, classifier 5.57 ms p50).

Partially implemented: dashboard, run manifests, statistics artifacts, offline
runtime foundation (frame source, ROI schema, ROI-to-bbox crop geometry,
cadence, B2 controller, SmallCNN adapter, CSI camera adapter, continuous
acquisition worker + capacity-1 latest-frame mailbox). Nano
conformance for the adapter PASSED its bounded single-sample
check (Phase 4.4C, 2026-11-25: 18 dataset + 10 audit-control comparisons, all
matched; see `reports/device_audit/device_validation_history.md#phase44c-preflight`). Bounded Nano CSI
capture smoke test PASSED (Phase 4.5A, 2026-11-25: 30/30 valid frames;
see `reports/device_audit/device_validation_history.md#phase45a-csi-smoke`). Continuous acquisition with
bounded handoff PASSED on the Nano (Phase 4.7A, 2026-11-26: 301 frames with 0
overwrites, then 302 frames with 135 overwrites under a slow consumer;
see `reports/device_audit/device_validation_history.md#phase47a-live-buffer`). Camera-independent
ROI-to-bbox crop geometry exists (Phase 4.6B, `cropping.py`), reconstructed
from the CNR-EXT patch inventory and host-tested only.
Camera-specific ROI coordinates and the deployment viewpoint remain pending.
The crop → cadence → B2 →
classifier → per-slot state → structured events chain is implemented and
host-verified on ordered still images (Phases 4.7B–4.8A, with shared core and
classifier binding), plus a host-tested mailbox-to-processor consumer loop on
synthetic frames (Phase 4.8B; no camera, no Jetson run) composed into a
host-tested live session with coordinated start/stop/shutdown lifecycle
(Phase 4.8C; still host-only, fake sources only). The session verifies
bounded retention and sink configuration on prebuilt processors and requires
supplied workers to use the exact session source and mailbox. It reports
`events_delivered=None` for caller-owned processor sinks and records
`shutdown_ok` independently of processing status. The runtime has portable report
references, deterministic run/event identity, and reproducibility bound to the
actual classifier object (exact adapter type, verified weight SHA, matching
device). Phase 4.9 verifies the CSI adapter through this chain with mocked
capture. It also prepares the read-only preflight and approval gates. Device
verification **NOT RUN — intentionally host-only**.
See the [CSI device acceptance protocol](docs/operations/jetson_prototype_acceptance.md).
Phase 5.0 verified startup cleanup on the host. The Jetson is unavailable
in the current execution context, and camera identity remains unconfirmed.
See the [Phase 5.0 readiness record](docs/operations/jetson_prototype_acceptance.md).
The device B2 live baseline and B3 controller prototype remain future work.
Blocked: PLds LODO, PKLot full recompute, power measurement. Nano SSH over
Tailscale verified working 2026-11-25.

## Verified evidence (summary)

- B2 macro-F1 0.98621236 = B0 0.98615275 (paired diff +0.00005961,
  95% CI [−0.00086387, +0.00103577], descriptive only); B2 avoids 48.73% of
  classifier invocations; P1 0.98443535; B1 0.85920699.
- Sources of truth: `experiments/benchmarks/jetson/rerun_full_corrected.json`,
  `experiments/results/metrics_full_test.v3.json`,
  `experiments/manifests/rerun_provenance.json`,
  `experiments/statistics/full_test_policy_comparison.json`.

## Intended runtime architecture

Camera/video input → ROI configuration → per-space change signal → inference
scheduling controller → occupancy classifier → per-space state manager →
periodic verification → structured event log + telemetry → local monitoring UI.
Details and per-component status: `docs/research/runtime_architecture.md`.
The verified B2 policy is the live baseline; no B3 runtime exists yet.

## Research hypotheses

- H1: A per-space change trigger with periodic audit matches always-on
  classification accuracy while substantially reducing classifier invocations
  on the Nano (supported descriptively by the v3 rerun; no equivalence claim).
- H2: A risk- and staleness-aware scheduler (B3) can beat B2's
  accuracy/invocation trade-off under a global compute budget (open; specified
  in `docs/research/research_context.md#b3-proposal`, not implemented, not validated).

## Candidate differentiator

Reproducible edge-systems implementation and empirical evaluation on the Nano
(per-space scheduling, provenance-bound replay, paired uncertainty), not a new
general trigger algorithm: periodic + change-event gating with verification
and stabilization is prior art (Kim et al., Sensors 2025, verified from the
primary source). See `docs/research/research_context.md#novelty-assessment`.

## Explicit non-goals

- No new general event-triggered parking algorithm claim.
- No energy-saving claim without power instrumentation.
- No live-product or end-to-end deployment claims from offline replay.
- No equivalence/non-inferiority claim without a pre-specified margin.
- No YOLO comparison, tracking, dwell-time, spot-extraction, or LLM/host
  reasoning as verified results.

## Acceptance criteria

- Every reported number traces to a committed artifact with provenance.
- Missing evidence is labelled (NOT VERIFIED / BLOCKED / FUTURE_WORK), never zero.
- New policies are evaluated on held-out data with frozen parameters and
  paired uncertainty; ablations separate trigger, audit, hysteresis effects.
- Full supplemental host-only gate green: 1009 passed, 1 deselected
  (`test_reference_architecture_structure_real_torch`, Windows Application
  Control blocks `torch/lib/shm.dll`), 0 failed/errors/skipped (Phase 5.0),
  consistency audit clean.

## Current limitations

- Single dataset family (CNRPark-EXT) for verified metrics; PKLot historical
  occupied-F1 only; PLds blocked.
- Gated replay is offline. CSI capture adapter: bounded 30-frame smoke test
  passed (Phase 4.5A). Continuous acquisition + capacity-1 frame handoff:
  Nano-verified (Phase 4.7A). ROI-to-bbox crop geometry: implemented and
  host-tested (Phase 4.6B). Full crop→cadence→B2→classifier chain: host-only
  image-sequence verification on synthetic fixtures (Phases 4.7B–4.8A; no real
  full-scene sequence, no ground truth); mailbox-to-processor consumer loop:
  host-tested on synthetic frames (Phase 4.8B; no camera, no Jetson run).
  The CSI adapter and LiveSession composition are host-tested with mocked
  capture. Camera-specific ROI annotation and end-to-end parking monitoring
  remain unverified.
- One Nano unit, MAXN mode only; no thermal/power envelope characterization.
- Kim et al. 2025: PRIMARY_SOURCE_VERIFIED (full text read via PMC11991425).
- MetaPKLot numerical baselines: SECONDARY_EXTRACTION_RECORDED; primary spot-check still required before external publication or benchmark claims.
