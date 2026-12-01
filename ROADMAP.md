# ROADMAP.md — research + implementation milestones

Single canonical plan. Phase-level detail lives in `CHANGELOG.md` and the
evidence reports under `reports/consolidation/` and `reports/device_audit/`;
it is not duplicated here. Historical thesis plans are superseded (see
`docs/history/`).

## Completed milestones (verified)

- Evidence recovery, provenance, corrected Macro-F1, paired bootstrap (B2
  macro-F1 0.98621236 vs B0 0.98615275, descriptive only, no equivalence
  claim); full Nano rerun with per-observation dump + v3 metrics.
- Prior-art survey v1; B3 prior-art decision record (specified, REVISE, not
  implemented — see `docs/research/research_context.md#b3-proposal`).
- Offline replay (B0/B1/B2/P1), metrics, statistics, reaggregation CLI; Flask
  workbench with honest evidence states + export.
- Runtime foundation: frame-source contract + adapters, ROI schema v1,
  observation cadence, frozen B2 per-slot controller + SmallCNN adapter,
  ROI-to-bbox crop geometry, ROI annotation tool (reference image only).
- Device evidence (all bounded, single executions): Nano weight/decision
  conformance (Phase 4.4C, 18 + 10 comparisons matched), 30-frame CSI capture
  smoke test (Phase 4.5A, 30/30 valid frames), continuous acquisition +
  capacity-1 handoff (Phase 4.7A, 301/0 and 302/135 overwrite runs).
- Host-verified processing chain through Phase 4.8B: shared `FrameProcessor`
  core, classifier binding to the runtime object, portable provenance/event
  identity, and a host-tested mailbox-to-processor consumer loop on synthetic
  frames (no camera, no Jetson run).
- Phase 4.9 host integration of the CSI adapter with `LiveSession` using
  mocked OpenCV capture, plus a read-only preflight and future approval gates.

## Current blockers

- PLds dataset access (request from original authors) for any LODO fold.
- PKLot full recompute (images absent); MetaPKLot primary-source spot-check
  before any benchmark claim.
- No power/energy instrumentation (invocation reduction is not an energy claim).
- Deployment module, supported mode, viewpoint, and real ROI geometry require
  confirmation. End-to-end parking monitoring remains unverified.

## Next meaningful steps

1. Confirm the camera and software prerequisites, then seek approval for a
   bounded camera smoke test. The [Phase 5.0 readiness record](docs/operations/jetson_prototype_acceptance.md)
   records the outstanding local Jetson preflight and camera identity checks.
2. Validate real ROI geometry from an approved reference image and seek
   separate approval for a bounded on-device `LiveSession` baseline.
3. Performance/resource telemetry from real runs (measured, not estimated).
4. B3 controller prototype only after the B3 decision record + frozen protocol;
   then a controlled B3 vs B0/B1/B2/P1 comparison on held-out data.
5. Demo + reproducibility package.

## Blocked / future

- PKLot full recompute (images absent), power/energy (no instrumentation),
  multi-camera, LLM/host reasoning.

## Working agreements

- Parameters frozen on train/val; held-out test never used for tuning.
- Every milestone commits evidence + provenance, never just code.
- Dashboard and docs distinguish VERIFIED / MEASURED / HISTORICAL /
  SECONDARY_EXTRACTION_RECORDED / NOT_VERIFIED / BLOCKED / FUTURE_WORK.
