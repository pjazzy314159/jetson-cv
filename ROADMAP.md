# ROADMAP — prototype closure and thesis delivery

Phase-level implementation details are recorded in `CHANGELOG.md`. Supporting
research, evaluation and validation evidence is indexed in [docs/README.md](docs/README.md).

## Completed

- Reproducible offline CNRPark-EXT experiment with B0/B1/B2/P1 policies,
  corrected Macro-F1, paired cluster bootstrap, per-observation records and
  provenance.
- Flask research workbench, run manifests, metrics, export and host-side tests.
- Runtime foundation: frame-source adapters, ROI schema and crop geometry,
  cadence sampler, B2 per-slot controller, SmallCNN adapter, state/events,
  acquisition worker, capacity-one mailbox, FrameProcessor, LiveFrameConsumer
  and LiveSession composition.
- Host-side runtime integration through Phase 4.9 using synthetic frames and
  fake capture/source objects. This verifies software composition and
  lifecycle, not real-scene parking accuracy or device LiveSession behavior.
- Historical bounded Jetson checks: Nano classifier conformance (Phase 4.4C),
  CSI capture (Phase 4.5A), and continuous acquisition/mailbox handoff
  (Phase 4.7A). See [device validation history](reports/device_audit/device_validation_history.md).
- Current Phase 5.0 device readiness: Gate A hardware identity, Gate B
  software readiness, static import/pipeline checks, and Gate C bounded CSI
  capture all PASS. Gate C returned 10/10 valid frames with one open, one
  close/release, and confirmed shutdown. See
  [Jetson prototype acceptance](docs/operations/jetson_prototype_acceptance.md).

## Prototype scope and limitations

This is a research prototype, not a production parking-management system.
The following are intentionally not acceptance gates for this delivery:

- Gate D: on-device LiveSession integration with a deployment ROI and
  classifier — NOT RUN by scope decision, not failed.
- Camera-specific parking-space polygons and viewpoint calibration.
- Full-scene occupancy accuracy, vehicle tracking accuracy, or dwell-time
  accuracy.
- Sustained live FPS, end-to-end live latency, thermal/power/energy results,
  multi-camera operation, and production persistence.

The research and component results remain useful, but they must not be
presented as proof of end-to-end live monitoring. The thesis should make this
boundary explicit in its methodology and limitations.

## Remaining thesis and repository work

1. Prepare a repeatable prototype demonstration using the existing host-tested
   image-sequence path and clearly labelled synthetic/fixture inputs.
2. Finalize the results and discussion chapters around the measured
   CNRPark-EXT experiment, paired uncertainty, classifier-invocation reduction,
   and component-level Jetson measurements.
3. Include the Gate C hardware evidence and the Gate D scope limitation in
   the methodology/limitations section.
4. Verify documentation links, consistency checks, and host regression tests
   before the final thesis/repository handoff.
5. Consider B3 scheduling, additional datasets, real ROI calibration, or
   on-device LiveSession testing only as separately scoped future work if
   access and permission become available.

## Research blockers (not prototype-release blockers)

- PLds dataset access remains dependent on the original authors.
- PKLot full recomputation remains blocked by unavailable images.
- MetaPKLot numeric baselines still require primary-source spot-checking before
  direct benchmark claims.
- Power/energy measurements require suitable instrumentation.
- B3 remains a specified candidate (decision REVISE), not an implemented or
  validated result.

## Working agreements

- Keep train/validation decisions separate from held-out test data.
- Every reported result must trace to a committed artifact and provenance.
- Distinguish VERIFIED, MEASURED, HISTORICAL, SYNTHETIC, NOT VERIFIED,
  BLOCKED and FUTURE WORK; never turn missing evidence into zero.
