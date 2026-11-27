# ROADMAP.md — research + implementation milestones

Single canonical plan. Historical thesis plans are superseded (see
`docs/history/`).

## Research track

- [x] Evidence recovery, provenance, corrected Macro-F1, paired bootstrap.
- [x] Full Nano rerun with per-observation dump + v3 metrics (2026-11-23).
- [x] Prior-art survey v1 (MetaPKLot, Kim 2025, adaptive edge inference).
- [ ] Primary-source spot-check of MetaPKLot tables before any benchmark claim.
- [x] B3 prior-art decision record (specified, decision REVISE, not implemented — see `docs/research/b3_proposal.md`).
- [ ] PLds access request for a future LODO fold (blocked, owner: dataset authors).
- [ ] Pre-specified non-inferiority margin before any confirmatory comparison.

## Implementation track

- [x] Offline replay (B0/B1/B2/P1), metrics, statistics, reaggregation CLI.
- [x] Flask workbench with honest evidence states + export.
- [x] Phase 4.1 frame-source contract + deterministic in-memory/video-file adapters
  (no CSI adapter yet; no camera opened).
- [x] Phase 4.1 versioned ROI schema v1 + validator (no real ROI polygons supplied;
  no masking or crop extraction).
- [x] Phase 4.1 explicit per-slot observation-cadence contract (frame-stride and
  time-interval modes; deployment cadence unset).
- [x] Phase 4.2 frozen B2 per-slot controller + 32x32 signal, golden-tested
  offline with an injected classifier (no model loading or live integration).
- [x] Phase 4.3 B2 hardening (immutable config, binary prediction validation) +
  SmallCNN adapter, tested offline on Windows with synthetic fixtures and fake
  torch/model doubles (Nano weight re-verification + on-device conformance
  BLOCKED — Jetson unreachable, NOT RUN).
- [x] Phase 4.3.1 hardened Nano conformance harness (strict validation, full
  field-by-field comparison, audit-control sequence, PASS/FAIL/NOT_RUN
  semantics) with host-side regression tests; Nano execution still BLOCKED /
  NOT RUN (no SSH attempted in this phase).
- [x] Phase 4.3.2 conformance diagnostic correctness (FAIL stays FAIL with zero
  compared, separated dataset/audit accounting, strict prediction types) with
  host-side regression tests; Nano execution still BLOCKED / NOT RUN.
- [x] Phase 4.3.3 conformance execution boundaries (full per-observation
  exception boundary, sequence abort with exact tail accounting, setup
  failures as NOT_RUN JSON) with host-side regression tests; Nano execution
  still BLOCKED / NOT RUN.
- [x] Phase 4.3.4 final error-report closure (non-fatal environment metadata,
  structured crop-read/controller-construction failures, JSON CLI argument
  errors) with host-side regression tests; Nano execution still BLOCKED /
  NOT RUN.
- [x] Phase 4.4B conformance protocol amendment (explicit pre-execution fix:
  first 2 sorted manifest keys with one wrapped sequence each replace the
  unselectable "2 nested segments under the first key" rule; `sequence_index`
  replaces `segment_index`) with host-side regression tests; superseded by the
  Phase 4.4C bounded execution (no run under 4.4B itself).
- [x] Phase 4.4C bounded Nano conformance (PASS 2026-11-25): exact revision
  78e3dfb provisioned via Git bundle to an isolated Nano directory; model/
  reference SHAs, frozen config, manifest, and 18/18 crops verified; harness
  run once (`--limit 9`): 18 dataset + 10 audit-control comparisons, all
  matched, exit 0. Evidence in `reports/device_audit/`. Bounded parity only.
- [x] Phase 4.5A CSI/GStreamer frame source (PASS 2026-11-25):
  `CsiCameraFrameSource` with explicit open/close, strict config, bounded
  appsink, lazy OpenCV, 31 host fake-capture tests; exact revision 0686f9d
  provisioned to an isolated Nano directory and a bounded 30-frame capture
  smoke test passed (IMX219, valid BGR frames, exact indices, monotonic
  timestamps, clean close). Evidence in `reports/device_audit/`. Capture
  smoke only.
- [ ] Live runtime frame acquisition + stable buffering — acquisition and
  bounded (capacity-1) handoff implemented and Nano-verified in Phase 4.7A
  (`AcquisitionWorker` + `LatestFrameMailbox`); the crop→cadence→B2→classifier
  →state→events chain is implemented and host-verified for image sequences
  (Phases 4.7B–4.7D). What remains pending is wiring that consumer chain to the
  live CSI acquisition path.
- [x] Phase 4.7A continuous CSI runtime + bounded frame handoff
  (`runtime/mailbox.py`, `runtime/live.py`, `tools/csi_live_smoke.py`):
  single-slot thread-safe handoff with overwrite accounting, single-use
  producer worker with honest stop-timeout reporting, structured telemetry
  from measured timestamps. 36 host tests at the time; Nano runs 301
  frames/0 overwrites and 302 frames/135 overwrites (capacity 1), clean
  shutdown. Acquisition only — no ROI, no B2/SmallCNN inference.
- [x] Phase 4.7B host image-sequence runtime (`runtime/image_replay.py`,
  `tools/image_replay.py`): ordered manifest → frame source → ROI validation →
  existing crop engine → `frame_stride` cadence → one B2 controller per slot →
  injected test double or verified SmallCNN → deterministic JSON report.
  26 host tests, two generation runs, plus a real-SmallCNN run on synthetic
  frames (no accuracy claim). Device verification NOT RUN — intentionally
  host-only. Also fixed the 4.7A mailbox lifecycle defect (mailbox closed on
  every termination path; predicate-loop `consume`).
- [x] Phase 4.7C per-slot state + structured events (`runtime/state.py`,
  `runtime/events.py`): initialized/changed/confirmed transitions from
  successful classifications only, schema-v1 events with deterministic
  `run_id`/`event_id` from content hashes, JSONL export, and replay
  `COMPLETE`/`PARTIAL`/`FAILED` status with distinct counters and exit codes
  (a corrupt frame mid-manifest now exits 1 instead of silently 0). Device
  verification NOT RUN (host-only). Superseded in format by 4.7D below.
- [x] Phase 4.7D replay provenance + event contract hardening
  (`runtime/events.py`, `runtime/image_replay.py`, `tools/image_replay.py`):
  classifier descriptor (kind + threshold / weight SHA + device, opaque when
  undescribable) now feeds run identity; portable `image_id`/`image_ref`
  references replace absolute paths; `classifier_invocations` counts real
  callable entries; `frames_failed` counts each frame at most once with
  `frames_not_attempted` making partial runs explicit; empty/invalid manifests
  and missing files exit 2; `validate_event`/`validate_event_sequence` check
  schema v1 explicitly. Host only; identical inputs in different directories
  give byte-identical reports and JSONL.
- [x] Phase 4.7E replay accounting + event identity invariants
  (`runtime/events.py`, `runtime/image_replay.py`, `tools/image_replay.py`):
  mutually exclusive frame dispositions (`attempted = processed + failed`,
  `expected = attempted + not_attempted`, `frames_decoded` diagnostic) with
  corrupt entries kept as stable failed-frame records; portable references
  enforced at every entry point (absolute inputs become ordinal+basename
  labels, non-portable explicit labels rejected); event validation now checks
  run-id/fingerprint agreement, recomputed event ids, image-id format,
  contiguous indices, frame monotonicity, one event per frame/slot and ROI
  slot order; classifier descriptors are validated against their kind and the
  actual object. Host only.
- [x] Phase 4.7F portable error boundaries + provenance completeness
  (`runtime/events.py`, `runtime/image_replay.py`): rejected labels, missing
  images and invalid entries report a frame index and sanitized reference only
  (hash-after-open ordering fixed); `sanitize_image_ref` rejects control
  characters on the raw value; a reproducible `actual_smallcnn` descriptor now
  requires the weight SHA **and** an explicit device, and
  `compute_run_identity` validates every descriptor; event `image_id` ordinals
  must match `frame_index`. Host only.
- [x] Phase 4.7G runtime classifier descriptor binding
  (`runtime/image_replay.py`, `runtime/smallcnn.py`, `tools/image_replay.py`):
  reproducibility is proven against the runtime object — exact
  `MeanIntensityTestClassifier` with matching threshold, or exact
  `SmallCNNClassifier` with verified `weight_sha256` and matching `device`.
  `SmallCNNClassifier` now retains the verified digest; descriptors are derived
  from the object, not from CLI arguments; unknown callables remain opaque.
  Host only.
- [ ] Real ROI annotation for the deployment camera + visual overlay review
  (schema, validator, crop geometry, and the Phase 4.6C local annotation tool
  exist; the camera is not mounted, so no real polygons are produced).
- [x] Phase 4.6C ROI annotation tool (`tools/roi_annotator/`): localhost Flask
  UI over one reference image — draw/edit/rename/delete polygons, overlay +
  backend bbox, crop preview via `cropping.py`, strict schema v1
  import/export. 35 backend tests; browser canvas not automated. No real
  coordinates, no camera, no accuracy claim.
- [x] Phase 4.6B ROI-to-crop geometry (`src/jetson_cv/runtime/cropping.py`):
  normalized polygon → axis-aligned bbox (half-open, round-half-up) →
  aspect-preserving max-side-150 BGR crop → unchanged 128×128 SmallCNN
  preprocessing; 39 host-side geometry tests. No real ROI coordinates, no
  camera, no accuracy claim (deployment view unverified).
- [ ] B2 live inference integration (first working live baseline).
- [ ] Per-slot state manager + periodic audit + structured event output.
- [ ] Performance/resource telemetry (telemetered, not estimated).
- [ ] B3 controller prototype (only after the B3 decision record + frozen eval protocol).
- [ ] Controlled B3 vs B0/B1/B2/P1 comparison on held-out data.
- [ ] Demo + reproducibility package.

## Blocked / future

- PKLot full recompute (images absent), power/energy (no instrumentation),
  multi-camera, LLM/host reasoning.

## Working agreements

- Parameters frozen on train/val; held-out test never used for tuning.
- Every milestone commits evidence + provenance, never just code.
- Dashboard and docs distinguish VERIFIED / MEASURED / HISTORICAL /
  SECONDARY_EXTRACTION_RECORDED / NOT_VERIFIED / BLOCKED / FUTURE_WORK.
