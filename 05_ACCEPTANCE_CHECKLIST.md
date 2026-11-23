# Acceptance Checklist

## Discovery and consolidation
- [ ] Exact workspace confirmed: `E:\LAB\jetson-cv`.
- [ ] Source roots inventoried read-only.
- [ ] Relevant files hashed and classified.
- [ ] Duplicates and ambiguous provenance recorded.
- [ ] No source files deleted or modified.
- [ ] Existing repository work preserved.
- [ ] Migration manifest maps each copied artifact to origin and hash.

## Device
- [ ] SSH configuration inspected safely.
- [ ] SSH tested non-interactively with timeout.
- [ ] Jetson hardware/software identity verified OR blocker documented.
- [ ] Runtime package versions verified OR unavailable recorded.
- [ ] Historical engine/benchmark provenance checked.
- [ ] No device configuration changed.

## Research
- [ ] MetaPKLot paper read and cited.
- [ ] Official dataset and challenge repositories inspected.
- [ ] Three tasks and metrics mapped separately.
- [ ] LODO protocol and folds verified.
- [ ] Per-dataset licensing documented.
- [ ] Paper baselines transcribed with table/section references.
- [ ] Hardware comparability labelled.
- [ ] Novelty claims mapped to prior art and evidence.

## Local application
- [ ] Windows install instructions tested.
- [ ] Single documented command starts local UI.
- [ ] UI works without Jetson and without dataset.
- [ ] Fixture results explicitly marked synthetic.
- [ ] Real results load from persisted run records.
- [ ] Accuracy unavailable when GT labels are absent.
- [ ] Per-task dashboard sections implemented.
- [ ] CSV/JSON/Markdown export works.

## Metrics and benchmarks
- [ ] Detection metrics hand-tested.
- [ ] Occupancy metrics hand-tested.
- [ ] Tracking metrics only enabled with valid GT.
- [ ] Dwell time only enabled with valid IDs/timestamps.
- [ ] Spot extraction metrics follow official geometry evaluation.
- [ ] Latency/throughput methodology documented.
- [ ] Windows and Jetson measurements separated.
- [ ] Historical unverified result not promoted as verified.

## Quality and delivery
- [ ] Unit tests pass.
- [ ] Integration/smoke tests pass or have explicit blockers.
- [ ] Lint/type/format checks run where applicable.
- [ ] No secret or prohibited binary staged.
- [ ] Git diff reviewed.
- [ ] Dedicated branch created.
- [ ] Changes committed and branch pushed.
- [ ] PR opened against `main`, not merged.
- [ ] Final report includes exact evidence paths, commands and caveats.
