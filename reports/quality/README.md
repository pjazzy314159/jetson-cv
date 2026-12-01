# Quality report — 2026-12-01

## Command

Run the supplemental host-only gate.

```powershell
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -m "not jetson and not infra" -k "not test_reference_architecture_structure_real_torch"
```

The canonical run used the same pytest selection. It collected test results
in memory and generated JUnit after pytest returned successfully. The
canonical XML uses the neutral hostname `windows-host`.

## Result

- **1010 collected, 1 deselected, 1009 passed, 0 failed, 0 errors, 0 skipped.**
- The sole deselection is `test_reference_architecture_structure_real_torch`.
  Windows Application Control blocks `.venv\Lib\site-packages\torch\lib\shm.dll`.
- Unit: 860 (benchmark_generators 4, cadence 33, classifier_binding 29, conformance_helpers 92, controller 31, cropping 65, csi_device_preflight 7, csi_frame_source 36, event_schema 36, frame_processor 8, frame_source 30, geometry 8, hardening 28, image_replay 26, live_consumer 30, live_mailbox 16, live_worker 29, metrics_detection 6, metrics_dwell_benchmark 7, metrics_occupancy 5, portable_errors 52, replay_events 22, replay_provenance 25, roi_geometry 10, roi_schema 51, run_schema 5, runtime_invariants 69, runtime_syntax_compat 9, signal 12, slot_state 28, smallcnn_adapter 28, statistics 9, video_frame_source 14). Integration: 149 (cli 18, consistency 5, dashboard_data 4, dashboard_smoke 6, live_session 41, no_gt_no_accuracy 4, replay 6, replay_macrofix 8, roi_annotator 51, runtime_foundation 3, runtime_integration 2, smallcnn_runtime_integration 1).
- [Canonical JUnit](junit.xml) contains the completed host-only run.
  The original Phase 4.8A JUnit with 927 tests is available in Git at
  commit `5eec895473bfc161b7575aaad6daef6a4673cfc8` under the same path.
- Device verification remains **NOT RUN — intentionally host-only**.

## Coverage by acceptance area

- Phase 5.0: five CSI startup cleanup regressions, including session teardown reporting.
- Phase 4.9: 10 fake-capture LiveSession cases and 7 mocked CSI preflight cases.
  See the [CSI device acceptance protocol](../../docs/operations/jetson_prototype_acceptance.md).
- Detection metrics (IoU, greedy matching, AP all-point, AP50:95): hand-tested golden values.
- Occupancy metrics (confusion, P/R/F1, Macro-F1): golden-tested; replay `summarize` cross-checked.
- Tracking: gated — no GT in repo; harness refuses (ValueError path covered for detection/occupancy analogues).
- Dwell: MAE/RMSE + censoring golden-tested; event-boundary decomposition documented as needing labels.
- Spot extraction: convex polygon IoU golden-tested; non-convex raises (NOT COMPARABLE).
- Benchmark stats: percentile + warmup-exclusion golden-tested.
- Dashboard: smoke-tested offline (all routes 200, NO_GT token, NOT VERIFIED quarantine, 404 on bad format).
- FR-06: automated — accuracy without ground truth raises; UI shows token.
- Runtime foundation (Phase 4.1): frame order/EOF/failed reads/resource cleanup/BGR validation, mocked video capture, ROI schema + polygon geometry, cadence validation/sampling, Python 3.6 static syntax/import check. Synthetic fixtures only; no camera. See `docs/research/runtime_contracts.md`.
- B2 per-slot controller (Phase 4.2): frozen 32x32 signal, exact `d > 12.0` / audit-8 scheduling, last-classified comparison, slot isolation, transactional classifier failure, invalid-input rejection, deterministic golden sequences. Injected synthetic classifier only; no model or live inference.
- B2 hardening + SmallCNN adapter (Phase 4.3, offline only): immutable config, binary prediction validation, exact reference SmallCNN + 128x128 preprocessing, hash-verified loader, CUDA/CPU device handling. Windows synthetic + fake-torch/model tests only. Nano weight re-verification + on-device conformance completed in Phase 4.4C (bounded PASS, see below).
- Conformance harness hardening (Phase 4.3.1): strict prerequisite/selection validation, full field-by-field dataset comparison, deterministic audit-control sequence, PASS/FAIL/NOT_RUN semantics. Host-side synthetic helper tests; Nano execution in Phase 4.4C (bounded PASS, see below).
- Conformance diagnostic correctness (Phase 4.3.2, NOT RUN): FAIL stays FAIL with zero compared, separated dataset/audit accounting, strict prediction types. Host-side synthetic regression tests only; no Nano execution.
- Conformance execution boundaries (Phase 4.3.3, NOT RUN): full per-observation exception boundary, sequence abort with exact tail accounting, setup failures as NOT_RUN JSON. Host-side synthetic regression tests only; no Nano execution.
- Final error-report closure (Phase 4.3.4, NOT RUN): non-fatal environment metadata, structured crop-read/controller-construction failures, JSON CLI argument errors. Host-side synthetic regression tests only; no Nano execution.
- Protocol amendment (Phase 4.4B, NOT RUN): explicit pre-execution fix replacing the unselectable "2 nested segments under the first key" rule with first-2-sorted-keys/one-wrapped-sequence-each (`sequence_index` replaces `segment_index`), after read-only device forensics (960 keys / 18,982 obs). Host-side synthetic regression tests only; no Nano execution under either rule.
- Bounded Nano conformance (Phase 4.4C, PASS 2026-11-25): exact revision 78e3dfb provisioned via Git bundle to an isolated Nano directory; model/reference SHAs, frozen config, manifest, 18/18 crops verified; harness run once (`--limit 9`): 18 dataset + 10 audit-control comparisons, all matched, exit 0, empty stderr. Evidence: `reports/device_audit/device_validation_history.md#phase44c-preflight` + `phase44c_conformance.json`. Bounded parity only; no accuracy/FPS/power claim.
- CSI frame source + bounded capture (Phase 4.5A, PASS 2026-11-25): `CsiCameraFrameSource` with explicit open/close, strict config, bounded appsink, lazy OpenCV; 31 host fake-capture tests; exact revision 0686f9d provisioned to an isolated Nano directory and a bounded 30-frame capture smoke test passed (IMX219, valid frames, exact indices, clean close). Evidence: `reports/device_audit/device_validation_history.md#phase45a-csi-smoke` + `phase45a_csi_smoke.json`. Capture smoke only.

## Skipped / blocked (honest, not silent)

- `jetson` marker: no tests collected (no on-device pytest run in this pass; bounded Nano conformance established via the standalone harness run in Phase 4.4C, not via pytest).
- `infra` marker: no DB/service in project — nothing to test.
- CSI/live camera: bounded 30-frame capture smoke test passed on the Nano in Phase 4.5A (IMX219); no continuous streaming, FPS, power, ROI, or live-inference validation in this phase; otherwise deterministic offline runtime tests.
- Lint/typecheck: no ruff/mypy config in repo; skipped (not applicable).
