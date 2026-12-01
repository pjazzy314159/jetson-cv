# Data, experimental protocol, and evaluation

This document consolidates the data reconstruction report, dataset licensing notes, frozen experimental protocol, benchmark methodology, and measured Jetson benchmark summary. The source sections are preserved below with their original wording and tables.

## Contents
- [Data reconstruction](#data-reconstruction)
- [Dataset licenses](#dataset-licenses)
- [Experimental protocol v2](#experimental-protocol-v2)
- [Benchmark protocols](#benchmark-protocols)
- [Jetson benchmark report](#jetson-benchmark-report)

---

<a id="data-reconstruction"></a>
## Data reconstruction report (Phase 2 forensics, 2026-11-23)

_Source: `docs/research/data_reconstruction_report.md` (consolidated verbatim; original section order preserved)._ 

Scope: every per-observation source in the credit package + live Jetson artifacts.
Method: streaming parsers, SHA-256, schema sampling. Originals untouched.

## Source table

| Experiment | Predictions | Ground truth | Timestamps | Sequence IDs | Exact recomputation |
|---|---|---|---|---|---|
| CNR-EXT pilot (1906 obs, 2016-01-18, 2 cams) | YES `preds_laptop.jsonl` + `preds_nano.jsonl` (1906 lines each) | YES, per-obs `label` from dataset `LABELS/all.txt` (independent author labels) | YES `ts` ISO | YES `(cam, slot)` | YES — pilot B0 done: macro 0.9832576, acc 0.9868835, occ-F1 0.9910491 |
| CNR-EXT full test (18,982 obs, 960 spaces) | laptop/nano per-obs preds NOT in package | labels NOT in decisions files | NO in decisions | sequences ordered, keys NOT stored | Gated macro NOT VERIFIED from archives; rerun path EXISTS (see below) |
| PKLot T1/T2a/T2b transfer | NO per-obs records | NO | NO | NO | NOT VERIFIED; images + labels absent |
| Val grids (24 + 24 + 18 configs) | aggregates only | aggregates only | NO | NO | Occupied-F1 + avoided curves exact from records; macro NOT VERIFIED |
| Nano parity (`nano_replay_full*.json`) | aggregates only | aggregates only | NO | NO | Same status as laptop full test |

## Detailed findings

- `preds_*.jsonl` schema: `{cam, slot, ts, label, pred, ms}`. Labels are
  dataset ground truth (author patch labels), NOT inferred from predictions.
  Laptop vs Nano preds share ordering (row 0 identical keys). First-row ms
  (laptop 262 ms, nano 13141 ms) includes model/session warmup — not steady state.
- `decisions_*.json` schema: `{policy: [960 spaces × ~20 [state, invoked]]}`.
  Format proven as [state, invoked]: B0 all-invoked with varying states;
  B1 invoked pattern matches period 4; gated states change only at invoked
  positions. Labels are absent — the blocker for exact gated recompute.
- `subset.json` (credit, 489 KB) and Jetson `subset.json`: `{val_day, test_day,
  val, test}` with per-(cam, slot) `(ts, label, relpath)` lists — manifests
  with labels + paths, but image bytes live outside the package (4.9 GB).
- Frozen configs differ meaningfully: T2a/T2b use `thr 16 / audit 16`
  (vs 12/8) — historical threshold/audit sensitivity points, already on the
  tuning split, usable as ablation evidence with correct occupied-F1 labels.
- Train/val/test separation: `replay_full.py` builds day-separated splits;
  val grid (n=12,516) tuned thresholds, test frozen (`frozen_full.json`).
  Parameter selection preceded held-out evaluation — protocol sound, but the
  val/test manifests (`subset.json` 1906+1906 vs full 18,982) cover different
  camera subsets; join ONLY on stable `(date, cam, slot, ts)` keys, never row order.
- Laptop↔Nano parity (`compare_decisions.py` logic re-run): identical-segment
  obs share B0 99.57%, B1 99.89%, B2 58.57%, P1 68.53%. Gated paths diverge
  because Nano engine vs laptop torch disagree on some crops — aggregates stay
  close but per-observation paths differ. Nano metrics must be reported from
  Nano decisions, never assumed from laptop runs.
- Jetson `spot/` (10 MB) and `spotfull/` (89 MB, **18,982 JPGs**) hold the real
  CNR-EXT test crops on-device; `full_days.json` (1.2 MB) keys
  `date|cam|slot` with label+path rows. `nano_replay.py` (mirrors policies.py
  via cv2, torch-CUDA SmallCNN, stage-split timing) runs with
  `SPOT=<device-home>/spotfull`.
- The SAME pooled-F1-as-macro bug exists in on-device `nano_replay.py`
  `summarize()` — any Nano-side aggregates must be recomputed, not quoted.
- PKLot crops were NOT found on the Jetson in this sweep (only CNR weather
  splits listed); PKLot recompute stays BLOCKED pending image access.

## Reconstruction denominator (defined)

- 6 result artifacts x 4 policies = 24 policy cells.
- EXACT corrected recompute (true macro + accuracy): 1/24 from archives (pilot B0) + full CNR-EXT gated via completed Jetson rerun (v3, 24/24 cells of the full-test experiment).
- Occupied-F1 relabel (value-preserving, cross-checked): 24/24.
- True macro/accuracy gated + full: 23/24 NOT VERIFIED from ARCHIVES; superseded for CNR-EXT by the verified v3 rerun. PKLot transfer + PLds LODO remain BLOCKED.
- Rerun path for full CNR-EXT gated (crops + model + scripts all on-device):
  COMPLETED 2026-11-23 — `experiments/benchmarks/jetson/rerun_full_corrected.json` (960 seqs x4 policies, 18,982 obs), aggregates in `experiments/results/metrics_full_test.v3.json`, sequence keys in `experiments/manifests/full_test_sequence_keys.json`, provenance in `experiments/manifests/rerun_provenance.json`. Archival limitation preserved: the ORIGINAL credit files still lack these records.

## Missing-field list (archival limitations vs active blockers)

1. Per-obs labels for full-test gated replay were absent from the ORIGINAL
   credit-archive decisions files (archival limitation, preserved above).
   RESOLVED for CNRPark-EXT by the completed 2026-11-23 Jetson rerun, which
   reconstructed and persisted them (raw dump + v3 + sequence keys +
   provenance) — not an active blocker for the full-test result.
2. PKLot patch images + label manifests (absent everywhere accessible) —
   genuinely BLOCKED; transfer stays historical occupied-F1 only.
3. PLds access (author request needed; LODO fold incomplete) — genuinely BLOCKED.
4. Engine build provenance for `work_opt_*.engine` (config/command unknown) —
   genuinely BLOCKED; TensorRT rows stay NOT VERIFIED.

---

<a id="dataset-licenses"></a>
## Dataset licenses (per-dataset terms — no single license applies)

_Source: `docs/research/dataset_licenses.md` (consolidated verbatim; original section order preserved)._ 

Source: credit package `laptop/research/data-audit.md` (verified from files).

| Dataset | Scale (credit audit) | License | Redistribution in this repo |
|---|---|---|---|
| CNRPark-EXT | 4,081 frames / 144,965 patches, 9 cameras | ODbL 1.0, direct download, no account | Manifest + acquisition notes only; NO raw images |
| PKLot | 12,417 frames / ~695,899 patches, 3 lots | CC-BY 4.0 with citation | Manifest + acquisition notes only; NO raw images |
| PLds | via original authors | Request from authors; NOT redistributed via MetaPKLot repo | Access checklist only; LODO fold BLOCKED without it |
| UFPR-ALPR | fallback perception only | Per UFPR-ALPR terms (download approved per course mail) | NOT a MetaPKLot substitute; no occupancy/dwell/spot protocol |

Rules: never commit raw datasets, annotations, or identifiable plates/faces.
 Splits must be day-separated (frozen R1-R5); target camera/day never in training.

## Cross-dataset evaluation

Cross-dataset evaluation follows the LODO protocol in
`data_and_evaluation.md#benchmark-protocols` (same document set, Benchmark protocols section):
hold out an entire dataset/domain for testing and rotate the held-out set.
The PLds row above is the access record; licensing and redistribution
conditions remain source-specific (no uniform license applies).

---

<a id="experimental-protocol-v2"></a>
## Experimental protocol v2 (frozen 2026-11-23)

_Source: `docs/research/experimental_protocol_v2.md` (consolidated verbatim; original section order preserved)._ 

## Policies (identical inputs across policies; R1-R5)

- B0 always-on · B1 fixed-period (`period`) · B2 change-trigger + periodic
  audit (`thr`, `audit`) · P1 adaptive interval (`thr_hi/lo`, `ns`,
  `audit_init/min/max`). Trigger-only ablation: B2 with `audit = 1e9`.
- First observation always classified (R5); label-blind triggers; day-separated
  splits; no target camera/day in training (verified in `replay_full.py`:
  `build_days` filters by date, `skip_days` for training).

## Data separation (current state)

- Train: CNR-EXT patches excluding val/test days (`max-train 8000` cap noted).
- Tune: val split (n=12,516 in grids; frozen BEFORE test).
- Held-out test: day-separated full test (18,982 obs, 3 days) + PKLot transfer.
- Gap: val manifests (`subset.json`, 1906+1906, 2 cams) cover a different camera
  subset than the full test — join ONLY on `(date, cam, slot, ts)` keys.
- PKLot images + PLds access absent → transfer/LODO folds BLOCKED.

## Metrics (corrected contract)

Per policy: free/occupied P/R/F1, binary Macro-F1 (unweighted mean), accuracy,
confusion matrix, support, invocations, avoided_frac, state_flips,
false_transition_rate, retained/retained_wrong_rate, labelled/missed
transitions, missed_rate, staleness note (retained = last-verified-state age
in observations; wall-clock staleness needs timestamp cadence per dataset).

## Statistics

Paired cluster bootstrap over shared cluster indices (parking-space sequences);
10,000 resamples, seed 20261123, 95% percentile CIs for macro/occupied-F1,
accuracy, avoided, and B2−B0 / P1−B2 differences. No naive frame bootstrap.
A. Archival limitation (pre-rerun): the credit package held no per-sequence
label+state records for gated replay, so full-data paired CIs were BLOCKED
and only pilot-B0 single-policy CIs existed.

B. Completed Jetson rerun (2026-11-23, authoritative): 18,982 observations,
960 parking-space sequences, 3 dates, policies B0/B1/B2/P1, frozen config,
corrected per-observation labels, states and invocation flags persisted in
`experiments/benchmarks/jetson/rerun_full_corrected.json`. Full binary
Macro-F1 per policy; paired cluster bootstrap over shared verified sequence
identities (960 clusters, 10,000 resamples, seed 20261123, 95% percentile
CIs) for B2−B0, P1−B0, B1−B0. B2−B0 macro diff +0.00006 CI [−0.00086, +0.00104]
(descriptive only — no equivalence claim without a pre-specified margin).

C. Sensitivity: camera-level (n=9, exploratory — too few groups for
inference) and camera-day (n=27) groupings agree (CIs include 0). Do not
claim 960 independent environments. Pilot-B0 CIs retained for reference.
No naive frame bootstrap anywhere.

## Benchmark scope labels

`component` (classifier-only / signal-only / stage) vs `end-to-end`
(trigger+classifier+update) vs `historical` (pre-existing logs, method gaps
noted). Never label classifier QPS as system FPS.

---

<a id="benchmark-protocols"></a>
## Benchmark protocols (pinned for this workbench)

_Source: `docs/research/data_and_evaluation.md#benchmark-protocols` (consolidated verbatim; original section order preserved)._ 

## Task separation (durable rule)

Evaluate each task separately with its own ground truth and metric. Never
combine tasks into one generic system-accuracy score, and never report a
metric whose required ground truth or measurement evidence is absent.

| Task | Required ground truth | Primary metric | Also allowed |
|---|---|---|---|
| Vehicle detection | annotated frame-level boxes/classes | AP/mAP at stated IoU thresholds | precision, recall, F1, per-class AP |
| Parking occupancy | spot geometry + occupied/free labels | MetaPKLot Macro-F1 where prescribed | accuracy, per-class precision/recall/F1 (labelled secondary) |
| Tracking | ordered sequences + persistent GT IDs | official evaluator + identity metrics | IDF1, HOTA, MOTA, ID switches |
| Dwell time | persistent vehicle IDs + timestamps | paper-defined temporal metric | MAE/RMSE and timing errors as supplementary only |
| Parking-spot extraction | geometric ground truth (polygons/rotated boxes) | applicable geometric matching protocol | AP50, AP@[.50:.95], IoU distribution |
| Runtime | measured latency/throughput stages | percentiles over repeated runs | FPS, p95, memory/CPU/GPU, energy only if instrumented |

## Comparison rules

- Cite the primary source with exact table/section; match task, metric
  definition, data split, and hardware before comparing values.
- Model benchmark figures from desktop GPUs are not deployment predictions
  for the Nano; no cross-hardware comparison without a same-protocol run.
- Distinguish verified runs, secondary extractions, historical unverified
  figures, and synthetic fixtures. Historical figures stay quarantined and
  are never revived as current measurements.

## Cross-dataset (LODO) protocol

- Verify the official protocol against the original paper and challenge
  materials before running or reporting anything.
- Hold out an entire dataset/domain for testing and rotate the held-out
  dataset. No target-domain leakage in training or tuning.
- Record exclusions and potential selection bias; report per-fold results and
  variability, not a single pooled number.
- PLds access limitations stay explicit: never silently substitute another
  dataset and claim complete LODO compliance.

## Occupancy replay (from credit package, frozen rules R1-R5)

Pre-filtered eligible observations, day-separated splits, identical initial
states and classifier outputs across policies. Trigger decisions label-blind
(images only). Report per policy: n, invocations, avoided_frac, precision,
recall, F1 (= Macro-F1 for the binary task), state_flips,
false_transition_rate, retained_wrong_rate, labelled_transitions, missed_rate.

## Latency methodology (10-step, detailed below)

1. Pin model hash, code SHA, config, dataset manifest. 2. Fix resolution,
   batch (=1 for realtime), backend, precision, thresholds. 3. Warmup, record
   count. 4. Repeated iterations → median + p90/p95 (+mean/std). 5. Separate
   preprocess / transfer / inference / postprocess / application stages.
6. Report effective FPS, drops, queue policy. 7. Record device identity,
   power mode, temperature, throttling. 8. Memory/CPU/GPU via validated tools;
   power only via real instrumentation. 9. Repeat per platform (Windows host vs
   Jetson Nano) as independent tables. 10. Persist raw samples, not aggregates.

## Current evidence status

- e2e_latency.json (credit): pre/inf/e2e p50/p95 on Jetson Nano — preprocessing
  INCLUDED (stated). Power via tegrastats log in credit package (not re-run).
- work_times_b1.json (Jetson home dir, fetched 2026-11-23): raw per-iteration
  TensorRT trace, steady-state compute ≈1.0 ms — engine filename, batch,
  warmup and command UNKNOWN → NOT VERIFIED, raw evidence only.
- Historical 320x320 FP16 ≈61 QPS / 16.27 ms: search target only, remains in
  `historical_unverified` quarantine. Not in any headline table.

---

<a id="jetson-benchmark-report"></a>
## Jetson benchmark report (measured 2026-11-23, MAXN)

_Source: `docs/research/jetson_benchmark_report.md` (consolidated verbatim; original section order preserved)._ 

## Device state (read-only preflight)

- Jetson Nano A02, L4T R32.6.1, Ubuntu 18.04, Python 3.6.9, torch 1.10.0 (CUDA),
  cv2 4.1.1, TRT 8.0.1.6. Power mode MAXN. Temp 46.5 C pre-run, 45.5 C post-run.
- Idle load 0.02 at start; no installs, no config changes, no reboots.
- Model `cls_full.pt` SHA-256 `427ddc08…1dc` (matches rerun provenance).

## What was measured (component benchmarks, batch=1, 128x128)

Raw samples: `experiments/benchmarks/jetson/bench_components.json`
(runner `reports/device_audit/raw/bench_components.py`).

| Component | n (warmup excl.) | median | p90 | p95 | mean +/- std |
|---|---|---|---|---|---|
| Change-signal diff (32x32 gray, CPU) | 1949 (50) | 0.0739 ms | 0.0756 ms | 0.0768 ms | 0.0747 +/- 0.0041 |
| Classifier-only (SmallCNN CUDA) | 480 (20) | 5.5741 ms | 10.6986 ms | 10.8647 ms | 6.4187 +/- 1.9211 |

## Full-policy evidence (same device, same day)

- Per-observation rerun dump (18,982 obs x 4 policies, frozen config):
  `experiments/benchmarks/jetson/rerun_full_corrected.json` (843 KB).
- Corrected aggregates: `experiments/results/metrics_full_test.v3.json`.
- B2 vs B0: macro-F1 diff +0.00006, 95% CI [-0.00086, +0.00104] — no
  significant difference at 48.7% fewer invocations (B2 9,732 vs B0 18,982).
- P1 vs B0: macro diff -0.0017 [-0.00338, -0.00018] — tiny significant dip.
- B1 vs B0: macro diff -0.127 — fixed-period sampling clearly worse.

## Honest scope labels

- `component`: signal-only and classifier-only rows above.
- `end-to-end`: e2e per-spot p50 7.55 ms is HISTORICAL (credit log, method gaps).
- Compute-time saving from avoided 5.6 ms inferences vs 0.07 ms checks is
  quantified; ENERGY saving is NOT claimed (no power instrumentation; the
  historical tegrastats log was not re-measured in this pass).
- Classifier QPS (~179 from median) is NOT system FPS.
- TensorRT engine rows (`work_opt_*`, ~1 ms trace) remain NOT VERIFIED.

## Grouping sensitivity (accuracy CIs, same rerun)

Primary: parking-space sequence (n=960). B2-B0 macro-F1 diff +0.00006,
95% CI [-0.00086, +0.00104] (includes 0; descriptive only).

Sensitivity: camera-level (n=9, EXPLORATORY - too few groups for
inference) CI [-0.00058, +0.00078]; camera-day (n=27) CI [-0.00056,
+0.00073]. Both include 0, consistent with the primary result.
960 spaces are NOT claimed as 960 independent environments.
Source: `experiments/statistics/full_test_grouping_sensitivity.json`.
