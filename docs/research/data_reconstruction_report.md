# Data reconstruction report (Phase 2 forensics, 2026-11-23)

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

