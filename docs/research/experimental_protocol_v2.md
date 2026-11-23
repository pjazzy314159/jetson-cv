# Experimental protocol v2 (frozen 2026-11-23)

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

