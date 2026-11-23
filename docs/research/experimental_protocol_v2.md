# Experimental protocol v2 (frozen 2026-11-23)

## Policies (identical inputs across policies; R1-R5)

- B0 always-on Â· B1 fixed-period (`period`) Â· B2 change-trigger + periodic
  audit (`thr`, `audit`) Â· P1 adaptive interval (`thr_hi/lo`, `ns`,
  `audit_init/min/max`). Trigger-only ablation: B2 with `audit = 1e9`.
- First observation always classified (R5); label-blind triggers; day-separated
  splits; no target camera/day in training (verified in `replay_full.py`:
  `build_days` filters by date, `skip_days` for training).

## Data separation (current state)

- Train: CNR-EXT patches excluding val/test days (`max-train 8000` cap noted).
- Tune: val split (n=12,516 in grids; frozen BEFORE test).
- Held-out test: day-separated full test (18,982 obs, 3 days) + PKLot transfer.
- Gap: val manifests (`subset.json`, 1906+1906, 2 cams) cover a different camera
  subset than the full test â€” join ONLY on `(date, cam, slot, ts)` keys.
- PKLot images + PLds access absent â†’ transfer/LODO folds BLOCKED.

## Metrics (corrected contract)

Per policy: free/occupied P/R/F1, binary Macro-F1 (unweighted mean), accuracy,
confusion matrix, support, invocations, avoided_frac, state_flips,
false_transition_rate, retained/retained_wrong_rate, labelled/missed
transitions, missed_rate, staleness note (retained = last-verified-state age
in observations; wall-clock staleness needs timestamp cadence per dataset).

## Statistics

Paired cluster bootstrap over shared cluster indices (parking-space sequences);
10,000 resamples, seed 20261123, 95% percentile CIs for macro/occupied-F1,
accuracy, avoided, and B2âˆ’B0 / P1âˆ’B2 differences. No naive frame bootstrap.
Full-data paired CIs BLOCKED (no per-sequence label+state records for gated
replay); pilot-B0 single-policy CIs reported instead.

## Benchmark scope labels

`component` (classifier-only / signal-only / stage) vs `end-to-end`
(trigger+classifier+update) vs `historical` (pre-existing logs, method gaps
noted). Never label classifier QPS as system FPS.

