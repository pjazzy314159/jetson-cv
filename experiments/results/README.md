# Experiment results — provenance

Files in this directory are COPIES of small result JSONs from the prior credit
package `D:\credit_submission\parking_thesis_credit_20261016\laptop\experiments\`
(check `../manifests/runs.json` for per-file origin). Originals are never edited.

- `metrics_full_test.json` — CNRPark-EXT full replay, all policies.
- `metrics_pklot_T1/T2a/T2b.json` — PKLot transfer replays (no retraining).
- `metrics_test.json` — small pilot replay.
- `nano_replay_full.json` — on-device replay parity check.
- `e2e_latency.json` — Jetson Nano per-spot latency percentiles.

Large per-decision files (`decisions_full_test.json`, preds `*.jsonl`,
tegrastats logs) remain in the credit package; referenced, not duplicated.
Raw datasets/weights/engines are never committed — see the
[dataset licensing and access notes](../../docs/research/data_and_evaluation.md#dataset-licenses).
