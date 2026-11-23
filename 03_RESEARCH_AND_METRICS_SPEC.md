# Research & Metrics Specification

## A. Research question

How can a temporally aware parking-management pipeline be deployed and evaluated under the severe compute, memory and software constraints of NVIDIA Jetson Nano A02, while balancing predictive performance, end-to-end latency, throughput and resource consumption?

The research must be narrowed according to what the available datasets, annotations, code and hardware can actually support.

## B. Separate task-specific evaluation

Never produce one generic “system accuracy” number by combining different tasks.

| Task | Ground truth needed | Primary metrics | Additional metrics |
|---|---|---|---|
| Vehicle detection | frame-level boxes/classes | AP/mAP at stated IoU thresholds | Precision, recall, F1, per-class AP |
| Parking occupancy | spot geometry + occupied/free label | MetaPKLot Macro-F1 | Accuracy, per-class precision/recall/F1, FLOPs/spot |
| Tracking | ordered sequences + persistent GT IDs | official challenge/evaluator metrics | IDF1, HOTA, MOTA, ID switches |
| Dwell time | persistent vehicle IDs + timestamps | paper-defined temporal metric | MAE/RMSE, start/end timing error |
| Parking spot extraction | spot geometry polygons/rotated boxes | AP@[.50:.95] | AP50, IoU distribution |
| Runtime | measured inference/pipeline | latency and throughput | FPS, p95, memory, utilization, energy if instrumented |

## C. Literature comparison rules

- Cite primary source and identify exact table/section.
- Match task, metric definition, test split and hardware before comparing values.
- Compare values only when protocol and unit are compatible.
- Paper numbers measured on Raspberry Pi 5 are not Jetson Nano results.
- Model benchmark figures on A100/desktop GPUs are not deployment predictions for Nano.
- Distinguish paper baseline, project run, historical unverified run and synthetic fixture.
- Show hardware, backend, precision, image size, batch size and whether measurement includes preprocessing/postprocessing.

## D. Dataset protocol

MetaPKLot includes PKLot, CNRPark-EXT and PLds, with three challenge types. Follow official challenge repository for exact data arrangement, folds, exclusions and metrics. LODO: two datasets for training/validation and one held out for testing; rotate the held-out dataset. No target-domain leakage. If one dataset is inaccessible or not licensed for use, mark the fold and aggregate incomplete; do not claim complete LODO compliance.

Dataset license is per source dataset. Verify redistribution and derivative annotation terms. PLds images are requested from original dataset authors and are not assumed redistributable via the MetaPKLot repository.

## E. Benchmark protocol

1. Pin model hash, code Git SHA, config, dependency versions and dataset manifest.
2. Fix input resolution, batch, backend, precision and thresholds.
3. Warm up and record warm-up count.
4. Measure enough repeated iterations to compute stable p50/p90/p95 and mean/std.
5. Separate preprocess, transfer, inference, postprocess and application-level stages.
6. Record effective FPS, dropped frames, queue policy and end-to-end latency.
7. Record device identity, power mode, temperature and throttling state when available.
8. Monitor memory/CPU/GPU with documented tools; power only with real instrumentation.
9. Repeat on Windows host and Jetson as independent platforms.
10. Save raw measurements, not just aggregates.

## F. Historical result verification

The approx. 61 QPS / 16.27 ms 320x320 FP16 TensorRT engine result is a search target. Promote to verified only if evidence confirms device, engine, input size, runtime, timing boundaries, warmup, repeat count and raw output. Otherwise label historical_unverified and exclude from headline comparisons.

## G. Candidate novelty matrix

For each potential contribution:
- Exact claim.
- Closest related work and date.
- What is technically different.
- Which code implements the difference.
- Which experiment/ablation tests it.
- Quantitative effect and uncertainty.
- Current status: supported / partially supported / unsupported / future work.

Likely candidates to investigate, not assume:
- Adaptive resolution/model/frequency selection under runtime budget.
- Temporal slot-state and dwell-time pipeline with explicit identity confidence.
- Structured event offload edge-to-host vs raw video offload.
- System-level accuracy/latency/resource Pareto analysis on Nano.

Ablations should isolate each component. A list of standard components assembled together is not sufficient evidence of novelty.
