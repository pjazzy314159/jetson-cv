# SPEC — Jetson CV Research Workbench

**Project:** Resource-Constrained Edge AI for Parking Lot Management on NVIDIA Jetson Nano A02  
**Repository:** `E:\LAB\jetson-cv`  
**Source roots:** `D:\research-data`, `D:\credit_submission`  
**Remote:** `pjazzy314159/jetson-cv`

## 1. Product vision

Create a reproducible, local-first research workbench that consolidates existing project assets, evaluates parking-management computer-vision tasks, benchmarks edge deployment, and provides traceable technical comparison against peer-reviewed work. The workbench must run on a Windows development PC without requiring the Jetson to be online; Jetson-specific capabilities are optional modules validated against the actual target device.

## 2. Users and key jobs

- Researcher: inspect and compare runs, understand accuracy and trade-offs.
- Developer: reproduce pipeline stages, test changes and validate deployments.
- Thesis reviewer: inspect exact protocol, dataset, metrics, hardware, citations and evidence behind claims.

## 3. Scope

### In scope
- Source recovery and provenance-preserving consolidation.
- Local Python-first application and dashboard.
- Dataset manifest, schema validation and license-aware data handling.
- Detection, occupancy, tracking, dwell-time and spot-extraction evaluation adapters where inputs exist.
- Runtime benchmarking for Windows host and Jetson Nano separately.
- Research literature and baseline comparison.
- Novelty/contribution assessment with evidence status.
- Automated tests, docs, reproducible configs and Git PR.

### Out of scope unless evidence/approval supports it
- Full retraining of every model or full-dataset downloading.
- Reflashing/upgrading Jetson or changing system packages during audit.
- Cloud-hosted service, paid API dependency or public data redistribution.
- Claiming SOTA/novelty without literature review and controlled experiments.
- Treating UFPR-ALPR as a full MetaPKLot replacement.

## 4. Functional requirements

| ID | Requirement | Acceptance evidence |
|---|---|---|
| FR-01 | Inventory both source roots and the current repository without deleting/moving originals | CSV/JSON inventory with SHA-256 and proposed destinations |
| FR-02 | Detect duplicates, secrets, large binaries and licensing uncertainty | Inventory flags and pre-commit review |
| FR-03 | Consolidate approved code/docs/configs while preserving useful existing repo content | Migration manifest and reviewed Git diff |
| FR-04 | Run local dashboard on Windows | Documented command, browser URL, smoke test |
| FR-05 | Display run metadata and per-task metrics | Run index and task-specific metric records |
| FR-06 | Refuse accuracy computation without matching ground truth | Automated negative test and visible UI state |
| FR-07 | Support YOLOv5n/v8n comparison only for available models and compatible environment | Model manifest, hash, validation artifacts |
| FR-08 | Support benchmark recording with device/runtime/methodology | JSON/CSV raw run records and reports |
| FR-09 | Show literature baselines with citations and comparability level | Citation-backed comparison matrix |
| FR-10 | Show novelty claims and evidence status | Contribution matrix with prior-art review and ablation status |
| FR-11 | Validate SSH/device non-destructively where configured | Redacted command log and device report |
| FR-12 | Keep raw datasets/weights/engines out of normal Git unless approved | Git staging audit |
| FR-13 | Provide reproducible experiment config and export | YAML/JSON config, CSV/JSON/Markdown exports |
| FR-14 | Track tests/quality gates honestly | Machine-readable and human-readable reports |

## 5. Non-functional requirements

- Python-first; Windows-compatible local mode.
- Clear dependency separation: host, optional GPU, Jetson-only.
- Offline dashboard from stored experiment results.
- Deterministic evaluation where practical; fixed seeds and protocol metadata.
- Traceability: every result references Git SHA, config, model hash, dataset version/split, runtime and raw log.
- No hard-coded machine-specific absolute paths in committed runtime configs.
- No secrets in logs, screenshots, reports or Git.
- Graceful handling of missing datasets, models, CUDA, Jetson SSH and power sensors.
- UI must distinguish measured, historical-unverified, synthetic fixture and literature values.

## 6. Task and metric contracts

### 6.1 Detection
Only when object boxes/classes are annotated. Metrics: precision, recall, F1, AP50, AP50:95/mAP50:95, class-level metrics, confusion matrix. Include IoU and confidence/NMS policy.

### 6.2 Parking occupancy
MetaPKLot protocol should be primary. Metrics: Macro-F1 (primary where prescribed), accuracy secondary, per-class precision/recall/F1, confusion matrix, FLOPs per spot inference, per-fold and aggregate LODO results. Record known spot geometry assumptions.

### 6.3 Tracking
Only when sequence-level identity ground truth exists. Metrics can include IDF1, HOTA, MOTA and ID switches, with exact evaluator and matching thresholds.

### 6.4 Dwell time
Only when persistent vehicle IDs and timestamps exist. Metrics: paper-prescribed temporal metrics; MAE/RMSE as supplementary when valid. Document how start/end are inferred, missing boundaries and exclusions.

### 6.5 Parking-spot extraction
Only with suitable geometric ground truth. Use the MetaPKLot official AP@[.50:.95] and AP50 procedure, including polygon/rotated rectangle matching rules.

### 6.6 Runtime benchmark
Report throughput and end-to-end FPS separately; latency p50/p90/p95; stage timings; RAM; CPU/GPU utilization; temperature/throttling; power/energy only if instrumented. Report warmup, batch, resolution, precision, repetitions, duration, input source, queue/drop policy and backend.

## 7. MetaPKLot protocol requirements

- Verify exact official protocol from the paper and challenge repository.
- Use leave-one-dataset-out cross-dataset evaluation across PKLot, CNRPark-EXT and PLds where available and permitted.
- Do not leak held-out target dataset/site/camera/day labels into training or tuning.
- Follow official exclusions and representative-day criteria where applicable; record exclusions and possible selection bias.
- Report each fold, average and variability.
- Missing PLds access must be a blocker, not silently replaced by another dataset.
- Dataset files and annotations must follow each original source license; no uniform license assumption.

## 8. Experiment record schema

Each run should persist at least:

```json
{
  "run_id": "stable-id",
  "created_at_utc": "ISO-8601",
  "git_commit": "sha-or-null",
  "task": "detection|occupancy|tracking|dwell_time|spot_extraction|benchmark",
  "status": "completed|failed|blocked|synthetic_fixture|historical_unverified",
  "dataset": {"name": "", "version": "", "license": "", "split": "", "fold": ""},
  "model": {"name": "", "version": "", "sha256": "", "weights_origin": ""},
  "runtime": {"backend": "", "device": "", "os": "", "python": "", "framework": "", "cuda": "", "tensorrt": ""},
  "inference": {"input_width": null, "input_height": null, "batch_size": 1, "precision": "", "warmup_iterations": 0, "measured_iterations": 0},
  "metrics": {},
  "resources": {},
  "protocol": {"name": "", "version": "", "citation": ""},
  "artifacts": {"config": "", "raw_log": "", "predictions": "", "plots": []},
  "notes": ""
}
```

Do not store raw dataset images inside a run record.

## 9. Dashboard information architecture

1. **Overview** — run summary, selected device/dataset/task and evidence status.
2. **Detection** — class counts, PR/confusion plots, mAP, inference config.
3. **Occupancy** — Macro-F1, accuracy, per-class results, LODO folds, confusion matrix.
4. **Tracking & Dwell Time** — tracking metrics, ID continuity, dwell-time error distribution.
5. **Spot Extraction** — predicted vs GT geometry overlays and AP metrics.
6. **Performance** — latency distributions, FPS, resource and thermal metrics.
7. **Model Comparison** — YOLOv5n/v8n and other verified candidates.
8. **Literature** — paper baselines, exact protocol, hardware, citation and comparability.
9. **Novelty** — claim/prior-art/evidence/ablation/status matrix.
10. **Data & Provenance** — source manifests, licensing, split validation and hashes.

All charts must be generated from persisted run data, not manually typed headline numbers.

## 10. Novelty assessment requirements

Evaluate possible contribution areas only after prior-art review:
- resource-aware adaptive inference (resolution/model/FPS policy);
- lightweight temporal parking state/event pipeline;
- edge/host split using structured events;
- measured system-level trade-off under Jetson Nano constraints.

Each claim requires a nearest-prior-art comparison and an experiment/ablation. State whether it is implemented, evaluated, supported, partial or future work. Do not call standard YOLO + tracker integration novel by itself.

## 11. Security, privacy and licensing

- No credentials, keys, `.env`, SSH private keys or personal data in repository.
- Do not copy raw camera footage containing identifiable people/plates unless necessary, approved and legally permitted; prefer local ignored storage and anonymized outputs.
- Do not upload raw data, dataset archives, weights or engines without size/license checks and explicit approval.
- Preserve provenance and source licenses.
- PLds access/redistribution must follow original authors' terms.

## 12. Quality gates

- Source inventory complete enough to account for all relevant artifacts.
- Unit/integration tests for loaders, parsers, geometry, temporal logic and metric computations.
- Tests with hand-calculable expected metrics.
- Dataset validation and split-leakage check.
- Dashboard smoke test in empty, fixture and real-results modes.
- Negative test: no labels => no accuracy metric.
- No secrets or prohibited large artifacts staged.
- No unverified result in main results table.
- Docs commands tested on Windows.
- Jetson tests separately marked pass/blocked/skipped.

## 13. Definition of done

The work is complete only when:
- vetted project assets are consolidated and traceable;
- local dashboard launches on Windows;
- available real datasets/models can run through validated evaluation paths;
- unsupported metrics are explicitly blocked;
- actual run artifacts feed all result charts/tables;
- literature comparison is citation-backed and task/hardware-aware;
- novelty is evidence-based and candid;
- tests and quality gates are documented;
- a branch is pushed and a PR opened (not merged) after review.
