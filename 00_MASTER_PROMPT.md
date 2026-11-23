# OpenCode Master Execution Prompt — Jetson CV Research Consolidation

> Paste this entire file into the OpenCode main agent after opening `E:\LAB\jetson-cv` as the workspace. Keep all agent instructions in English.

## Mission

You are the technical lead for consolidating and validating an existing NVIDIA Jetson Nano A02 computer-vision thesis project. Your job is to recover the real work scattered across local folders, preserve the existing GitHub repository, make the project reproducible on a normal Windows development PC (CPU/GPU where available), support real Jetson validation over SSH when access is configured, and deliver a local research dashboard that reports defensible accuracy, benchmark, resource, and literature-comparison results.

This is an evidence-driven research engineering task, not a greenfield rewrite and not a README-only cleanup.

## Fixed locations and repository

- Git repository / working root: `E:\LAB\jetson-cv`
- Source archive roots to inspect read-only first:
  - `D:\research-data`
  - `D:\credit_submission`
- GitHub repository: `https://github.com/pjazzy314159/jetson-cv`
- Remote: `origin`
- Default branch observed during preparation: `main`
- User has push permission, but do not push directly to `main`.
- Target device: NVIDIA Jetson Nano A02, 4 GB RAM (verify actual device identity and software state; do not rely on remembered values).

## Known historical context — leads, not facts to assume

Prior work suggests the project explored:
- Parking-lot monitoring / parking management on a Jetson Nano A02.
- YOLOv5n and YOLOv8n detection, ONNX export, TensorRT deployment, FP16 benchmarking.
- MetaPKLot as the primary parking-management benchmark; PKLot, CNRPark-EXT, PLds as source datasets.
- UFPR-ALPR as a possible fallback perception dataset, not a full replacement for parking-management tasks.
- ByteTrack or another lightweight tracker as a candidate.
- Vehicle/parking-slot association, occupancy, temporal state, dwell time and deterministic event detection.
- A historical TensorRT FP16 320x320 result near 61 QPS and mean latency near 16.27 ms. Treat it only as an unverified historical result until the original logs, engine, command, device, warmup, measurement method and timestamps are found.
- Historical software clues: JetPack/L4T R32.x, CUDA 10.2, PyTorch 1.7.0a0, TensorRT 8.0.1.6, cuDNN 8.2.1, OpenCV 4.5.5; Python versions/environments may differ. Verify via SSH and archived logs.

Do not infer that every component was completed or that every metric is available. Discover actual code and artifacts.

## Critical outcome

At the end, a new user must be able to open the repository on Windows, install a documented local environment, run a single command, open a local dashboard, select available datasets/models/experiment runs, and inspect:

1. Detection accuracy (when ground-truth detection labels exist).
2. Parking occupancy classification metrics (when occupancy labels exist).
3. Tracking metrics (when valid track annotations and compatible evaluation tools exist).
4. Dwell-time metrics (when persistent identity and timestamp ground truth exist).
5. Parking-spot extraction metrics (when polygon/rotated-box ground truth exists).
6. Benchmark speed and resource use on the actual execution device.
7. Results against the exact comparable baselines and protocols reported by relevant papers.
8. A transparent novelty/contribution analysis that distinguishes implemented, measured, proposed, and unsupported claims.

Never invent a percentage, benchmark, paper result, novelty claim, data split or successful device test. Missing evidence must appear as `NOT MEASURED`, `NOT AVAILABLE`, `BLOCKED`, or `NOT COMPARABLE`, never as zero or an estimated value.

## Multi-agent orchestration — required

Use subagents to reduce main-context load. Delegate independent, read-only investigations first. The main agent owns integration decisions, file moves, Git, final validation and final report.

Spawn these specialist agents (or the closest supported agent roles):

- **Agent A — Source Inventory & Provenance**: read-only inventory of `D:\research-data`, `D:\credit_submission`, and existing repo; identify code, notebooks, logs, weights, ONNX/TensorRT engines, datasets, CSV/JSON results, plots, reports, papers, duplicate files, timestamps and provenance. Return compact manifests, candidate keep/migrate decisions and hashes. Never move/delete files.
- **Agent B — Code & Pipeline Audit**: inspect Python scripts/notebooks, identify functional pipeline stages, dependencies, entry points, broken code, duplicated implementations, data contracts and missing tests. Do not modify until the main agent has accepted the audit.
- **Agent C — Jetson Device Audit**: inspect SSH configuration and test non-destructive SSH connectivity. If available, collect hardware/software/runtime details and existing benchmark artifacts. Never reboot, install, upgrade, flash, kill workloads, alter services or modify device files without explicit approval. Save raw command output locally under `reports/device_audit/raw/` with secrets redacted.
- **Agent D — Literature & Benchmark Protocol**: verify MetaPKLot paper, official dataset/challenge repositories, exact task definitions, metrics, splits, baseline numbers, hardware used, caveats and dataset licensing. Produce a citation-backed comparison matrix. Prefer primary papers/repositories. Do not conflate detection mAP with occupancy Macro-F1 or extraction AP.
- **Agent E — Reproducibility & Test Design**: propose test structure, dataset adapters, metric implementation validation, benchmark methodology, deterministic configurations, and acceptance tests. Do not create fake test data that could be mistaken for real experiments; clearly label synthetic fixtures.
- **Agent F — Dashboard UX**: inspect current repository UI and propose a minimal local research dashboard. Prefer reuse. If no fit exists, recommend a lightweight Python-first implementation with low dependency burden. Do not implement until data contracts are agreed.

Main agent must provide each agent with only the relevant directories/spec sections and request concise structured findings (summary, evidence paths, confidence, blockers, next steps). Do not dump entire datasets, binaries or huge files into agent context. Agents must not edit shared files concurrently. After reports arrive, main agent creates a task plan with ownership and integrates sequentially.

## Phase 0 — Safety, preflight, and baseline

1. Confirm current directory is exactly `E:\LAB\jetson-cv`; fail safely if not.
2. Run `git status --short --branch`, `git remote -v`, `git log -5 --oneline --decorate`, `git branch -vv`, `git diff`, `git diff --cached`.
3. Identify untracked/ignored data and any user changes. Do not reset, clean, stash, checkout over, or overwrite user changes.
4. Fetch remote metadata and compare local `main` with `origin/main`. Never force push.
5. Record baseline inventory and tests before modifications.
6. Create a timestamped recovery checkpoint (e.g. local branch and/or filesystem backup) without changing user work. Do not create enormous copies of datasets/weights.
7. Create a dedicated branch: `research/consolidation-YYYYMMDD` (use current date at runtime), based on the latest intended base after confirming local changes are safe. If local work is in progress, preserve it and decide a safe integration strategy; do not silently discard it.
8. Start the six read-only specialist investigations in parallel.
9. Write `reports/consolidation/preflight.md` and `reports/consolidation/source_inventory.csv` (or JSON if appropriate).

## Phase 1 — Source discovery and provenance

Inspect recursively but intelligently. Exclude obvious caches/builds/venvs initially, then explicitly inspect relevant hidden folders and ignored paths if needed. Candidate source roots are exactly the two paths above; do not assume all files belong to the thesis.

Inventory at least:
- `.py`, `.ipynb`, `.sh`, `.bat`, `.ps1`, `.yaml`, `.yml`, `.toml`, `.json`, `.csv`, `.parquet`, `.txt`, `.md`, `.pdf`, `.docx`, `.pptx`, `.onnx`, `.engine`, `.plan`, `.pt`, `.pth`, `.weights`, `.jpg`, `.jpeg`, `.png`, `.mp4`, `.avi`, `.log`, `.txt`, `.npy`, `.npz`.
- File path, size, modified time, SHA-256 for candidate project artifacts, detected type, likely role, source root, whether tracked/ignored, license/provenance status, proposed destination and decision reason.
- Identify duplicate files by hash and near-duplicates by name/size. Preserve originals until validation.
- Identify symlinks, shortcuts and path references. Do not follow arbitrary symlinks outside declared roots.
- Detect secrets, credentials, private keys, tokens, Wi-Fi details, personally identifying information and SSH config content. Do not copy secrets into reports or Git.

Classify every candidate:
- `SOURCE_CODE`
- `MODEL_WEIGHTS`
- `ENGINE_BINARY`
- `DATASET_OR_MEDIA`
- `ANNOTATIONS_OR_LABELS`
- `BENCHMARK_RESULT`
- `LOG_OR_ENVIRONMENT_CAPTURE`
- `RESEARCH_REFERENCE`
- `DOCUMENTATION`
- `THIRD_PARTY_SOURCE`
- `CREDENTIAL_OR_SECRET`
- `CACHE_OR_BUILD`
- `UNRELATED`
- `UNKNOWN`

No destructive operation. No deleting from source roots. Consolidation should copy vetted files, not move originals.

## Phase 2 — Jetson SSH audit (optional but strongly requested)

Inspect local SSH setup without exposing secrets:
- `ssh -G <candidate-host-alias>` only if an alias can be discovered without printing private values.
- `ssh -o BatchMode=yes -o ConnectTimeout=8 <alias> 'echo JETSON_SSH_OK'`.
- Do not scan the network, guess credentials, request/store passwords, modify `known_hosts`, or bypass host-key checking.
- If no alias is identifiable, inspect safe metadata only and report exactly what configuration entry/host alias the user would need to supply. Continue all local work without waiting.

If SSH works, collect with bounded, read-only commands:
- `uname -a`, `/etc/nv_tegra_release`, `cat /etc/os-release`, `python3 --version`, `which python3`, `nvcc --version` (if present), `dpkg-query` selected JetPack/CUDA/TensorRT/OpenCV packages, `nvidia-smi` only if supported, `tegrastats` for a short controlled sample only when no critical workload is running, `free -h`, `df -h`, `lsblk`, `vcgencmd` only if relevant (do not assume), `jtop` availability, `python3 -c` imports/version checks for torch, torchvision, cv2, tensorrt, numpy, ultralytics, and GPU availability.
- Check clock/timezone, thermal/power mode if safe, fan/thermal throttling information when accessible, available storage and memory.
- Locate existing project environments and historical model/engine files using bounded `find` under plausible project paths, not a whole-filesystem exhaustive scan.
- Find previous benchmark scripts/logs/CSV and capture provenance.
- Check CSI camera availability only using non-destructive device enumeration and a short, bounded test if the user/system is not using the camera. Do not assume sensor is connected.
- Record command, exact timestamp, stdout/stderr, exit status, device identity, and whether result is live measurement or static configuration.

Do not install/upgrade dependencies or change Jetson runtime during the audit. Jetson Nano is a legacy platform: compatibility must be validated against its actual JetPack stack. Keep host environment and Jetson environment separate.

## Phase 3 — Literature, dataset, and protocol verification

Primary research anchor: MetaPKLot — “new challenges and protocols for vision-based parking lot management”, Neural Computing and Applications (2026), DOI `10.1007/s00521-026-12398-0`.

Verify current authoritative sources (do not blindly trust this prompt):
- Paper: `https://link.springer.com/article/10.1007/s00521-026-12398-0`
- Dataset repo: `https://github.com/DSBD-Research/MetaPKLot-Dataset`
- Challenge repo: `https://github.com/DSBD-Research/MetaPKLot-Challenges`
- Relevant original datasets: PKLot, CNRPark-EXT, PLds, UFPR-ALPR.

MetaPKLot task taxonomy to verify in source:
1. Parking Spot Occupancy Recognition: fixed/known spot geometry; occupied vs empty. Paper recommends Macro-F1 and FLOPs per spot inference; preserve the official protocol.
2. Parking Dwell Time Estimation: temporal persistence, vehicle identity and timestamps; evaluate with the paper's actual error/identity protocol and avoid inventing time ground truth.
3. Parking Spot Extraction: detect/delineate parking-space locations; compare with AP@[.50:.95] and AP50 as defined by the paper and geometry matching rules.

Golden Rule: verify the required cross-dataset leave-one-dataset-out (LODO) evaluation: rotate one dataset as held-out test while the other datasets are used for train/validation. No leakage from target parking location/camera/day into training. Follow official challenge repo's exact splits and exclusions.

Record exact baseline values from paper/tables with columns:
- Challenge / model / dataset or held-out target
- Metric, unit and definition
- Value and uncertainty / run aggregation
- Input resolution, model size, FLOPs/parameters if stated
- Hardware used for training and evaluation separately
- Runtime includes preprocessing/postprocessing or only core inference
- Protocol/split and sample selection/filtering
- Citation: paper section/table/page or official repo file/commit
- Comparability: `DIRECT`, `PARTIAL`, `CONTEXT_ONLY`, `NOT_COMPARABLE`

Important known caveats to verify:
- The paper reports parking occupancy baseline using teacher/student ideas; some reported speed uses Raspberry Pi 5, not Jetson Nano. Never compare hardware latency as same-device leaderboard.
- Spot extraction GraphSpot and heatmap baseline results are task-specific AP measures; don't compare them to object-detection mAP without an explicit warning.
- Dataset sources have different terms. The dataset repository explicitly warns that no single license applies to all files and PLds images are not redistributed there; access must be requested from original authors. Do not commit data or annotations unless terms permit redistribution.
- UFPR-ALPR is not a substitute for MetaPKLot occupancy/dwell/spot extraction protocols.

Create:
- `docs/research/literature_review.md`
- `docs/research/benchmark_protocols.md`
- `docs/research/baseline_comparison.csv`
- `docs/research/dataset_licenses.md`
- `docs/research/novelty_assessment.md`
- `references/bibliography.bib` (or equivalent structured bibliography)

Novelty policy:
- Novelty must be framed as a contribution hypothesis, not asserted as first-ever.
- Search primary literature for overlap.
- Separate established components (YOLO detection, standard trackers, occupancy classification) from any new integration, scheduling, adaptive inference, temporal fusion, resource-aware orchestration, or edge/host split actually implemented.
- Require ablations to attribute gains to each proposed component.
- Use a contribution matrix: claim, closest prior art, difference, evidence, experiment needed, status (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`, `FUTURE_WORK`).
- Avoid unsupported adjectives such as novel, state-of-the-art, robust, real-time, production-ready.

## Phase 4 — Repository architecture and consolidation

Preserve valid existing structure. First map what exists. Then propose, get main-agent approval internally, and migrate only vetted material. A suggested target structure (adapt to existing code; do not force it):

```text
E:\LAB\jetson-cv\
  README.md
  AGENTS.md
  SPEC.md
  pyproject.toml / requirements files
  .gitignore
  configs/
    experiments/
    datasets/
    devices/
  src/jetson_cv/
    data/
    detection/
    tracking/
    occupancy/
    dwell_time/
    spot_extraction/
    events/
    runtime/
    evaluation/
    benchmarking/
    visualization/
  dashboard/ or app/
  scripts/
    inventory/
    prepare_data/
    train/
    evaluate/
    benchmark/
    jetson/
  tests/
    unit/
    integration/
    fixtures/
  data/
    README.md
    manifests/
    processed/   # normally ignored
  models/
    README.md
    manifests/   # real weights/engines normally ignored or LFS only with approval
  experiments/
    manifests/
    results/     # small reproducible result files can be tracked
  reports/
    consolidation/
    device_audit/
    benchmark/
    figures/
  docs/
    architecture/
    research/
    operations/
  references/
```

The repository already contains a substantial README, `app.py`, data/docs/lesson folders and Jetson requirement files. Inspect and preserve useful content. Do not delete lesson or educational files merely because they look unrelated; classify first.

Migration rules:
- Copy approved sources, preserving original relative paths in inventory.
- Keep one canonical implementation per responsibility; retain historical alternatives under `archive/` only if they are useful and documented.
- Do not place raw datasets, video collections, full model binaries, engine binaries, wheels, virtual environments, build directories, OpenCV source trees or third-party repos in normal Git history.
- Use manifest references, acquisition scripts with explicit user confirmation, hashes and documentation instead.
- Git LFS only if user/project policy permits, repository limits are known and license permits; do not silently enable.
- For each migrated source artifact, record SHA-256, origin, license/provenance, destination, and reason.
- Keep `.gitignore` protective and precise; do not add broad ignore rules that hide source files. Existing `.*` can hide desired configs; review and correct carefully.

## Phase 5 — Reproducible local application

Deliver a CPU-capable local mode that works on Windows even when Jetson is offline. GPU acceleration is optional and must be detected, not assumed. Jetson-only dependencies must not be installed into the Windows environment.

Preferred development style: Python-first. Reuse existing app code if sensible. Aim for one documented command and a local browser interface.

Dashboard requirements:
- Overview: active run, dataset, model, device, selected task, timestamp, status and data provenance.
- Metrics view: separate tabs/sections by challenge/task.
- Model comparison: YOLOv5n vs YOLOv8n and any other genuinely present candidate; include model version/hash, inference backend, resolution, precision mode, batch size, warmup, repetitions and preprocessing/postprocessing details.
- Benchmark view: throughput, latency p50/p90/p95, memory, CPU/GPU utilisation and power/energy if measured. Clearly label unavailable sensor metrics.
- Visualization: confusion matrix, precision-recall curve, per-class table, occupancy confusion matrix, dwell-time error distribution, spot extraction overlays/IoU where ground truth exists, prediction examples and timeline.
- Literature view: actual baseline table with citations and comparability labels.
- Novelty view: contribution claims, prior-art links, evidence status and gaps.
- Data quality view: class counts, missing labels, corruption, split leakage checks, dataset/license manifests.
- Compare experiment runs side by side, export CSV/JSON/Markdown and save plots.
- Display “No valid evaluation labels available” rather than showing performance metrics from unlabelled data.
- Every result should link to raw run metadata, config and log.

Dashboard must not claim that inference-only predictions establish accuracy. Ground truth is required for accuracy metrics.

Local execution should support:
- CPU baseline smoke run with a small clearly labeled fixture.
- Real user-provided images/video for qualitative inference.
- Validated dataset evaluation when actual licensed labels are present.
- Offline UI using stored run results.
- Optional live camera/Jetson stream only when the device is reachable and camera support confirmed.

Do not make external cloud services mandatory.

## Phase 6 — Data pipeline and model pipeline

Implement modular adapters only after inspecting actual schemas and source code.

Potential stages:
1. Dataset registry and provenance manifest.
2. Annotation/schema validation.
3. Dataset split loader that follows exact official LODO protocol.
4. Detection inference (YOLOv5/v8 candidate adapters; only if model files/frameworks are actually available).
5. Vehicle tracking (only with valid frame sequences and required labels).
6. Parking-space association.
7. Occupancy classification.
8. Temporal vehicle/slot state machine.
9. Dwell-time estimation.
10. Event detection (deterministic and auditable).
11. Evaluation and benchmarking.

Use explicit typed data contracts and versioned configs. Include timestamps, frame IDs, camera/site IDs, dataset IDs, model hashes and coordinate conventions. Be careful about identity across camera/day boundaries.

Do not assume `COCO` labels mean parking occupancy labels. Build a distinct dataset adapter for each task.

If the full MetaPKLot data is absent, implement dataset validation against small synthetic test fixtures plus a download/access checklist, and mark real metrics as blocked. Never relabel demo data as benchmark data.

## Phase 7 — Evaluation and benchmark correctness

### Detection
When vehicle bounding-box ground truth exists, report at minimum:
- Precision, recall, F1
- AP50 and AP50:95 / mAP50:95 where applicable
- Per-class AP and counts
- IoU definition and matching policy
- Confidence/NMS thresholds

Use the exact dataset split; do not mix train and test. Document whether values are from native PyTorch, ONNX Runtime, TensorRT or another backend.

### Occupancy recognition
Report:
- Macro-F1 (primary if prescribed by MetaPKLot protocol)
- Accuracy (secondary only)
- Precision/recall/F1 per class
- Confusion matrix
- FLOPs per parking spot inference, method used to estimate FLOPs
- Per-dataset and LODO average; report each fold and mean/std
- Class imbalance and sample counts

### Tracking
Only report IDF1, HOTA, MOTA, ID switches, etc. if ground-truth track identities and compatible evaluation are available. Document evaluator version and matching thresholds.

### Dwell time
Report MAE/RMSE and any paper-defined metrics only when timestamps and persistent identity ground truth exist. Define event start/end precisely; report sample count, invalid/excluded sequences, censoring and missing-entry/exit handling. Don't compute dwell time from shuffled still images.

### Parking-spot extraction
Report AP@[.50:.95] and AP50 only using official geometric evaluation (polygon/rotated box matching as defined in the paper/challenge). State representation, matching thresholds and whether predictions are rectangles or polygons.

### Benchmark methodology
- Distinguish model inference latency from full pipeline end-to-end latency.
- Include image decode, resize/normalize, transfer, inference, postprocess, tracking and association as separate stages where possible.
- Warmup before timing; fixed batch=1 for real-time use unless another batch size is explicitly studied.
- Use repeated runs and report median and p90/p95; report mean/std too where useful.
- Use monotonic high-resolution timer.
- Record exact command, config, Git commit, dataset split, model SHA-256, runtime versions, backend, resolution, dtype, power mode, temperature and thermal throttling status.
- Control input and concurrency; measure stable interval long enough; note dropped frames and queue policy.
- Record CPU/GPU/RAM and power only via validated instruments. If power measurement is unavailable, state unavailable; don't estimate.
- Avoid claiming real-time from isolated engine QPS. Report achieved end-to-end FPS and latency.
- Separate Windows host, Jetson Nano and any other platform into independent tables.
- Include repeatability and uncertainty; no cherry-picked best run.

### Historical TensorRT result
Attempt to trace the old 320x320 FP16 ~61 QPS / 16.27 ms result to raw output, device and script. If no adequate provenance exists, put it in a `historical_unverified` section only, not in current headline metrics.

## Phase 8 — Novelty and technical comparison

Create a comparison matrix between this project and:
- MetaPKLot challenge baselines (all three tasks, when implemented/comparable).
- YOLOv5n and YOLOv8n model baselines.
- Relevant parking occupancy / dwell-time / parking-space extraction literature found by literature agent.
- Edge hardware/runtime conditions when directly comparable.

Compare technical characteristics such as:
- Task coverage
- Dataset/splits and domain generalization
- Model architecture and parameter/FLOP count
- Input resolution
- Runtime/backend (PyTorch/ONNX/TensorRT)
- Precision mode supported
- Detection/classification/extraction metric
- FPS / throughput and latency definition
- Memory/power/energy measurement
- Temporal association and dwell-time handling
- Hardware platform
- Reproducibility and open artifacts

A result from different hardware or different tasks is contextual, not a direct win/loss. Use explicit `DIRECT`, `PARTIAL`, `CONTEXT_ONLY`, `NOT_COMPARABLE` labels.

Novelty direction candidates (only investigate, never assume implemented):
- Resource-aware adaptive inference (resolution/model/FPS selection based on system load or scene dynamics).
- Lightweight temporal state management combining detection, association and parking-event semantics.
- Hybrid edge/host processing with compact structured-event offload rather than raw video streaming.
- Accuracy/latency/memory trade-off under Jetson Nano constraints.

For each candidate, establish prior-art overlap and require ablation: fixed vs adaptive resolution; model-only vs tracking/state; edge-only vs split processing; different inference intervals. If no experiments support the claim, mark it as future work.

## Phase 9 — Tests, quality gates and acceptance

At minimum:
- Unit tests for data contracts, annotation parsing, coordinate conversions, IoU, matching, occupancy state transitions, dwell-time calculations, event rules, metric computations and run serialization.
- Integration tests for one tiny fixture per supported task.
- Dataset integrity tests: missing images/annotations, duplicate IDs, timestamps, invalid polygons/boxes, split leakage.
- Golden tests for metrics with hand-computable examples.
- Smoke test of dashboard with no real dataset and with a fixture run.
- CLI help checks; configuration validation.
- Lint/typecheck/format checks where existing stack supports them.
- Test that dashboard refuses to calculate accuracy without ground truth.
- Test that synthetic fixtures are visibly marked `SYNTHETIC_TEST_FIXTURE`.
- Test output artifacts do not include secrets or raw licensed data.

Run all tests possible on Windows. Run Jetson-specific tests only when SSH/device conditions permit. Clearly separate passing, skipped, blocked and not applicable.

No fake CI pass. Capture exact commands and exit codes in `reports/quality/`.

## Phase 10 — Documentation and user experience

Rewrite the README only after consolidating truth from code and evidence. It must include:
- Research objective and honest contribution statement.
- Supported tasks and current implementation status.
- Architecture diagram.
- Prerequisites and tested Windows install/run steps.
- Jetson setup and SSH validation steps.
- Dataset acquisition and license rules.
- One-command local dashboard start.
- Reproduction commands for train/evaluate/benchmark.
- Metrics glossary and benchmark methodology.
- Results table sourced from run artifacts.
- Literature comparison with citations.
- Limitations, missing data, blockers and future work.

Add `AGENTS.md` with repository conventions, environment boundaries, test commands and safety rules. Add/update `SPEC.md` with final requirements and acceptance criteria. Add `CHANGELOG.md` if appropriate.

## Phase 11 — Git hygiene, review and push

Before staging:
- Review complete diff, `git status`, file sizes and `git check-ignore -v`.
- Verify no datasets, videos, raw camera footage, secrets, virtual environments, caches, model binaries, engines, build artifacts or unlicensed annotations are staged.
- Run secret scanning if locally available; inspect likely credential patterns manually without printing them.
- Confirm all migrated sources have provenance records.
- Confirm generated benchmark numbers link to raw logs/config and are not invented.

Commit coherent changes to the dedicated branch. Push that branch to origin. Open a PR into `main` with:
- Scope and rationale
- Source inventory/migration summary
- What is implemented vs blocked
- Tests and exact commands
- Dashboard launch instructions
- Benchmark result evidence
- Jetson SSH/device audit status
- License and data handling notes
- Novelty status and limitations

Do not merge PR unless explicitly instructed. Do not push to `main`, force push, rewrite public history or overwrite existing tracked data.

## Main-agent operating rules

- Continue useful local tasks even if SSH or dataset access is unavailable.
- Do not ask the user repeated questions; infer only safe details and document uncertainty.
- Do not wait for subagents indefinitely. Set bounded tasks and continue with partial results.
- Keep main context compact: delegate file-by-file audits and return summaries with paths/hashes.
- Never make up files, results, citations, paper numbers or device facts.
- Never download huge datasets/models automatically; obtain a manifest and ask for explicit authorization before large acquisition.
- Do not change Jetson system configuration.
- Preserve all user work and source folders.
- Any potentially destructive or externally visible operation must be reviewed before execution. A branch push and PR are allowed after validation; merging is not.

## Final response format

Return a concise but complete execution report:
1. What was recovered and consolidated (source roots, counts, hashes, key artifacts).
2. Final repository architecture.
3. Local launch command and URL.
4. Metrics actually available, exact results, dataset/split and evidence location.
5. Benchmarks actually run, device/runtime and methodology.
6. Paper comparison and direct-vs-context-only status.
7. Novelty assessment: supported / partial / future work.
8. Jetson SSH status and exact verified hardware/software state (or blocker).
9. Tests/quality gates: pass/fail/skip/block with commands.
10. Git branch, commit SHA, push status and PR URL.
11. Remaining blockers and the next highest-value action.

Start now with Phase 0, spawn specialist agents and inspect the repository. Do not jump into coding before the source inventory and audit are available.
