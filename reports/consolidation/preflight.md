# Preflight — Jetson CV Research Consolidation

Date (UTC): 2026-11-23
Branch: `research/consolidation-20261123` (based on `main` @ c14c8ac)
Workspace: `E:\LAB\jetson-cv` — confirmed.

## Git baseline
- `git status`: clean tree except untracked spec files (`00_MASTER_PROMPT.md`, `01_SPEC.md`,
  `02_AGENT_PLAYBOOK.md`, `03_RESEARCH_AND_METRICS_SPEC.md`, `04_DATA_AND_GIT_POLICY.md`,
  `05_ACCEPTANCE_CHECKLIST.md`), untracked `lesson/3. track_bar.py`, untracked `pytorch/`,
  untracked `reports/`.
- No user modifications to tracked files. No stash/reset/clean performed.
- HEAD: c14c8ac `tssample 640` (same as `origin/main`).
- **Remote discrepancy (must resolve before push):** `origin` fetch/push URL is
  `https://github.com/pjazzy314159/thesis.git`, NOT `https://github.com/pjazzy314159/jetson-cv`
  as stated in the task brief. No push performed. Push target / PR base to be confirmed
  with user before any push.
- `git config --global --add safe.directory E:/LAB/jetson-cv` applied (Windows ownership guard).

## Source roots (read-only inspection, nothing moved/deleted)
- `D:\research-data\reflective_mvs` — exists. Top level: `archives/`, `logs/`, `subsets/`.
  `logs/`: `download.log`, `ground_truth_inventory.txt`, `ground_truth_tar_errors.txt`.
  `archives/`: `blender_LDR.tar.gz.part`, `ground_truth.tar.gz`, `SampleSet.zip.part`.
  `subsets/`: empty at top level. Deeper inventory pending (large binaries not hashed yet).
- `D:\credit_submission\parking_thesis_credit_20261016` — exists. Well-organized prior
  credit submission with `MANIFEST.csv` (sha256 per row), `README.md`, `REPORT_FOR_PROFESSOR.txt`,
  `JETSON_INVENTORY.txt`, `LAPTOP_INVENTORY.txt`, `evidence/`, `jetson_nano/`, `laptop/`.
  `laptop/`: `docs/` (THESIS.md, REPO_README.md, PLAN.md, RESEARCH_GAP.md),
  `research/` (literature-matrix, dataset-matrix, candidate-comparison, data-audit,
  jetson-feasibility/optimization reports, CNR/PKLot audit JSONs), `experiments/`
  (adaptive-frame-sampling, jetson-feasibility, jetson-optimization incl. `cls_full.onnx`,
  `cls_full_dyn.onnx`, `nano_power.py`, `power_*.log`, parity `.bin` files),
  `models/` (`cls_full.pt`, `cls_small.pt`), `scripts/audit/` (audit_cnrext/pklot/splits,
  inspect_*, jetson_inventory.sh).
- Existing repo: `app.py` (Flask CSI-camera MJPEG streamer only), `practice.py`/`practice.ipynb`
  (camera previews), `lesson/` (OpenCV CSI demos), `pytorch/` (FashionMNIST coursework),
  `data/` (3 unlabelled PNGs), `docs/` (Jetson setup notes; `path2.md` referenced but absent),
  `document_for_course/` (thesis admin forms — untouched), `experiment/1. testing.ipynb` (empty).

## Jetson device audit (non-destructive, BatchMode SSH)
- Aliases found in `~/.ssh/config`: `jetson-home` (192.168.0.109, timeout — different network),
  `jetson-ts` (100.69.65.122, user `pjazzy`).
- `jetson-ts`: **SSH OK** (`echo JETSON_SSH_OK`, exit 0). No config/keys modified.
- Verified identity (live measurement, 2026-11-23):
  - `Linux mattng 4.9.253-tegra #1 SMP PREEMPT ... aarch64`
  - L4T R32 revision 6.1 (`nvidia-l4t-core 32.6.1`), board `t210ref` (Jetson Nano)
  - Ubuntu 18.04.6 LTS, Python 3.6.9 (`/usr/bin/python3`), system clock +0200 2026-11-23
  - RAM 3.9 GB (2.1 GB free at sample), disk `/dev/mmcblk0p1` 59 GB (67% used)
  - `cuda-cudart-10-2 10.2.300-1`, `libcudnn8 8.2.1.32-1+cuda10.2`,
    `libnvinfer8 8.0.1-1+cuda10.2`, `python3-libnvinfer 8.0.1`, `tensorrt 8.0.1.6`
  - `nvcc`: not on PATH (expected on Nano runtime image)
  - Python pkgs: torch **1.10.0** (cuda=True), torchvision **MISSING**,
    cv2 **4.1.1**, tensorrt **8.0.1.6**, numpy **1.13.3**, ultralytics **MISSING**
    (note: brief hypothesized torch 1.7.0a0 — actual is 1.10.0; do not assume old values)
- Jetson project artifacts (home dir, live): `cls_full_dyn.onnx`, `cls_full.onnx(.data)`,
  `cls_full.pt`, `cls_small_fp32.engine`, `cls_small.onnx(.data)`, `cls_small.pt`,
  `work_opt_{dyn4,fp16,fp32,int8}.engine`, `work_par_{dyn,fp16,fp32,int8}.bin`,
  `work_times_b*.json`, `nano_{e2e,memrun,power,predict,replay}.py`, `train_small.py`,
  `frozen_full.json`, `full_days.json`, `subset.json`, `spot/`, `spotfull/`,
  `batch{1-4}.bin`, `parity_in.bin`, `~/Projects/thesis/` (yolov5, yolov5-v6.0, yolov8n.pt).
- Raw evidence saved: `reports/device_audit/raw/work_times_b1.json` (TensorRT per-iter
  timings; steady-state ~1.0 ms compute for the occupancy classifier engine under test —
  NOT a YOLO result), `reports/device_audit/raw/jetson_subset.json` (CNR-EXT time-series
  replay manifest), `reports/device_audit/raw/vercheck.py` (version probe script).
  Secrets redacted; no device files modified; no installs/reboots.

## Key recovered result (from credit submission README, to be re-verified from logs)
- Change-triggered occupancy classification with hysteresis + periodic audit:
  CNR-EXT 18,982 obs F1 0.9912 vs 0.9914 always-on, **50.9% fewer invocations**;
  PKLot 37,617 obs F1 0.9345 with 62–77% fewer invocations. Primary evals in PyTorch;
  TensorRT reported separately. Status: `historical, re-verify from experiment logs`
  — NOT promoted to current headline until replay scripts + raw logs re-run.

## Subagent status
- Agent B (code audit): COMPLETE — app.py is camera-only; no parking pipeline; no tests;
  requirements nonportable; import-time camera blocks Windows use.
- Agent E (test design): PARTIAL (design complete, execution blocked on pytest/deps/contracts).
- Agent C (device audit): COMPLETE via main-agent direct collection (subagent infra hit TPM limits).
- Agents A (source inventory), D (literature), F (dashboard): subagent calls hit provider
  rate/tool_choice limits — covered by main-agent direct inventory above; literature and
  dashboard design continue as main-agent tasks with bounded follow-ups.

## Next actions
1. Finish bounded inventory CSV (this dir: `reports/consolidation/source_inventory.csv`).
2. Commit: docs roadmap + preflight + inventory (this milestone).
3. Re-verify credit-submission experiment logs (replay outputs, power logs) read-only.
4. Implement `src/jetson_cv/` evaluation contracts + metrics with synthetic golden tests;
   dashboard from stored run records; honest NOT MEASURED states.
