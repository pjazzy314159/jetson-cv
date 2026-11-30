# Phase 4.4C — Controlled Jetson provisioning and bounded conformance (evidence)

- Tested commit: `78e3dfb790b7a852ecfdda0c4fe0ef9889784f0d` (local `main` ==
  `origin/main` == feature branch at provisioning time).
- Bundle: `jetson-cv-78e3dfb.bundle`, 8,334,310 bytes,
  SHA-256 `ecb83ba52986d3a518313812339fd920cc2cb5814d758502dcad5c1ede9e5ee4`
  (host and device identical). Bundle holds only committed `main` history
  (HEAD `refs/heads/main` = tested SHA); no weights, engines, secrets, or
  untracked files (largest tracked blobs are ~2.8 MB committed PNG/JSON
  research artifacts).
- Device clone: `<device-home>/jetson-cv-conformance-78e3dfb`, checked out
  detached at `78e3dfb790b7a852ecfdda0c4fe0ef9889784f0d`,
  `git status --porcelain` clean before and after the run. Required files
  present: `reports/consolidation/phase43_nano_conformance.py`,
  `src/jetson_cv/runtime/b2.py`, `src/jetson_cv/runtime/smallcnn.py`.
  Bundle retained at `<device-home>/jetson-cv-78e3dfb.bundle` for provenance.
  Original paths (`cls_full.pt`, `nano_replay.py`, manifests, `spotfull`)
  untouched. Note: `git bundle verify` on the Nano's git 2.17.1 aborts with
  `BUG: environment.c:183` outside a repository (old-git quirk); integrity
  was instead established by matching SHA-256 plus `bundle list-heads` and a
  successful clone (pack checksums validated on clone).

## Device inventory (observed)

- Access via authenticated SSH access to the Jetson device.
- Board `NVIDIA Jetson Nano Developer Kit`; compatible
  `nvidia,p3449-0000-a02+p3448-0000-a02` (A02 module + carrier);
  L4T R32.6.1 (`t210ref`); Ubuntu 18.04.6; kernel `4.9.253-tegra` aarch64;
  MemTotal 4,059,296 kB (~4 GB class).
- Python 3.6.9 (`python3.6` = `python3`); torch 1.10.0, CUDA build 10.2,
  `torch.cuda.is_available()` True; OpenCV 4.1.1; NumPy 1.13.3;
  TensorRT 8.0.1.6; cuDNN 8201; GPU `NVIDIA Tegra X1`.

## Prerequisites (read-only, all passed before inference)

| Check | Expected | Actual | Result |
|---|---|---|---|
| `<device-home>/cls_full.pt` SHA-256 | `427ddc08…abb31dc` | exact match | PASS |
| `<device-home>/nano_replay.py` SHA-256 | `897edc49…e363303` | exact match | PASS |
| `frozen_full.json` `thr` / `audit` | `12.0` / `8` | `12.0` / `8` | PASS |
| `<device-home>/full_days.json` SHA-256 | forensic `3d581a49…dbdc1f0` | exact match | PASS |
| `frozen_full.json` SHA-256 | forensic `d3f4bfa…9736e8b` | exact match | PASS |
| `SPOT=<device-home>/spotfull` readable | 18,982 files | 18,982 files | PASS |

## Amended selection via the provisioned harness (helpers only, no inference)

`validate_frozen_config` → True. `select_samples(manifest, 9)`:

| Sequence | Manifest key | `sequence_index` | Selected |
|---|---|---:|---:|
| 0 | `2015-11-20\|01\|184` | 0 | 9 |
| 1 | `2015-11-20\|01\|185` | 1 | 9 |

Total `count_selected_observations` = **18**. Labels: seq 0
`[1,1,1,1,1,0,0,0,0]`; seq 1 `[0,0,0,0,0,0,0,0,0]` — matches the 4.4A
preflight record. Boundaries: `O_2015-11-20_07.10_C01_184.jpg` →
`O_2015-11-20_11.10_C01_184.jpg`; same for `185`. Helpers imported no ML
modules and loaded no model.

## Crop verification: 18/18

All 18 selected relative paths exist under `<device-home>/spotfull` and each
decodes via the existing OpenCV (`cv2.imread(...) is not None`), read one at
a time with results released immediately. Missing: 0. Unreadable: 0. No
substitution performed.

## Execution (exactly once)

```bash
cd <device-home>/jetson-cv-conformance-78e3dfb
PYTHONPATH=<device-home>/jetson-cv-conformance-78e3dfb/src \
SPOT=<device-home>/spotfull \
python3.6 reports/consolidation/phase43_nano_conformance.py --limit 9
```

- Host start: 2026-11-25T13:06:16+02:00; host end: 2026-11-25T13:07:19+02:00
  (~63 s on device).
- Remote exit code: **0**. Stderr: **empty** (no `phase44c_stderr.txt`
  artifact created, per protocol).
- Stdout: complete JSON in `reports/device_audit/phase44c_conformance.json`
  (UTF-8; SHA-256
  `372c2b39265f0d78ff3122798a62cc82a062bf74788a7641013e1d17563eabd9`).
- No logs or result files were written to the Nano; device repo clean after
  the run.

Procedural note: a first capture attempt misused PowerShell `--%` (the whole
line, including local redirections, was sent to the remote shell). The remote
`cd` failed with `too many arguments`; the harness never started (0-byte
stdout, only the `cd` error on stderr). The two stray zero-content files it
created in `<device-home>` (`:TEMPphase44c_*.txt/json`) were inspected and
immediately deleted, restoring the device to bundle + isolated repo only.
The run documented above is the single authorized execution; nothing was
rerun, retried, or tuned.

## Harness JSON summary

- `status`: **PASS**; `match`: true; `limit`: 9; `error`: null.
- Selected 18, compared 28 (dataset 18/18 + audit-control 10/10), failed 0.
- Weight/reference SHA `match`: true/true (hashes as above).
- Config `thr` 12.0 / `audit` 8; manifest/config SHAs as above.
- Environment: board R32.6.1 string, python 3.6.9, torch 1.10.0,
  `cuda_available` true, cv2 4.1.1, numpy 1.13.3.
- Sequences: index 0 and 1, 9 observations each, every observation `pass`.
- Audit control: length 10 from
  `OVERCAST/2015-11-20/camera1/O_2015-11-20_07.10_C01_184.jpg`, pass, not
  aborted, no error.

## Verdict: PASS (bounded device-side parity)

All 18 required dataset comparisons and all 10 audit-control comparisons
executed and matched (signals, tensors, predictions, invocations, states,
change scores, reasons, audit counters). This establishes parity only for the
exact sample, model, configuration, runtime, and environment above. It does
not establish general accuracy, F1, live-camera performance, FPS, energy
efficiency, or deployment readiness.
