# Historical Jetson device-validation evidence

This file consolidates the bounded Jetson checks performed in earlier phases. These are historical, revision-specific measurements; they do not prove that the current Phase 5.0 checkout ran the same end-to-end session.

## Contents
- [phase44c_preflight](#phase44c-preflight)
- [phase45a_csi_smoke](#phase45a-csi-smoke)
- [phase47a_live_buffer](#phase47a-live-buffer)

---

<a id="phase44c-preflight"></a>
## Phase 4.4C — Controlled Jetson provisioning and bounded conformance (evidence)

_Source: `reports/device_audit/phase44c_preflight.md`; original evidence section retained._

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

---

<a id="phase45a-csi-smoke"></a>
## Phase 4.5A — Nano CSI capture smoke test (evidence)

_Source: `reports/device_audit/phase45a_csi_smoke.md`; original evidence section retained._

- Date: 2026-11-25. Device: Jetson Nano A02 via authenticated SSH access.
- Provisioned revision: `0686f9d0c123c8493cd9443e493f7ed4e8b41174`
  (branch `research/phase45a-csi-frame-source`), isolated directory
  `<device-home>/jetson-cv-csi-0686f9d`, detached HEAD, clean tree.
  Bundle `<device-home>/jetson-cv-0686f9d.bundle` (8,350,444 bytes, SHA-256
  `764a6754df393d3a264439a168d3ba475c2ae3c16ba96bb425d3557889767ae6`,
  verified equal on host and device).
- Preflight: L4T R32.6.1; `nvarguscamerasrc` 1.0.0 present;
  OpenCV 4.1.1 with GStreamer YES (1.14.5); `/dev/video0` present;
  `nvargus-daemon` active; dmesg shows `imx219 6-0010` bound to VI/nvcsi.
- Command (single run, no retry; script piped via stdin, no device files
  written; JSON summary in `reports/device_audit/phase45a_csi_smoke.json`):

```text
CsiCameraFrameSource()  # defaults: sensor 0, 1280x720 capture/display, 30 fps
open(); read() x30 with per-frame validation; close()
```

- Pipeline: `nvarguscamerasrc sensor-id=0 !
  video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 !
  nvvidconv flip-method=0 ! video/x-raw, width=1280, height=720,
  format=BGRx ! videoconvert ! video/x-raw, format=BGR !
  appsink max-buffers=1 drop=true sync=false`
- Remote exit code: **0**. Host wall time 14:20:12→14:20:15+02:00
  (device capture 2.35 s). Stderr: one benign OpenCV GStreamer warning
  (`Cannot query video position`, expected on live pipelines; the adapter
  never queries position).

## Result: PASS (capture smoke test, 30 frames)

| Check | Result |
|---|---|
| Camera opens (`is_open`) | true |
| 30 frames decoded | 30/30 |
| BGR `uint8`, 720x1280 | true / true |
| Indices exactly 0–29 | true |
| `capture_timestamp` finite + monotonic | true |
| `source_timestamp` all `None` (nothing fabricated) | true |
| Clean close, read-after-close raises `FrameSourceClosedError` | true / true |
| No stale frame returned | true (read path has no frame cache) |
| Device repo clean after run, no device files written | confirmed |

Argus log confirms a real sensor capture (IMX219 modes enumerated, camera
index 0, mode 5 = 1280x720, `Starting repeat capture requests`,
`Cleaning up` / `Done Success`).

This is a bounded capture smoke test only. It establishes that the adapter
opens the Nano CSI camera and yields valid frames with the contracted
lifecycle behavior. It does not establish FPS, latency, power, ROI
extraction, B2 live inference, or deployment readiness.

---

<a id="phase47a-live-buffer"></a>
## Phase 4.7A — Continuous CSI acquisition + bounded frame handoff (Nano evidence)

_Source: `reports/device_audit/phase47a_live_buffer.md`; original evidence section retained._

- Date: 2026-11-26. Device: Jetson Nano A02 via authenticated SSH access.
- Provisioned revision: `95839a0fe8f7f67f61b608e285344d7dcf2a0e8f` (branch
  `research/phase47a-csi-live-buffer`), isolated directory
  `<device-home>/jetson-cv-live-95839a0`, clean tree before and after; no image
  files were written and no project file was modified.
- Bundle `<device-home>/jetson-cv-95839a0.bundle`: 8,451,762 bytes,
  SHA-256 `f692d1a276a11ee4c4fc07dfe85d70445f27cbedff326402653c2f970de5b006`
  (host and device identical).
- Script SHA-256 (LF-normalised): `f581d8259ece913eb51d5e69344bfc5e8e0aa6a1
  17efc4dee521251ca7c3653b` for `tools/csi_live_smoke.py`, matching the host
  copy byte for byte.

## Device preflight

- `NVIDIA Jetson Nano Developer Kit`, L4T `# R32 (release), REVISION: 6.1,
  BOARD: t210ref, EABI: aarch64`.
- Python 3.6.9; OpenCV 4.1.1 with GStreamer support (`YES`).
- IMX219 CSI sensor present (`nvarguscamerasrc`, camera index 0, mode 5 =
  1280×720), Argus enumerated its sensor modes during both runs.
- The camera is **not** mounted in a deployment position; this run verifies
  continuous acquisition and handoff only, not parking-space recognition.

## Run 1 — fast consumer (`--frames 300 --consumer-delay-ms 0`)

Exit code **0**. Reported `status: PASS`.

| Metric | Value |
|---|---|
| frames acquired | 301 (target 300; the loop stops one frame after the snapshot shows the target) |
| frames consumed | 301 |
| frames overwritten | 0 |
| buffer max depth | 1 |
| read failures | 0 |
| elapsed (process) | 11.89 s |
| elapsed (worker) | 10.17 s |
| capture interval mean | 0.033264 s |
| capture interval min | 0.018086 s |
| capture interval max | 0.035657 s |
| intervals measured | 300 |
| last frame index | 300 |
| stop timed out | false |
| stopped cleanly | true |

Intervals come from the source's monotonic `capture_timestamp` deltas — not from
the nominal 30 fps pipeline setting (the actual device negotiated mode 5 at
120 fps, which the harness deliberately does not convert into an FPS claim).

## Run 2 — deliberately slow consumer (`--frames 300 --consumer-delay-ms 60`)

Exit code **0**. Reported `status: PASS`.

| Metric | Value |
|---|---|
| frames acquired | 302 |
| frames consumed | 167 |
| frames overwritten | 135 |
| buffer max depth | 1 |
| buffer depth at end | 0 (pending frame drained) |
| read failures | 0 |
| elapsed (process) | 11.23 s |
| capture interval mean | 0.033289 s |
| capture interval min | 0.023899 s |
| capture interval max | 0.037352 s |
| stop timed out | false |
| stopped cleanly | true |

Accounting identity holds: `consumed + overwritten = 167 + 135 = 302 =
acquired`. The mailbox never held more than one frame, so a slow consumer saw
the newest frame instead of a growing backlog.

## What this establishes

Continuous acquisition beyond the earlier 30-frame smoke test, with a bounded
single-slot handoff, measured overwrite behaviour, correct accounting, clean
shutdown, and no read failures, on the real IMX219 sensor.

## What this does not establish

No ROI configuration, no parking-space recognition, no B2 or SmallCNN
inference, no FPS/throughput claim for a deployed system, no power or energy
measurement, and no claim that the camera is mounted for deployment.
