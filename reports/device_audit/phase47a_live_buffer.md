# Phase 4.7A — Continuous CSI acquisition + bounded frame handoff (Nano evidence)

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
