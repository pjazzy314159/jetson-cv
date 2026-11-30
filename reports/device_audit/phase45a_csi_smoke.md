# Phase 4.5A — Nano CSI capture smoke test (evidence)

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
