# Live B2 runtime preflight (READ-ONLY audit, 2026-11-23)

Scope: prepare the first live B2 baseline. No runtime code written, no device
configuration changed, no camera stream started, no frames captured. All
Jetson access was read-only SSH (`jetson-ts`) plus static file inspection.

## 1. Frozen B2 policy (from source, verified against v3 evidence)

Source: `src/jetson_cv/replay/_policies_vendored.py::run_policy`
(vendored from credit `policies.py`, SHA-256 match on file record) and
on-device mirror `nano_replay.py::run_policy` (logic identical by inspection;
Nano uses cv2 instead of PIL for the signal).

- Input: per-space observation `(ts, img, label)`, chronological caller order.
  `img` is a per-space CROP (PIL image laptop / BGR array Nano), not a frame.
- Change signal: grayscale 32x32 (`L` + BILINEAR resize / cv2 BGR2GRAY +
  INTER_LINEAR resize), float32, mean absolute difference against the last
  CLASSIFIED crop (not the last frame). No normalization (0-255 scale).
  Computed on EVERY observation, including non-invoked ones.
- B2 trigger: classify iff `d > thr` (frozen `thr: 12.0`). No hysteresis,
  no stabilization counter (those are P1-only).
- Periodic audit: `since_audit` increments per observation; B2 classifies iff
  `since_audit >= audit` (frozen `audit: 8`), then resets. Any classification
  also resets the counter.
- First observation (`i == 0`) is always classified (R5 identical initial
  states). `state` starts as None; never None in practice because obs 0 classifies.
- State update: on classify, `state = pred`, `last_crop = current signal`.
  Otherwise both retained.
- Missing-frame/invalid-input behavior: NONE — caller must supply a dense
  chronological sequence; corrupt images raise in PIL/cv2 (no guard);
  timestamps are carried but never used in decisions (order = list position).
- PIL-vs-cv2 resize/grayscale numerics are NOT bit-identical; small trigger
  differences are expected (consistent with laptop-vs-Nano B2 path agreement
  58.6% in `compare_decisions.py`). VERIFIED.
- Frozen config (`~/frozen_full.json`, sha256 `d3f4bfaf...`, matches v3):
  `{period:4, thr:12.0, thr_hi:14.0, thr_lo:8.0, ns:1, audit:8,
  audit_init:8, audit_min:2, audit_max:8}`. Do not tune.

## 2. Hardware/software readiness (live, read-only, 2026-11-23)

| Item | State | Evidence |
|---|---|---|
| Board | Jetson Nano A02 (t210ref), 4 GB RAM (3964 MB) | `uname`, `/etc/nv_tegra_release` R32.6.1 |
| OS / Python | Ubuntu 18.04, Python 3.6.9 | `os-release`, `python3 --version` |
| Power / thermal | MAXN, 40.0 C at idle | `nvpmodel -q`, thermal_zone0 |
| Memory / disk | 2144 MB free, 20 GB free (67% used) | `free`, `df` |
| CUDA / cuDNN / TRT | 10.2.300-1 / 8.2.1.32 / 8.0.1.6 | `dpkg-query` live |
| torch / cv2 / numpy | torch 1.10.0 cuda=True / cv2 4.1.1 / numpy 1.13.3 | `/tmp/probe_stack.py` run (no install) |
| GStreamer | 1.14.5, `libgstnvarguscamerasrc.so` present | plugin dir listing (static) |
| Camera | `/dev/video0` node present; sensor type and stream NOT tested (static only — stream start explicitly out of scope) | `ls /dev/video*` |
| Argus daemon | NOT VERIFIED (service inspection skipped as non-essential) | — |

## 3. Camera pipeline (`app.py`, static only — never imported or executed)

- Flask MJPEG streamer; `Camera()` constructed AT IMPORT (Jetson-only,
  breaks Windows import). GStreamer pipeline: `nvarguscamerasrc sensor-id=0`,
  1280x720@30, flip-method 0, BGRx convert, appsink drop=1.
- Assumptions: CSI sensor 0 present and idle; fixed resolution/fps; no ROI,
  no inference, no reconnect logic (failed reads just sleep), no
  backpressure accounting. Cannot be reused as-is for a frame source:
  needs a lazy, injectable frame-source interface (planned, not implemented).
- No ROI definitions exist anywhere in repo or on device (spot/spotfull are
  pre-cropped patches, not polygons). No camera calibration found.

## 4. Model artifact verification (hashes re-checked live, 2026-11-23)

- `~/cls_full.pt` sha256 `427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc` — MATCHES v3 provenance. Present, unchanged.
- `~/frozen_full.json` sha256 `d3f4bfaf...` — MATCHES. `~/full_days.json` `3d581a49...` — MATCHES.
- `~/nano_replay.py` sha256 `897edc49...` — matches credit MANIFEST (unmodified mirror).
- SmallCNN input contract (from `nano_replay.py` main): BGR crop → RGB →
  resize 128x128 → float32/255 → NCHW batch=1 → CUDA → argmax. CPU fallback
  exists in code but Nano ran CUDA.
- No weights copied to/from the device in this phase. Engine files
  (`work_opt_*`) remain NOT VERIFIED (build provenance unknown).

## 5. ROI and runtime inputs (all BLOCKED or missing)

- ROI representation: NONE. Required: per-space polygons/rotated boxes in
  frame coordinates + camera id + validation ranges. Not derivable from
  CNR-EXT patch filenames (crops, no frame geometry).
- Calibration: none found. Validation method: visual overlay review on live
  frames (needs stream — future phase).
- Manual input still required: ROI polygons for the deployment camera,
  stream source selection, audit/threshold confirmation (frozen values reused,
  not retuned).

## 6. Proposed runtime architecture (minimal, planned — not built)

```
CSI/video source -> frame buffer -> ROI cropper -> per-slot signal (32x32)
  -> B2 scheduler (frozen thr/audit) -> SmallCNN (batch=1, CUDA)
  -> per-slot state store -> periodic audit -> event log + telemetry
  -> local monitoring (extend Flask workbench; no new web stack)
```

- Frame-source interface with replay/video-file adapter (deterministic Windows
  tests) and lazy-import Jetson CSI adapter. Never import CSI/GStreamer at
  module load on Windows.
- Telemetry per frame/obs: captured, dropped, per-slot invocations,
  trigger-processing ms, classifier-only ms, end-to-end ms, queue depth,
  backlog, memory + temperature where available. No QPS-as-FPS; no energy claims.
- Event log: structured per-slot transitions with timestamps + config hash.

## 7. Python 3.6.9 compatibility risks

Nano is Python 3.6: no walrus operator, no `dataclasses` stdlib, no
`statistics.quantiles`, f-strings OK, `pathlib` OK, `asyncio` older semantics.
Live code must be written to 3.6-compatible syntax and stdlib-only (+numpy,
cv2, torch already on device). Shared `src/jetson_cv` currently uses 3.8+-
safe constructs only by accident — pin a 3.6 smoke import check before reuse.

## 8. Implementation sequence (Phase 4.1 proposal)

1. Frame-source interface + replay/video adapter (Windows-tested).
2. ROI config schema + validation (no live camera needed).
3. B2 live scheduler port (frozen logic, lazy imports, 3.6-compatible).
4. SmallCNN loader (verified weights hash at startup) + CUDA path.
5. Per-slot state + audit + structured events.
6. Telemetry + clean shutdown.
7. Controlled B0/B2 live comparison on recorded video (NOT the held-out test set).
8. Demo + reproducibility package.

## 9. Test strategy

- Unit: signal math, scheduler decisions, state machine, config validation
  (existing golden tests extend naturally; add 3.6-syntax CI check).
- Integration: deterministic video-file adapter replay vs recorded decisions.
- Jetson (SSH, read-only-safe): import-on-target smoke test, hash check,
  offline crop replay; live stream tests only with explicit approval.

## 10. Explicit blockers / decisions for the user

- BLOCKED: ROI polygons for the deployment camera (needs manual annotation).
- BLOCKED: live CSI validation (needs approved stream test, not done here).
- NOT VERIFIED: Argus daemon state, sensor model, engine provenance.
- Decision needed: which camera/scene is the live target (affects ROI + validation).
- Decision needed: power/thermal instrumentation scope (currently None).
- Do NOT retune thr/audit on the held-out full test; reuse frozen values.

Status labels: hardware/software facts above are VERIFIED (live read-only) or
OBSERVED as noted; camera stream capability is NOT VERIFIED; ROI/Argus/engine
items are BLOCKED or NOT VERIFIED; the architecture is PROPOSED.
