# Live B2 runtime preflight (READ-ONLY audit, 2026-11-23)

Scope: prepare the first live B2 baseline. No runtime code written, no device
configuration changed, no camera stream started, no frames captured. All
Jetson access was read-only SSH plus static file inspection.

## 1. Frozen B2 policy (from source, verified against v3 evidence)

Source: `src/jetson_cv/replay/_policies_vendored.py::run_policy`
(vendored from credit `policies.py`, SHA-256 match on file record) and
on-device mirror `nano_replay.py::run_policy` (logic identical by inspection;
Nano uses cv2 instead of PIL for the signal). The on-device source is
hash-verified against the committed snapshot
`reports/device_audit/raw/nano_replay.py` (see §4).

- Input: per-space observation `(ts, img, label)`, chronological caller order.
  `img` is a per-space CROP (PIL image laptop / BGR array Nano), not a frame.
- Change signal: grayscale 32x32 — laptop `img.convert("L").resize((32, 32))`
  with **no `resample` argument**; Nano `cv2.cvtColor(bgr, COLOR_BGR2GRAY)` +
  `cv2.resize((32, 32))` with no interpolation argument (cv2 default
  `INTER_LINEAR`). Float32, mean absolute difference against the last
  CLASSIFIED crop (not the last frame). No normalization (0-255 scale).
  Computed on EVERY observation, including non-invoked ones. The PIL filter is
  therefore Pillow's version-dependent default, **not BILINEAR**; the exact
  historical version is NOT_VERIFIED (see §1.1).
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
- PIL-vs-cv2 grayscale and resize numerics are NOT bit-identical, so gated
  paths diverge substantially; see §1.1 for the quantified agreement and its
  reproducibility status. Do not read the laptop↔Nano figure as a small
  difference. VERIFIED (recomputed).
- Frozen config (`~/frozen_full.json`, sha256 `d3f4bfaf...`, matches v3):
  `{period:4, thr:12.0, thr_hi:14.0, thr_lo:8.0, ns:1, audit:8,
  audit_init:8, audit_min:2, audit_max:8}`. Do not tune.

### 1.1 Signal implementation differences and reproducibility risks

Evidence tiers used here: VERIFIED from committed source; VERIFIED from live
Nano evidence (hash-linked); OBSERVED but not reproducible; NOT_VERIFIED /
BLOCKED.

**Laptop resize filter — the "BILINEAR" claim is withdrawn.** `sig_small`
calls `img.convert("L").resize((32, 32))` with no `resample` argument
(`src/jetson_cv/replay/_policies_vendored.py:26-28`), so Pillow applies its own
default. That default is version-dependent: NEAREST in older versions, and
BICUBIC in current versions (`if resample is None: resample =
Resampling.BICUBIC` in the installed Pillow 12.2.0 source). BILINEAR is never
the default, so the previous wording was not supported by the source.
The exact historical laptop Pillow version is **NOT_VERIFIED**: the credit
package ships no environment export (`LAPTOP_INVENTORY.txt`: "Environment
records: no conda env export on file") and no Pillow pin. The repository dev
venv has Pillow 12.2.0, which is a current-environment fact, not evidence about
the historical run. The historical filter is therefore: NEAREST or BICUBIC,
with BICUBIC strongly implied by the recorded Python 3.11 laptop
(`LAPTOP_INVENTORY.txt:4`: "Windows 10 x64, NVIDIA RTX 2060 6 GB, Python 3.11,
torch 2.11+CUDA", which constrains Pillow to a 3.11-compatible release) and never
BILINEAR — but not confirmed by an archived record.

**Nano resize filter — default, not explicit.** `sig_of` calls
`cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)` then `cv2.resize(g,
(32, 32)).astype(np.float32)` with no interpolation argument; cv2's documented
default is `INTER_LINEAR` (`reports/device_audit/raw/nano_replay.py:32-33`).
VERIFIED from the hash-verified snapshot.

**Divergence mechanism.** The two backends differ twice: grayscale conversion
(PIL `L` luma vs cv2 fixed-point luma) and resampling filter (Pillow default vs
cv2 `INTER_LINEAR`). Both feed a hard threshold (`d > 12.0`), so small numeric
differences become discrete trigger flips that then persist through the
"last CLASSIFIED crop" state. This is the mechanism; the magnitude is measured
below.

**Laptop↔Nano gated agreement (recomputed).** The original artifact is
`compare_decisions.py` (credit archive:
`...\laptop\experiments\jetson-feasibility\compare_decisions.py`; its logic is
also quoted in `reports/consolidation/forensic1.py:63-64`). It performs
**order-insensitive segment matching**: per policy it counts sequences whose
`(state, invoked)` tuple multiset is identical, then reports the share of
laptop observations falling inside those identical segments. Recomputed here
from the two archived decision files
(`logs/decisions_full_test.json`, `logs/nano_replay_full_decisions.json`, both
615,136 B), 960 sequences / 18,982 observations:

| Policy | Identical sequences | Obs in identical segments | Share |
| --- | --- | --- | --- |
| B0 | 956/960 | 18,901/18,982 | 99.57% |
| B1 | 959/960 | 18,962/18,982 | 99.89% |
| B2 | 566/960 | 11,117/18,982 | **58.57%** |
| P1 | 660/960 | 13,008/18,982 | 68.53% |

The "58.6%" figure is therefore the B2 **identical-segment observation share**,
and it reproduces exactly (58.57%). It is neither a per-observation invocation
agreement nor a "small trigger difference": measured positionally, B2 `invoked`
agrees on only 9,822/18,982 observations (**51.74%**) and B2 `state` on
11,581/18,982 (61.01%). These positional ratios concatenate sequences in file
order, but 390/960 sequence pairs have unequal lengths between the dumps, so
they are indicative only and no per-observation equivalence is claimed. A ~41-point gated divergence means laptop B2 decisions
cannot stand in for Nano B2 decisions, and any live-path parity claim needs the
live path's own evidence.

**Observation cadence.** `audit=8` counts OBSERVATIONS since the last
classification, not seconds: `since_audit += 1` executes once per loop
iteration in both implementations and is reset by any classification
(`_policies_vendored.py:60-77`; `nano_replay.py:68-72,97-99`). Timestamps are
carried but never read by the policy. Live frame rate, per-slot ROI scheduling
and dropped frames therefore change the wall-clock meaning of `audit`. Phase
4.1 must define an explicit per-slot observation cadence and validate it; until
then the live policy must not be described as reproducing the offline
experiment's temporal behaviour, and no arbitrary frame rate may be presented
as equivalent to the dataset cadence.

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
- `~/nano_replay.py` sha256
  `897edc49034cd4a3fbd73ca8030d8ec5bf5478526e098394861ddf007e363303` — matches
  the original snapshot in the [device evidence provenance](../../reports/device_audit/raw/README.md) (SHA-256
  re-verified here) and the credit MANIFEST (unmodified mirror). The
  snapshot is the authoritative Nano-side implementation for the B2 signal and
  scheduler described in §1.1.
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
3. Per-slot observation cadence contract (explicit sampling protocol; `audit`
   is observation-counted — see §1.1) plus validation.
4. B2 live scheduler port (frozen logic, lazy imports, 3.6-compatible).
5. SmallCNN loader (verified weights hash at startup) + CUDA path.
6. Per-slot state + audit + structured events.
7. Telemetry + clean shutdown.
8. Controlled B0/B2 live comparison on recorded video (NOT the held-out test set).
9. Demo + reproducibility package.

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
- NOT VERIFIED: exact historical laptop Pillow version (no environment export
  archived); the resize filter it implied is therefore NEAREST-or-BICUBIC, not
  BILINEAR (see §1.1).
- Decision needed: per-slot observation cadence for Phase 4.1 (`audit=8` counts
  observations, not seconds; §1.1).
- Decision needed: which camera/scene is the live target (affects ROI + validation).
- Decision needed: power/thermal instrumentation scope (currently None).
- Do NOT retune thr/audit on the held-out full test; reuse frozen values.

Status labels: hardware/software facts above are VERIFIED (live read-only) or
OBSERVED as noted; camera stream capability is NOT VERIFIED; ROI/Argus/engine
items are BLOCKED or NOT VERIFIED; signal-difference numbers in §1.1 are
VERIFIED by recomputation from archived decision files, while the historical
Pillow version and the live observation cadence are NOT_VERIFIED pending a
recorded environment and a defined protocol; the architecture is PROPOSED.
