# Jetson Nano Execution Environment (Verified Notes)

Historical setup notes (`docs/main_setup.md`, `docs/path1.md`) were consolidated
here on the portfolio cleanup pass. The per-observation evidence in
`docs/jetson-yolo-base.txt` is retained verbatim as raw device-captured output
for the auxiliary YOLO-track environment. Do not treat this page as install
guidance for the primary experiment: the verified primary results were produced
with the system Python environment below, and no new installation on the device
is required to reproduce the host-side analysis.

## Verified device identity (live measurement)

- Target: NVIDIA Jetson Nano A02, 4 GB shared RAM, Maxwell Tegra X1 (`sm_53`).
- Software: L4T R32 revision 6.1 (`nvidia-l4t-core 32.6.1`), Ubuntu 18.04,
  system Python 3.6.9 (`/usr/bin/python3`).
- Libraries (primary experiment): CUDA 10.2 (`cuda-cudart-10-2 10.2.300-1`),
  cuDNN 8.2.1 (`libcudnn8 8.2.1.32-1+cuda10.2`), TensorRT 8.0.1
  (`libnvinfer8 8.0.1`, `tensorrt 8.0.1.6`), PyTorch **1.10.0** (CUDA
  available), OpenCV **4.1.1** (with GStreamer), NumPy 1.13.3.
  `torchvision` and `ultralytics` are **absent** on the device.
- Camera: Sony IMX219 via `nvarguscamerasrc` (bounded 30-frame capture smoke
  test passed, Phase 4.5A).
- Sources: device audit preflight plus Phase 4.4C/4.5A/4.7A evidence in
  `reports/device_audit/`.

The camera and software observations above are historical. The current module
and supported mode still require confirmation. Phase 4.9 device verification
**NOT RUN — intentionally host-only**. The preflight tool and separate approval
gates are documented in the [CSI device acceptance protocol](csi_device_acceptance.md).
The [Phase 5.0 readiness record](phase50_camera_smoke_test_readiness.md)
records the Windows execution context and the exact local Jetson command.

## Host versus device Python (do not mix them)

- Windows host: `.venv/` with Python 3.11; install with
  `pip install -r requirements-dev.txt`. This environment runs the evaluation
  toolkit, tests, and dashboard. See `AGENTS.md`.
- Jetson device: system Python 3.6.9 for the verified primary experiment
  (torch 1.10.0 aarch64 wheel built for CUDA 10.2).
- Jetson-only dependencies (aarch64 torch wheels, TensorRT, `nvarguscamerasrc`)
  must never enter `requirements-dev.txt` or be imported at module load in
  shared code. The runtime package parses under the Python 3.6 grammar
  (`reports/consolidation/check_py36_syntax.py`).

## Compatibility lessons (verified, not hypothetical)

- Generic `pip`/`uv` resolution cannot be trusted for the Nano: for
  Python 3.8/aarch64 it resolves `torch==2.4.1` from PyPI, which is **not**
  a CUDA 10.2 / Tegra X1 build. Compatible wheels come only from NVIDIA's
  Jetson forum builds (torch 1.10.0 for Python 3.6) or explicitly verified
  community builds — never from default index resolution.
- The auxiliary `.venv-yolo` experiment (Python 3.8.20, torch
  `1.7.0a0+cdf93b0`, torchvision `0.8.0a0+45f960c`, NumPy 1.24.4, CUDA 10.2,
  cuDNN 8.2.1, `sm_53`) exists because official YOLOv8 packages require
  Python >= 3.8 while the verified primary stack is Python 3.6 +
  torch 1.10.0. That environment is auxiliary YOLO-track work only; it did
  not produce the verified B2/B0 results.
- Building `torchvision` 0.8.x from source for torch 1.7 requires
  `FORCE_CUDA=1` / `TORCHVISION_USE_FFMPEG=0` and a matching
  `PYTORCH_VERSION`. During that historical attempt, a step renamed the
  system `/usr/bin/ffmpeg` aside and back to work around FFmpeg
  auto-detection. **Do not repeat that step**: renaming or moving system
  executables is unsafe and is not part of any supported procedure.
- Building OpenCV 4.5.5 with CUDA (`sm_53`) from source on the Nano takes
  hours and was abandoned in favor of the stock OpenCV 4.1.1, which is what
  the verified evidence uses.

## Reproducibility rules

- Pin exact versions (L4T, CUDA, cuDNN, TensorRT, Python, torch, OpenCV) and
  verify them on the device; never rely on remembered values.
- Keep device and host dependency sets disjoint; record both
  (`requirements-dev.txt` for the host; `requirements-jetson*.txt` are
  historical device-track records, some pointing at device-local wheel
  paths that only exist on the Nano).
- Save raw measurements and version probes, not aggregates
  (see `reports/device_audit/`).

## What is verified versus historical

- Verified: device identity, library versions above, full CNRPark-EXT rerun
  (18,982 observations), bounded Nano conformance (Phase 4.4C), bounded CSI
  capture (Phase 4.5A), bounded live-buffer runs (Phase 4.7A).
- Historical / auxiliary: the `.venv-yolo` + YOLOv8 setup notes, OpenCV
  from-source attempt, torchvision from-source build. Useful as a record of
  what was tried; not a supported configuration.
