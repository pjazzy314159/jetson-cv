"""Platform-independent live-runtime foundation (Phase 4.1).

This package is the Python 3.6-compatible base for the future live B2 runtime.
It contains only:

- ``frame_source``: BGR frame contract, frame-source lifecycle/EOF/error rules.
- ``adapters``: deterministic in-memory and OpenCV video-file sources.
- ``roi``: versioned normalized-coordinate ROI schema and validator.
- ``cropping``: ROI polygon -> axis-aligned bbox -> max-side-150 BGR crop.
- ``mailbox``: bounded (capacity 1) latest-frame handoff with overwrite counts.
- ``live``: continuous acquisition worker publishing into that mailbox.
- ``cadence``: explicit per-slot observation-cadence configuration and sampler.

Nothing here opens a camera, loads a model, runs inference, or makes a B2
decision. Submodules are imported explicitly so that importing
``jetson_cv.runtime`` never pulls in OpenCV, torch, TensorRT, GStreamer, or
CSI code. See ``docs/research/runtime_contracts.md`` for the contracts.
"""
