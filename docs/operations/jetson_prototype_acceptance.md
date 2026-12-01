# Jetson prototype acceptance and operating notes

## Purpose and scope

This repository delivers a research prototype for resource-efficient parking-slot occupancy monitoring on NVIDIA Jetson Nano A02. It is not a production parking-management deployment.

The offline replay experiment and component-level Jetson measurements are the primary evaluated results. The runtime package provides reusable frame-source, ROI, cadence, classifier, event, acquisition, consumer, and session components. Real-scene ROI calibration and full live parking-monitoring integration are outside the accepted prototype scope.

## Current acceptance status (Phase 5.0)

| Gate | Status | Evidence / boundary |
|---|---|---|
| A — hardware identity | PASS | Jetson Nano Developer Kit A02; Sony IMX219; CSI sensor ID 0, as confirmed for this run |
| B — software readiness | PASS | Python/OpenCV/GStreamer/Argus stack and required GStreamer elements inspected on the Jetson |
| Static validation | PASS | Runtime package import and CSI pipeline construction; camera remained closed |
| Host regression | PASS | See [host quality report](../../reports/quality/README.md) |
| C — bounded CSI capture | PASS | One open; 10/10 valid frames; one close/release; clean bounded shutdown; no image recording or retention |
| D — on-device LiveSession integration | NOT RUN — intentionally omitted | Not required for the prototype scope; no second camera session was authorized or performed |

Gate D is **not a failure**. It is an intentionally omitted deployment-level validation step. The prototype does not claim end-to-end live parking monitoring.

### Gate C details

The bounded capture was performed on the current Phase 5.0 checkout (commit b9c4a7ab69513e9188e64fbf5a2f55936e515657).

- Result: PASS; target 10 frames, 10 returned, 10 valid.
- Lifecycle: one open attempt and one close attempt; shutdown confirmed.
- Frame contract observed: 720×1280×3, uint8; monotonically increasing capture timestamps.
- Elapsed time: approximately 1.41 seconds.
- No frame was recorded or retained as a reference image.
- The configured GStreamer pipeline requests 1280×720 output at 30/1. Argus reported sensor mode 5 as 1280×720 at 120 FPS. This is a reported sensor mode, not a measured application throughput result; the smoke test is not an FPS benchmark.
- OpenCV's live-stream warning about querying video position was non-fatal.

This establishes that bounded CSI acquisition works on the Jetson in the tested configuration. It does not establish parking occupancy accuracy, sustained throughput, thermal behavior, energy use, ROI correctness, or live-session integration.

## Verified Jetson environment

| Component | Observed value |
|---|---|
| Board | NVIDIA Jetson Nano Developer Kit A02, 4 GB |
| SoC/GPU | Tegra X1 / Maxwell |
| L4T | R32.6.1 |
| System Python | 3.6.9 |
| OpenCV | 4.1.1, GStreamer enabled |
| GStreamer | 1.14.5 |
| CSI source | nvarguscamerasrc 1.0.0 |
| Argus | Active during readiness checks |
| GStreamer elements | nvvidconv, videoconvert, appsink available |
| Camera sensor | Sony IMX219, sensor ID 0 |

The runtime's default pipeline is constructed by src/jetson_cv/runtime/csi.py:

```text
nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! nvvidconv flip-method=0 ! video/x-raw, width=1280, height=720, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink max-buffers=1 drop=true sync=false
```

This pipeline describes requested caps and conversion. It does not by itself select or prove a sensor mode, camera viewpoint, or mounting orientation.

## Runtime architecture and prototype boundary

The host-tested session lifecycle is:

```text
FrameSource
  → AcquisitionWorker
  → LatestFrameMailbox (capacity 1)
  → LiveFrameConsumer
  → FrameProcessor
  → caller-supplied event sink
```

The components are implemented with explicit ownership and bounded shutdown semantics. Host integration tests use fake sources/capture and synthetic frames. The bounded CSI smoke test verifies the camera source independently; it did not run this entire LiveSession chain on the device.

No deployment-specific ROI configuration is committed. A valid ROI requires polygons for the actual camera viewpoint and stable parking-slot identities. The ROI annotator is a local tool that works from a supplied reference image; it does not open the camera or infer parking-space geometry automatically.

## Explicitly out of scope / not verified

- Gate D: LiveSession + CSI + real ROI + classifier on the Jetson.
- Camera viewpoint calibration and production parking-slot polygons.
- Full-scene occupancy accuracy, tracking accuracy, or dwell-time accuracy.
- Sustained application FPS, end-to-end latency, dropped-frame behavior under a real classifier/sink, thermal throttling, power, or energy.
- Production persistence, multi-camera operation, remote service, and operational monitoring.

These are limitations of the prototype validation, not hidden passing results. The research results that are supported remain the offline CNRPark-EXT replay, paired statistical analysis, component benchmarks, host-side runtime tests, and the bounded current-checkout CSI capture.

## Historical device evidence

Revision-specific earlier device checks are consolidated in [device validation history](../../reports/device_audit/device_validation_history.md). They provide supporting development history, not a substitute for the Phase 5.0 current-checkout Gate C result.

## Safe operation

- Do not open the CSI camera during import or ordinary host tests.
- Camera access is an explicit device operation; do not run camera smoke tests or live sessions unless a new test is genuinely required and separately authorized.
- Keep Jetson-only packages out of the Windows development requirements.
- Never commit raw camera footage, identifiable faces or license plates, model weights, TensorRT engines, credentials, or device-specific secrets.
- Keep host tests, bounded hardware checks, historical measurements, and unverified deployment claims clearly separated.

## Related documents

- [Research and contribution context](../research/research_context.md)
- [Data and evaluation protocol](../research/data_and_evaluation.md)
- [Runtime architecture](../research/runtime_architecture.md)
- [Runtime contracts](../research/runtime_contracts.md)
- [Host validation evidence](../../reports/consolidation/runtime_host_validation.md)
- [Host quality report](../../reports/quality/README.md)
