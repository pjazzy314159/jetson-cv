# Phase 5.0 camera smoke-test readiness

**DEVICE PREFLIGHT NOT RUN — target Jetson not directly available in this execution context**

**CAMERA IDENTITY — NOT CONFIRMED**

The execution terminal was the Windows AMD64 development host (Python 3.11.9).
Current device software state and physical hardware state are unverified.
The physical camera smoke test and on-device LiveSession integration were
neither approved nor performed. The adapter cleanup change was tested on the
host with fake capture.

## Gate A — Physical identity pending

| Item | Historical evidence | Evidence required now |
|---|---|---|
| Jetson board and revision | NVIDIA Jetson Nano Developer Kit A02, `t210ref` | Confirm the actual board model and revision |
| Camera manufacturer and module | Sensor evidence only | Confirm the module maker and exact model from a label or reliable inventory |
| Image sensor | IMX219 recorded in the earlier runs | Confirm the exact sensor part number on the current module |
| Connector and cable orientation | Historical CSI capture | Operator confirms the connector and cable orientation physically |
| Sensor ID | Index 0 on the earlier configuration | Confirm the current sensor mapping through authoritative evidence |
| Supported modes | Historical Argus mode 5 produced 1280×720 | Obtain the module manufacturer's or NVIDIA driver's supported-mode reference |

Sources are the historical [Phase 4.5A camera record](../../reports/device_audit/phase45a_csi_smoke.md)
and [Phase 4.7A device record](../../reports/device_audit/phase47a_live_buffer.md).
The historical sensor name does not identify the current camera or its module maker.

## Gate B — Software readiness pending

Run this exact command **from an existing repository checkout on the Jetson,
in its local terminal**, with the preflight script already present.

```sh
python3.6 -B tools/csi_device_preflight.py
```

Provide the sanitized JSON from stdout for review. Review each check's status
individually. The utility reports platform, Python and L4T, OpenCV build and
backend information, GStreamer version, `nvarguscamerasrc` discovery, and
local Argus service state. Also confirm `nvvidconv`, `videoconvert`, and
`appsink` through read-only plugin inspection under the
[device acceptance protocol](csi_device_acceptance.md).

Historical observations include Nano A02, L4T R32.6.1, Python 3.6.9,
OpenCV 4.1.1 with GStreamer support, GStreamer 1.14.5,
`nvarguscamerasrc` 1.0.0, and active Argus. Current compatibility cannot be
assessed until the local checks and physical identity are reviewed.

| Configuration | Configured or required value | Device evidence | Phase 5.0 status |
|---|---|---|---|
| Sensor ID | `0` | Historical index 0 | Current mapping unverified |
| Camera model | No module model in source | Historical IMX219 sensor | Current identity unconfirmed |
| Sensor mode | No explicit mode or CSI lane override | Historical Argus mode 5 | Authoritative profile required |
| Capture/output size | 1280×720 / 1280×720 | Historical smoke-test size | Configured only |
| Frame rate and flip | `30/1`, `0` | Historical requested caps and flip | Configured only |
| OpenCV backend | `CAP_GSTREAMER` | Historical OpenCV build supported GStreamer | Current build/backend unverified |
| `nvarguscamerasrc` | Required | Historically discoverable | Current discovery not checked |
| Argus | Local service state required | Historically active | Current state not checked |
| Frame capture | Separate gate | Phase 5.0 capture not performed | Not checked |

The default produced by `src/jetson_cv/runtime/csi.py` is unchanged.

```text
nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! nvvidconv flip-method=0 ! video/x-raw, width=1280, height=720, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink max-buffers=1 drop=true sync=false
```

## Gate C — Proposed bounded camera smoke test for separate approval

Complete Gates A and B before selecting these required approval parameters.

| Parameter | Approval record |
|---|---|
| Camera profile | Pending confirmed sensor, ID, vendor-supported mode, format, dimensions, fps, and orientation |
| Maximum frames | Pending a conservative limit for the confirmed mode |
| Wall-clock timeout | Pending an explicit deadline covering blocked open or read |
| Shutdown deadline | Pending an explicit deadline and method for verifying cleanup |

Use one opening attempt, one release attempt for any constructed capture,
and require successful shutdown within the approved bound. Stop at the first
error or limit. Use no retry, fallback, recording, or image retention by
default. Report only sanitized counts, observed frame shape and dtype,
channel-order and index/timestamp checks, and shutdown outcome.
Separate user approval is required before opening the camera.

## Gate D — LiveSession on device for separate approval

Prerequisites are a successful Gate C, a known viewpoint, and a user-provided
or explicitly authorized reference frame. Verify dimensions and orientation,
annotate the parking polygons, validate and version the geometry, and record
stable slot identities and ordering. Link ROI provenance to the camera profile
and frame dimensions. Deployment ROI geometry is pending.

Use caller-supplied validated ROI, an explicit classifier and verified weights,
and an explicit sink with bounded retention. Set a frame and duration bound,
verify worker shutdown and source release, and retain a sanitized session
summary. FPS and energy efficiency require separate measurement.
