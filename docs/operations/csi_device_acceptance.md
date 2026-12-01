# CSI device acceptance protocol

Phase 4.9 device verification **NOT RUN — intentionally host-only**.

The host integration replaces `cv2.VideoCapture` with a scripted capture.
The adapter, acquisition worker, capacity-one mailbox, consumer, processor,
and event sink run together on synthetic frames. This establishes host-side
composition and lifecycle behavior. Device prerequisites and hardware require
separate verification.

The [Phase 5.0 readiness record](phase50_camera_smoke_test_readiness.md)
contains the current gate status, outstanding evidence, and smoke-test approval parameters.

## Configured pipeline

The existing defaults produce the following string.

```text
nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! nvvidconv flip-method=0 ! video/x-raw, width=1280, height=720, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink max-buffers=1 drop=true sync=false
```

OpenCV receives `CAP_GSTREAMER` explicitly. The adapter has no backend
fallback. It validates sensor ID 0–255, capture/display dimensions 1–8192,
integer frame rate 1–120, and flip method 0–7. The caps use fixed output
formats. The pipeline does not select a sensor mode, set CSI lane parameters,
or specify the sensor's native pixel format. The numerical bounds validate
configuration syntax only. Supply all profile values explicitly for later
acceptance after confirming the hardware and supported modes.

Historical Phase 4.5A evidence records an IMX219 capture on the Nano with
these defaults at revision `0686f9d`. The current deployment module,
sensor ID, mode, connector setup, and viewpoint remain unconfirmed.
See the [historical capture record](../../reports/device_audit/phase45a_csi_smoke.md)
and [recorded Jetson environment](jetson_environment.md).

## Gate A — Physical identity and camera profile

- Record manufacturer, exact module and sensor, board revision, connector,
  cable orientation, and mounting orientation. Use supported vendor or Jetson
  tooling to confirm sensor identity and index. Review the module's authoritative
  mode documentation and record the source and supported resolution/frame-rate
  pairs and any format or lane requirements.
- Record the selected sensor identifier and mode, capture/output resolution,
  capture rate, flip method, expected format and channel order, and acceptance
  bounds. Keep this camera profile separate from parking ROI geometry.

## Gate B — Read-only software readiness

On the intended device in a separately approved session, run
`python3.6 -B tools/csi_device_preflight.py` from the repository. The command
prints JSON to stdout and a concise status to stderr. Exit zero indicates that
a report was produced. Review each check's status individually.

- Review platform, Python, and L4T release, then record OpenCV import,
  GStreamer build support, and the backend constant as separate checks.
- Review the GStreamer version, discovery of `nvarguscamerasrc`, and the
  local Argus service state. Confirm `nvvidconv`, `videoconvert`, and
  `appsink` with read-only plugin inspection. Compare observed software with
  the recorded environment. Keep the system and software configuration intact.

The utility queries only local tools with five-second per-command timeouts and
requests no GStreamer registry update. It reports fixed excerpts and parsed
versions or service states instead of raw command output. Registry results
reflect the local installation and registry visibility. The Jetson indication
uses the presence of a parsed L4T release plus an ARM64 architecture and
cannot identify a board revision. Static profile approval, camera discovery,
and successful capture remain `not_checked` in the utility result. Plugin
discovery and service state provide software evidence only.

## Gate C — Bounded camera smoke test

Review Gates A and B and obtain separate approval before opening the camera.
Record the explicit profile and mode, maximum frame count, wall-clock timeout
that also bounds a blocked read, and a shutdown deadline. Require one open
and confirmed close/release. Stop at the first failure or limit. Record the
observed shape, dtype, channel order, indices, and capture timestamp behavior.
Use bounded capture with no automatic deployment or unapproved image retention.

## Gate D — LiveSession with approved ROI and classifier

After Gate C passes, obtain separate approval. Confirm that the final viewpoint
covers the intended spaces. Use a user-provided or explicitly authorized image
from that viewpoint for ROI construction. Record the reference image provenance
and approved handling, capture geometry, geometry version, slot IDs and order,
polygon validation, and overlay review.

Use the approved profile, caller-supplied validated ROI configuration, explicit
classifier and verified weight hash, and explicit event sink. Set a frame or
duration limit and a bounded shutdown deadline. Record the session summary and
failure details, including counts, event delivery, worker outcome, and confirmed
shutdown. Keep identifiable footage out of reports and artifacts.
