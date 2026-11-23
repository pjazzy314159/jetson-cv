# Runtime architecture target (Jetson Nano A02)

Live system target. Status per component below; only the offline replay path
is verified. Do not confuse replay metrics with live performance.

| # | Stage | Status | Notes |
|---|---|---|---|
| 1 | Camera / video input | Partially implemented | CSI streamer exists (`app.py`) but opens the camera at import, has no buffering, recording, or ROI support; not a validated pipeline input |
| 2 | Parking-space ROI configuration | Planned | Polygon/rotated-rect slot registry with validation tooling; no implementation |
| 3 | Low-cost per-space change signal | Implemented and verified (offline) | 32x32 grayscale abs-diff, 0.074 ms p50 component measurement; live integration pending |
| 4 | Inference scheduling controller | Partially implemented | B0/B1/B2/P1 replay logic verified offline; live controller + B3: planned |
| 5 | Occupancy classifier | Implemented and verified (offline) | SmallCNN `cls_full.pt`, 5.57 ms p50 component measurement; TensorRT engine provenance NOT VERIFIED |
| 6 | Per-space state manager | Planned | Last-verified label/timestamp/state machine; replay-only today |
| 7 | Periodic verification | Partially implemented | B2 audit logic verified in replay; live audit loop: planned |
| 8 | Event log and telemetry | Planned | Structured per-space events + resource telemetry; nothing collected live yet |
| 9 | Local monitoring interface | Partially implemented | Flask workbench reads stored records (verified offline); live stream view: planned |

## Suggested order (live baseline before B3)

1. Frame acquisition + stable buffering (fix import-time camera open).
2. ROI configuration + validation.
3. B2 live inference integration (first working live baseline).
4. Per-slot state + periodic audit + structured event output.
5. Performance/resource telemetry.
6. B3 controller prototype (only after the B3 decision record + frozen protocol).
7. Controlled B3 vs B0/B1/B2/P1 comparison on held-out data.
8. Demo + reproducibility package.

No new web/backend architecture: the existing Flask workbench is the
monitoring interface; live work adds a frame/ROI path, not a new stack.
