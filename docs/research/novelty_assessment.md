# Novelty assessment â€” contribution hypotheses with evidence status

Source: credit `laptop/research/*` incl. hostile second-pass review (2026-10-08).

| Claim | Closest prior art | Difference | Evidence | Experiments needed | Status |
|---|---|---|---|---|---|
| Change-triggered occupancy update + periodic audit on public data + Nano validation | Kim 2025 (Odroid, private lot); Gamadita 2024 (global trigger, own lot) | Per-space hysteresis/stabilization + audit; CNR-EXT + PKLot dual-dataset; TensorRT Nano validation | replay metrics (18,982 + 37,617 obs; occupied-F1 0.9912/0.9345; true macro NOT VERIFIED for gated policies), Nano logs | LODO-strict re-run; ablation vs fixed-period | PARTIALLY_SUPPORTED |
| Adaptive interval P1 | B1 fixed period; scheduler literature | Prediction-driven interval adaptation | pilot replay only | Full-dataset replay + ablation vs B2 | PARTIALLY_SUPPORTED |
| Resource-aware adaptive inference (resolution/model/FPS) | AdaScale, Virtuoso, LOTUS | â€” | none | implement + ablate | FUTURE_WORK |
| Edge/host split with structured-event offload | Edge YOLO cloud split | â€” | none | implement + measure | FUTURE_WORK |

Banned adjectives until ablations exist: novel, state-of-the-art, robust,
real-time, production-ready.

