# Novelty assessment — contribution hypotheses with evidence status

Source: credit `laptop/research/*` incl. hostile second-pass review (2026-10-08).

| Claim | Closest prior art | Difference | Evidence | Experiments needed | Status |
|---|---|---|---|---|---|
| B2 change-triggered update + fixed periodic audit, validated on Nano | Kim et al. 2025 (periodic + parking-space mask dual-trigger, Odroid N2+, field F1 0.9848; internal mechanics NOT VERIFIED) | Trigger signal differs (per-space 32x32 grayscale abs-diff vs mask trigger - both camera-only change gates, exact mask mechanics NOT VERIFIED); audit mechanism analogous to periodic failsafe (no proven difference); differentiation rests on PUBLIC dual-dataset evaluation + Nano measurement, not on gate novelty | Nano rerun v3: B2 macro 0.9862 = B0, avoided 48.7%, paired CI includes 0 (n=960 spaces); laptop transfer 0.9345 occ-F1; component latencies | Kim mechanism ablation (needs primary full text); LODO-strict re-run | PARTIALLY_SUPPORTED |
| P1 adaptive interval (prediction-driven audit adaptation) | B1 fixed period; above schedulers are server/GPU work | Interval adapts on predicted state changes (audit_min 2..audit_max 8) | Nano rerun v3: P1 macro 0.9844 vs B0 0.9862 (paired diff -0.0017, CI excludes 0 - tiny significant dip), avoided 48.8% | pre-specified margin test vs B2 on fresh data (do not tune on held-out test) | PARTIALLY_SUPPORTED |
| Resource-aware adaptive inference (resolution/model/FPS) | AdaScale, Virtuoso, LOTUS | no implementation; nothing to differentiate yet | none | implement + ablate | FUTURE_WORK |
| Edge/host split with structured-event offload | Edge YOLO cloud split | no implementation; nothing to differentiate yet | none | implement + measure | FUTURE_WORK |

Banned adjectives until ablations exist: novel, state-of-the-art, robust,
real-time, production-ready.





