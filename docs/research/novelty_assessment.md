# Novelty assessment — contribution hypotheses with evidence status

Source: credit `laptop/research/*` incl. hostile second-pass review (2026-10-08).

| Claim | Closest prior art | Difference | Evidence | Experiments needed | Status |
|---|---|---|---|---|---|
| B2 change-triggered update + fixed periodic audit, validated on Nano | Kim et al. 2025 dual-trigger, PRIMARY_SOURCE_VERIFIED (mask subdivision 5x3/3x5 + verification/stabilization queues + periodic failsafe, Odroid N2+, field F1 0.9848) | Trigger signal differs only in granularity (per-space 32x32 abs-diff vs per-mask queues) and decision module (crop classifier vs plate detector); audit mechanism analogous to periodic failsafe; NO fundamental algorithmic distinction is claimed | Nano rerun v3: B2 macro 0.9862 = B0, avoided 48.7%, paired CI includes 0 (n=960 spaces); laptop transfer 0.9345 occ-F1; component latencies | Kim mechanism ablation not applicable (mechanism verified, not missing); LODO-strict re-run | PARTIALLY_SUPPORTED |
| Resource-aware adaptive inference (resolution/model/FPS) | AdaScale, Virtuoso, LOTUS | no implementation; nothing to differentiate yet | none | implement + ablate | FUTURE_WORK |
| Edge/host split with structured-event offload | Edge YOLO cloud split | no implementation; nothing to differentiate yet | none | implement + measure | FUTURE_WORK |

Banned adjectives until ablations exist: novel, state-of-the-art, robust,
real-time, production-ready.





