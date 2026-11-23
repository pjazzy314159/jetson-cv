# Literature review — vision-based parking management on constrained edge

Survey date (project): 2026-11-23. Primary pre-existing survey:
`D:\credit_submission\parking_thesis_credit_20261016\laptop\research\literature-matrix.md`
(2026-10-08, 19 papers) — copied evidence, not re-claimed.

## Anchor: MetaPKLot (verified to exist, baselines NOT yet transcribed)

- Paper: de Almeida et al., "New challenges and protocols for vision-based
  parking lot management", Neural Computing and Applications (2026).
  DOI `10.1007/s00521-026-12398-0`. Open-access PDF via UFPR
  (`https://www.inf.ufpr.br/lesoliveira/download/NCA2026.pdf`).
- Dataset: `DSBD-Research/MetaPKLot-Dataset` (Hugging Face) + challenge repos
  `DSBD-Research/MetaPKLot-Challenges`. Harmonizes PKLot, CNRPark-EXT, PLds.
- Three tasks: (1) occupancy recognition — Macro-F1 + FLOPs/spot;
  (2) dwell-time estimation — temporal/identity protocol;
  (3) spot extraction — AP@[.50:.95]/AP50 with geometric matching.
- Protocol: cross-dataset leave-one-dataset-out (LODO); no target leakage.
- **Status: paper located, baseline table NOT yet transcribed → all MetaPKLot
  numbers in this repo are NOT VERIFIED / NOT COMPARABLE until section/table
  references are recorded in `baseline_comparison.csv`.**

## Domain baseline (from credit survey)

- Amato et al. ISCC'16/ESWA'17: per-spot mAlexNet on PKLot + CNRPark-EXT —
  static classification, no temporal logic. Closest domain baseline.
- MobileNetV3 dual-dataset training path (Yuldashev 2023): transfer works;
  delimits novelty to the *gated energy* evaluation, not the classifier.

## Closest prior art against "event-triggered parking" novelty

- **Kim et al., Sensors 2025 (doi:10.3390/s25072181)** — dual-trigger
  + verification/stabilization queues + periodic audit gating plate detection on
  Odroid N2+ (CPU-only), private 12-spot lot, F1 0.9848. Kills any generic
  "gate inference with change detection for parking" claim (hostile review T1).
- Gamadita & Bandung, SIML 2024: global frame-difference motion + full-frame
  YOLOv8n, 99.86% on own lot — per-spot trigger and public dual-dataset eval missing.
- Zhu et al. 2026 (arXiv:2603.2926v1-class): IR/IMU-triggered YOLOv3-tiny on Pi 5 —
  needs extra hardware; our constraint is camera-only.

## Adaptive-inference literature (context, not parking)

ApproxDet, AdaScale, Virtuoso, REMIX, AdaVP, NestDNN, LOTUS, Edge YOLO —
all compare as CONTEXT_ONLY: different hardware (TX2/server/Pi),
different tasks (VID/COCO), or need cloud. Never a direct win/loss.
