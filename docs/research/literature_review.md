# Literature review — vision-based parking management on constrained edge

Survey date (project): 2026-11-23. Primary pre-existing survey:
`D:\credit_submission\parking_thesis_credit_20261016\laptop\research\literature-matrix.md`
(2026-10-08, 19 papers) — copied evidence, not re-claimed.

## Anchor: MetaPKLot (existence verified; numbers secondarily extracted 2026-11-23)

- Paper: de Almeida et al., "New challenges and protocols for vision-based
  parking lot management", NCA 2026 v38 Art.704.
  DOI `10.1007/s00521-026-12398-0`. Open-access PDF via UFPR
  (`https://www.inf.ufpr.br/lesoliveira/download/NCA2026.pdf`).
- Dataset: `DSBD-Research/MetaPKLot-Dataset` (Hugging Face) + challenge repos
  `DSBD-Research/MetaPKLot-Challenges`. Harmonizes PKLot, CNRPark-EXT, PLds.
- Three tasks: (1) occupancy recognition — Macro-F1 + FLOPs/spot;
  (2) dwell-time estimation — temporal/identity protocol;
  (3) spot extraction — AP@[.50:.95]/AP50 with geometric matching.
- Protocol (Sec.4 LODO golden rule): train on 2 datasets, test on 3rd; mean of 5 runs; no target leakage.
- **Status: MetaPKLot baselines are SECONDARY_EXTRACTION_RECORDED with section/table/page references (Table 7 p.20, Tables 8–9 pp.23–24, Table 11 p.28); PRIMARY_SPOT_CHECK_REQUIRED against the PDF before external publication or benchmark claims. They are NOT upgraded to PRIMARY_SOURCE_VERIFIED. Comparability stays CONTEXT_ONLY and is recorded per row in `baseline_comparison.csv`.**

## Domain baseline (from credit survey)

- Amato et al. ISCC'16/ESWA'17: per-spot mAlexNet on PKLot + CNRPark-EXT —
  static classification, no temporal logic. Closest domain baseline.
- MobileNetV3 dual-dataset training path (Yuldashev 2023): transfer works;
  delimits novelty to the *gated-invocation* evaluation, not the classifier.

## Closest prior art against "event-triggered parking" novelty

- **Kim et al., Sensors 2025, 25(7):2181 (PRIMARY_SOURCE_VERIFIED via PMC11991425 full text, 2026-11-23)** — dual-trigger gating plate-detection on Odroid N2+ (CPU-only), private 12-spot lot, 4-month field F1 0.9848 (abstract; §5). Mechanism (verified: §3.2 Alg.1 mask subdivision 5x3/3x5 + Eq.2 pixel change, verification queue + consecutive-frame stabilization queue + Tm-mask final decision; Alg.2 fixed-interval periodic audit; §3.3 Alg.3 plate-box-in-space decision; Table 2 device, Table 3 models incl. YOLOv8n 1.58s rejected vs SSD-MobileNetV2 0.32s, Table 4 trigger counts 34,560/32+548/608+1124 at recall 100/98.57-100/100%). Kills any generic "gate inference with change detection for parking" claim. Our B2 differs only in trigger granularity (whole-crop abs-diff vs per-mask queues) and decision module (crop classifier vs plate detector) — not a fundamental algorithmic distinction.
- Gamadita & Bandung, SIML 2024: global frame-difference motion + full-frame
  YOLOv8n, 99.86% on own lot — per-spot trigger and public dual-dataset eval missing.
- Zhu et al. 2026 (arXiv:2603.2926v1-class): IR/IMU-triggered YOLOv3-tiny on Pi 5 —
  needs extra hardware; our constraint is camera-only.

## Adaptive-inference literature (context, not parking)

ApproxDet, AdaScale, Virtuoso, REMIX, AdaVP, NestDNN, LOTUS, Edge YOLO —
all compare as CONTEXT_ONLY: different hardware (TX2/server/Pi),
different tasks (VID/COCO), or need cloud. Never a direct win/loss.


## Transcribed baselines (secondary extraction, spot-check before citing these values as verified benchmark evidence)

- T1 (Sec.5.1 Table7): teacher 3x MobileNetV3-Large ensemble; student ULightPK grayscale, 2.79 MFLOPs, RPi5 about 257 spots/s. Student complete F1 .958; per-test complete PKLot .963, CNR .929, PLds .946.
- T2 (Sec.5.2 Tables8-9): ensemble + Siamese MobileNetV3 128x128, 736.30 MFLOPs/spot, RPi5 7 spots/s. Full-pipeline global MAE 66.5 min, perfect-time acc .666 (GT-occupancy 60.4 / .785).
- T3 (Sec.5.3 Table11): GraphSpot global AP .311 / AP50 .831 (PKLot .646/.193, CNR .901/.350, PLds .834/.341).
- Kim et al. 2025 (Sensors 25(7):2181; title/authors DOI-verified, mechanisms PRIMARY_SOURCE_VERIFIED via PMC11991425 full text, 2026-11-23): per-space occupancy gating with dual triggers (periodic + parking-space mask), SSD-MobileNetV2 0.32 s/frame on Odroid N2+ CPU-only; 4-month field F1 .9848 (acc .9958, rec .9995, prec .9699 per Table 5/abstract); Table 4 check counts (periodic 34,560; mask 32/548; dual 608/1124) primary-verified. No mechanics remain unverified; differentiation must rest on implementation + evaluation, not on trigger novelty.
- Status: rows in baseline_comparison.csv are CONTEXT_ONLY/NOT_COMPARABLE. RPi5 and Odroid results are never same-device comparisons with Jetson Nano.


