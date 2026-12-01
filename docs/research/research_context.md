# Research context and contribution record

This document consolidates the project's literature review, novelty assessment, B3 candidate proposal, and ablation plan. The source sections are preserved below with their original wording and tables. Use the anchors in the contents list when citing a specific section.

## Contents
- [Literature review](#literature-review)
- [Novelty assessment](#novelty-assessment)
- [B3 proposal](#b3-proposal)
- [Ablation plan](#ablation-plan)

---

<a id="literature-review"></a>
## Literature review — vision-based parking management on constrained edge

_Source: `docs/research/literature_review.md` (consolidated verbatim; original section order preserved)._ 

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

---

<a id="novelty-assessment"></a>
## Novelty assessment — contribution hypotheses with evidence status

_Source: `docs/research/novelty_assessment.md` (consolidated verbatim; original section order preserved)._ 

Source: credit `laptop/research/*` incl. hostile second-pass review (2026-10-08).

| Claim | Closest prior art | Difference | Evidence | Experiments needed | Status |
|---|---|---|---|---|---|
| B2 change-triggered update + fixed periodic audit, validated on Nano | Kim et al. 2025 dual-trigger, PRIMARY_SOURCE_VERIFIED (mask subdivision 5x3/3x5 + verification/stabilization queues + periodic failsafe, Odroid N2+, field F1 0.9848) | Trigger signal differs only in granularity (per-space 32x32 abs-diff vs per-mask queues) and decision module (crop classifier vs plate detector); audit mechanism analogous to periodic failsafe; NO fundamental algorithmic distinction is claimed | Nano rerun v3: B2 macro 0.9862 = B0, avoided 48.7%, paired CI includes 0 (n=960 spaces); laptop transfer 0.9345 occ-F1; component latencies | Kim mechanism ablation not applicable (mechanism verified, not missing); LODO-strict re-run | PARTIALLY_SUPPORTED |
| Resource-aware adaptive inference (resolution/model/FPS) | AdaScale, Virtuoso, LOTUS | no implementation; nothing to differentiate yet | none | implement + ablate | FUTURE_WORK |
| Edge/host split with structured-event offload | Edge YOLO cloud split | no implementation; nothing to differentiate yet | none | implement + measure | FUTURE_WORK |

Banned adjectives until ablations exist: novel, state-of-the-art, robust,
real-time, production-ready.

---

<a id="b3-proposal"></a>
## B3: Risk- and Staleness-Aware Per-Slot Inference Scheduling (candidate)

_Source: `docs/research/b3_proposal.md` (consolidated verbatim; original section order preserved)._ 

Status: SPECIFIED, not implemented, not validated. Decision: REVISE (see §8).
No novelty is claimed. P1 (adaptive interval) measured slightly worse than B0
(macro 0.9844 vs 0.9862, paired CI excludes zero); interval-only adaptation is
not presented as an improvement.

## 1. Concept

Each parking slot maintains its own verification state. A scheduler decides
per slot and per observation whether to invoke the occupancy classifier, using
multiple signals instead of one global pixel-difference threshold or fixed
interval: per-slot change score, classifier confidence (if calibrated
probabilities are available), time since last verified classification, recent
state changes or prediction disagreement, scene volatility, a hard maximum
staleness bound, and a configurable global inference budget. High-risk slots
are inferred earlier; stable slots are skipped longer; no slot stays
unverified beyond the staleness bound; under a budget, highest-risk slots go
first; periodic verification remains as a safety net.

## 2. Prior-art comparison

| Approach | Mechanism | Relation to B3 |
|---|---|---|
| Kim et al. 2025 dual-trigger (PRIMARY_SOURCE_VERIFIED) | Per-mask pixel change + verification queue + stabilization queue + periodic failsafe | Exact prior art for change-gated + periodic parking inference; B3 must differ in risk-based prioritization or budget handling, not in gating itself |
| Age-of-Information Whittle-index scheduling (Hsu et al. 2018) | Restless-bandit index minimizing weighted-sum AoI under update budget | Formal staleness-cost scheduling predates B3; B3 is at best a heuristic instantiation for parking slots |
| AdaSch (Chen et al. 2026) | Load-adaptive full-frame vs RoI-only switching | Direct per-ROI adaptive-sampling scheduler; B3 must show a slot-level advantage |
| Motion-prior tri-state inference (IEEE 2025) | Skip/light/full by scene motion | Event-driven gating template; compatible, not differentiated |
| Budget-aware spatial adaptive inference, BMVC 2024 | Multi-budget single model with spatial adaptivity | Budget-constrained FLOPs allocation predates B3's budget idea |
| Adaptive inspection planning (Bismut & Straub 2021) | Risk-based inspection vs fixed period | Same scheduling philosophy outside vision; supports the concept, kills novelty |
| Uncertainty quantification taxonomy (He/Jiang, ACM CSUR) | MC-dropout/ensemble/evidential confidence | Provides the confidence-signal machinery; not a scheduling contribution |

## 3. Novelty-risk assessment: HIGH RISK

A generic "risk + staleness scheduler" is not novel: AoI scheduling, adaptive
inspection, and per-ROI adaptive inference all predate it. The only defensible
contribution would be a concrete edge-systems instantiation (Nano, per-space
state, microsecond-scale overhead, provenance-bound evaluation) that
measurably beats B2's accuracy/invocation trade-off under a stated budget.
That demonstration does not exist.

## 4. Proposed B3 policy specification (for future work)

State per slot: last verified label, last verified timestamp, last change
score, consecutive-agreement counter, current risk score. Per observation:
risk = w1 * normalized change + w2 * (1 - confidence if available else 0.5) +
w3 * min(1, staleness / staleness_bound) + w4 * recent-flip penalty.
Invoke classifier if risk > invoke_threshold OR staleness >= staleness_bound
OR periodic audit fires. Under a per-cycle budget, invoke top-k risk slots.
All weights, thresholds, bound and budget are frozen on train/val data only —
never tuned on the CNRPark-EXT full-test set already used for B2 reporting.

## 5. Required inputs and state variables

Per-slot change score (exists: 32x32 diff), classifier confidence (MISSING:
SmallCNN argmax exposes no calibrated probability — requires calibration
work first), timestamps (available), recent history (available in replay),
budget counter (new), staleness bound (new config).

## 6. Computational overhead estimate

Risk scoring must cost microseconds per slot (a few NumPy ops, like the
0.074 ms change signal) or it defeats its purpose; measure separately against
the 5.57 ms classifier. Confidence calibration (temperature scaling) is a
one-time offline cost; MC-dropout/ensembles at inference time are likely too
heavy for the Nano and must be measured before adoption.

## 7. Failure modes and safeguards

Stale-state risk on missed events (bound: hard staleness cap + periodic audit);
oscillation from noisy change scores (bound: hysteresis + stabilization
count, as in Kim Alg.1); budget starvation of quiet slots (bound: audit
floor); miscalibrated confidence overweighting (bound: ablate with/without
confidence term). Every safeguard needs an ablation: full B3 vs no-confidence,
vs no-bound, vs fixed audit.

## 8. Fair evaluation protocol and decision: REVISE

Evaluate on held-out data with frozen parameters; report macro-F1, occupied
F1, accuracy, invocations, avoided fraction, missed/false-transition rates
with paired cluster-bootstrap CIs vs B0/B1/B2/P1; ablate each signal's
contribution. DECISION: REVISE — do not implement the full controller yet.
Next step is a synthetic-framework prototype plus a calibration study; only a
measured, budget-constrained win over B2 on unseen data would justify a
Nano implementation claim. P1's lesson stands: adaptation alone is not an
improvement until measured.

---

<a id="ablation-plan"></a>
## Ablation plan (reproducible; runner: `src/jetson_cv/replay/ablate.py`)

_Source: `docs/research/ablation_plan.md` (consolidated verbatim; original section order preserved)._ 

## Primary ablation table

| Experiment | Configuration | Status |
|---|---|---|
| Baseline | B0 always-on | runnable (needs obs source) |
| Fixed sampling | B1 period {2, 4, 8} | runnable |
| Trigger only (no audit) | B2 `thr` 12, `audit`=1e9 | runnable |
| Trigger + audit | B2 `thr` 12, `audit` 8 | runnable |
| Audit sensitivity | B2 `audit` in {2, 4, 8, 16} | runnable; historical val-grid + T2a/T2b points exist |
| Threshold sensitivity | B2 `thr` in {8, 12, 16} (+P1 hi/lo) | runnable; historical T2a/T2b points exist |
| Adaptive interval | P1 default vs tight (`audit_min` 2→4, `ns` 1→2) | runnable |
| Hysteresis on/off | P1 (stabilization) vs B2 (single threshold) same audit | runnable |

## What the runner saves per config

Config, policy, code commit SHA, dataset-manifest ref, model id, raw
per-observation decisions (+SHA-256), aggregated corrected metrics.
Command: `python -m jetson_cv.cli ablate --synthetic --outdir <dir>`
(synthetic fixtures labelled; real crops needed for evidence runs).

## Energy-vs-invocation rule

A 50% invocation cut is NOT a 50% energy saving: the change detector
(32×32 grayscale diff per space per observation) and periodic audit cost must
be measured separately. Claim energy only from `nano_power.py`/tegrastats
instrumentation, never from invocation counts.

## Current evidence (historical, tuning split)

Val grids (`grid_full_val.json` 24 configs, `grid_pklot_val.json` 24) hold
occupied-F1 + avoided per config — exact from records, tuning split only,
true macro NOT VERIFIED. T2a/T2b frozen configs (thr 16/audit 16) are the
high-threshold operating points. Test-split ablations require image reruns
(full CNR-EXT frozen-config comparison COMPLETED 2026-11-23 via Nano rerun: B0/B1/B2/P1 measured, not tuned. Threshold/audit sensitivity on the held-out test NOT performed - would be tuning on test; val-grid/T2 points remain the tuning-split evidence. PKLot BLOCKED).
