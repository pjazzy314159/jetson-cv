# B3: Risk- and Staleness-Aware Per-Slot Inference Scheduling (candidate)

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
