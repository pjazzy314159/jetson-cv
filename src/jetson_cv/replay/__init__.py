"""Change-triggered occupancy replay (vendored, with documented correction).

Provenance: D:\\credit_submission\\parking_thesis_credit_20261016\\laptop\\
experiments\\jetson-feasibility\\policies.py (credit-submission package with
per-file SHA-256 in its MANIFEST.csv). Copied intact, then CORRECTED 2026-11-23 (macro_f1 fix; run_policy unchanged) in
``_policies_vendored.py``; this module re-exports the public API and documents
the operational contract. Original files are never edited in place.

Policies: B0 always-on, B1 fixed-period, B2 change-triggered + periodic audit,
P1 adaptive interval. Label-blind triggers (images only); labels for metrics only.
Frozen rules R1-R5: caller supplies pre-filtered eligible observations,
day-separated splits, identical initial states and classifier outputs.
"""

from ._policies_vendored import run_policy, sig_small, summarize  # noqa: F401

__all__ = ["run_policy", "sig_small", "summarize"]

