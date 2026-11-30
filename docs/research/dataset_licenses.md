# Dataset licenses (per-dataset terms — no single license applies)

Source: credit package `laptop/research/data-audit.md` (verified from files).

| Dataset | Scale (credit audit) | License | Redistribution in this repo |
|---|---|---|---|
| CNRPark-EXT | 4,081 frames / 144,965 patches, 9 cameras | ODbL 1.0, direct download, no account | Manifest + acquisition notes only; NO raw images |
| PKLot | 12,417 frames / ~695,899 patches, 3 lots | CC-BY 4.0 with citation | Manifest + acquisition notes only; NO raw images |
| PLds | via original authors | Request from authors; NOT redistributed via MetaPKLot repo | Access checklist only; LODO fold BLOCKED without it |
| UFPR-ALPR | fallback perception only | Per UFPR-ALPR terms (download approved per course mail) | NOT a MetaPKLot substitute; no occupancy/dwell/spot protocol |

Rules: never commit raw datasets, annotations, or identifiable plates/faces.
 Splits must be day-separated (frozen R1-R5); target camera/day never in training.

## Cross-dataset (LODO) protocol

- Verify the official protocol against the original paper and challenge
  materials before running or reporting anything.
- LODO holds out an entire dataset/domain for testing and rotates the held-out
  dataset. No target-domain leakage in training or tuning.
- Record exclusions and potential selection bias; report per-fold results and
  variability, not a single pooled number.
- PLds access limitations stay explicit: never silently substitute another
  dataset and claim complete LODO compliance.
- Licensing and redistribution conditions are source-specific; do not assume
  one uniform license.
