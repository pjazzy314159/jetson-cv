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

## Cross-dataset evaluation

Cross-dataset evaluation follows the LODO protocol in
`benchmark_protocols.md` (same document set, Benchmark protocols section):
hold out an entire dataset/domain for testing and rotate the held-out set.
The PLds row above is the access record; licensing and redistribution
conditions remain source-specific (no uniform license applies).
