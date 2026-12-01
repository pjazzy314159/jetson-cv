# Phase 4.4A manifest forensics (READ-ONLY audit, Jetson device)

No files were modified on the host or the Nano. No conformance run occurred.
No inference or model loading was performed. `nano_replay.py` was read as
plain text only, never imported.

## Actual `full_days.json` structure (device: `<device-home>/full_days.json`)

- Root JSON type: `dict`, **960** top-level keys.
- Key format: `DATE|CAM|SPACE`, e.g. `2015-11-20|01|184` (date, camera `01`,
  parking space `184`).
- Each value is a **list containing exactly one nested sequence**
  (`Counter({1: 960})` over outer value lengths).
- The nested sequence is a chronological list of `[relative_path, label]`
  pairs (rel: non-empty `str` under `SPOT`; label: `int` 0/1), 30-minute
  steps `07.10` → `16.40` for one camera/space (e.g.
  `OVERCAST/2015-11-20/camera1/O_2015-11-20_07.10_C01_184.jpg`).
- Inner sequence lengths: `{19: 420, 20: 412, 22: 74, 21: 54}`.
- Total observations: **18,982** (matches the historical experiment).
- Empty sequences: 0. Malformed entries: 0. All 18,982 relative paths unique.
- First 10 sorted keys: `2015-11-20|01|184` … `2015-11-20|01|193`.

## Reference interpretation (`<device-home>/nano_replay.py`, 194 lines)

- L153–154: manifest loaded directly from `<device-home>/full_days.json`.
- L167–168: `for key, segs in manifest.items():` / `for seg in segs:` —
  keys iterated unsorted, no date/camera/space regrouping.
- L170–175: each `seg` becomes one `(image, label)` list passed whole to
  `run_policy(seq, ...)` (L35–36: "seq: list of (img_bgr, label)").
- Each top-level key therefore identifies **one independent parking-space
  sequence**; one value never holds multiple independent segments in the
  actual artifact. The reference imposes no ≥2-segments-per-key requirement.

## Previous incorrect assumption

The Phase 4.3 harness predeclared `sorted(manifest.keys())[0]`, first 2
**segments under that one key** (`select_samples`, `SAMPLE_SELECTION`). The
synthetic fixture `manifest_two_segments()` encoded the same assumption
(`{"b-key": [seg0, seg1], …}`), and `test_insufficient_segments_rejected`
codified the real device shape as invalid input — which is why the fixture
passed while the device manifest could never satisfy the contract
(`ValueError: not enough segments for conformance sample` → `NOT_RUN`).

## Amended deterministic rule (Phase 4.4B, explicit pre-execution amendment)

1. Sort all top-level manifest keys lexicographically.
2. Require at least two valid top-level keys; select the first two.
3. Require each selected key's value to be a list with exactly one nested
   sequence; unwrap that single sequence.
4. Preserve stored observation order; take the first `--limit` observations
   per sequence; never concatenate across keys; fresh controller per
   sequence.
5. Audit control unchanged: repeat the first crop of the first selected
   sequence ×10 (exercises first classification + periodic audit at the 9th
   observation when the change trigger does not fire earlier).

Expected selection for the actual manifest with `--limit 9` (18 total):

| Sequence | Manifest key | Original | Selected |
|---|---|---:|---:|
| 0 | `2015-11-20\|01\|184` | 20 | 9 |
| 1 | `2015-11-20\|01\|185` | 20 | 9 |

- Sequence 0 labels: `[1,1,1,1,1,0,0,0,0]`; paths
  `O_2015-11-20_07.10_C01_184.jpg` → `O_2015-11-20_11.10_C01_184.jpg`.
- Sequence 1 labels: `[0,0,0,0,0,0,0,0,0]`; paths
  `O_2015-11-20_07.10_C01_185.jpg` → `O_2015-11-20_11.10_C01_185.jpg`.
- All 18 selected crops verified present under `<device-home>/spotfull`.

This amendment replaces — not silently reinterprets — the original protocol.
No Nano conformance has been executed under either rule.
