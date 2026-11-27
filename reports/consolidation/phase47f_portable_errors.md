# Phase 4.7F — Portable error boundaries and provenance completeness (evidence)

Host only: no camera, no Jetson, no SSH.

- Starting SHA: `c8a78b6359fa3dc584c43c038d3c4942c79c2e9d`
- Branch: `research/phase47f-portable-errors-provenance`
- Device verification: **NOT RUN — intentionally host-only**

## Defects and fixes

### 1. Local paths in error messages

| Path | Before | After |
|---|---|---|
| rejected explicit `image_labels` | `image label 0 ('C:\Users\…\f.png') is not a portable relative reference` | `image label 0 is not a portable relative reference (absolute, drive-qualified, UNC, parent-traversal or control-character labels are rejected)` |
| missing image file | `manifest image(s) not found: 'C:\Users\…\gone.png'` | `manifest image(s) not found: frame 0 (frame_0000-gone.png)` |
| manifest entry type | `manifest entry 0 must be a non-empty path string, got 123` | `manifest entry 0 must be a non-empty path string` |

A third leak was found during the audit: `run_image_replay()` hashed content
**before** `source.open()` existence checks, so a missing image surfaced as a
raw `FileNotFoundError` carrying the absolute path through the CLI. The source
is now opened (and its portable error raised) before any hashing; hashing then
happens inside the `try`/`finally` that closes the source.

Portable labels keep the basename by design (`frame_0000-gone.png`); they never
contain a drive letter, username, home directory, temporary root or UNC share.

### 2. `sanitize_image_ref()` control characters

Control characters are now checked on the **raw** value before trimming, so
leading/trailing `\t`, `\n`, `\r`, `\x00` and `\x07` are rejected instead of
being stripped away. Only ordinary surrounding spaces are trimmed; ordinary
normalizations (`./frames/a.png` → `frames/a.png`, `frames\a.png` →
`frames/a.png`) are unchanged.

### 3. `actual_smallcnn` descriptor completeness

| Input | Result |
|---|---|
| valid SHA + `cpu` / `cuda` | reproducible descriptor |
| valid SHA, **no device** | auto-build → `{"kind": "actual_smallcnn", "opaque": true}` (non-reproducible); explicit descriptor → `ValueError: actual_smallcnn descriptor requires an explicit execution device (cpu, cuda)` |
| no SHA | same split: auto-build opaque, explicit rejected |
| unsupported device | `ValueError: unsupported device 'tpu' (expected one of cpu, cuda)` |
| uppercase/short/non-hex SHA | `ValueError` |

Documented policy: `build_classifier_descriptor()` **degrades to opaque** when
it cannot describe the classifier; `validate_classifier_descriptor()` **rejects**
a supplied descriptor that claims more than it can support. Callers cannot
bypass either by calling `compute_run_identity()` directly — it validates every
descriptor (including rejecting `NaN`/`Infinity` via `json.dumps(allow_nan=False)`).

## Event ordinal consistency

`image_id` ordinals must equal `frame_index`:

```
image_id ordinal 5 does not match frame_index 2
```

This is additive: the schema version and `event_id` algorithm are unchanged, and
all committed Phase 4.7D/4.7E artifacts still validate.

## Determinism

Successful replays fed by **absolute** manifest entries in two different
directory roots remain byte-identical (reports and JSONL) — asserted in
`test_absolute_manifest_replay_still_byte_deterministic`, which also proves the
run id is content-based rather than path-based.

## Tests

| Suite | Result |
|---|---|
| `tests/unit/test_portable_errors.py` (new) | 52 passed |
| Full host gate (`-m "not jetson and not infra"`) | see quality README / JUnit |

JUnit: `reports/quality/junit.xml`.

## Limitations

Synthetic imagery; no ground truth; no accuracy/FPS/power claim; no production
ROI; the replay chain is still not wired to CSI acquisition.
