# Phase 4.7H — Verified SmallCNN Metadata Construction Guard

- **Branch**: `research/phase47h-verified-metadata-guard` (not merged into `main`)
- **Starting commit**: `624a73241295ae1f4d5bf67bda6b87a09d0b7243`
- **Device verification**: `NOT RUN — intentionally host-only`

## Problem

`SmallCNNClassifier.__init__(self, model, torch_module, device, weight_sha256=None)` previously accepted an optional `weight_sha256` argument from any caller. Although it validated hex format, it did not verify any weight file, allowing a direct caller to construct an exact `SmallCNNClassifier` with an arbitrary valid-looking SHA-256 and pass runtime binding as reproducible.

## Solution

1. **Removed `weight_sha256` from `SmallCNNClassifier.__init__`**:
   - `SmallCNNClassifier(model, torch_module, device)` always initializes `self._weight_sha256 = None`.
   - Passing `weight_sha256=...` to the public constructor raises `TypeError`.
   - `weight_sha256` remains a read-only `@property`.
2. **Added loader-only internal factory**:
   - `SmallCNNClassifier._from_verified_weights(model, torch_module, device, verified_sha256, _token=None)` checks a module-private `_VERIFICATION_TOKEN = object()` sentinel before attaching the verified digest.
   - `load_smallcnn_classifier()` is the sole caller passing `_token=_VERIFICATION_TOKEN` with the digest returned by `verify_weight_file(weight_path, expected_sha256)`.

## Verification

- `tests/unit/test_classifier_binding.py`: 29 tests (23 existing Phase 4.7G + 6 new Phase 4.7H tests covering public constructor rejection, read-only `weight_sha256`, internal token guard, loader digest provenance from `verify_weight_file()`, mismatching SHA rejection, and failed model load).
- `tests/integration/test_consistency.py`: passes after updating `reports/quality/README.md` to `919` (`812` unit + `107` integration).
- Full host-only pytest gate (`.\.venv\Scripts\python.exe -m pytest -q -m "not jetson and not infra" --junitxml=reports/quality/junit.xml`): 919 total tests in `reports/quality/junit.xml`. On this Windows host, `test_reference_architecture_structure_real_torch` fails with `OSError: [WinError 4551]` due to an Application Control policy blocking `.venv\Lib\site-packages\torch\lib\shm.dll`; all 918 other host-only tests pass.

## Limitations

- This is an API/provenance integrity guard against accidental or caller-asserted metadata, not a security boundary against arbitrary Python code with module introspection.
- Device verification was intentionally not run (`NOT RUN — intentionally host-only`).
