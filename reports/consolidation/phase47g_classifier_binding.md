# Phase 4.7G — Runtime classifier descriptor binding (evidence)

Host only: no camera, no Jetson, no SSH.

- Starting SHA: `03432e25f687786c029e65c4a923d1b2c0ee0785`
- Branch: `research/phase47g-classifier-binding`
- Device verification: **NOT RUN — intentionally host-only**

## Defect and fix

Phase 4.7F validated descriptor *structure* but never proved that the descriptor
described the callable actually used by `run_image_replay()`:

1. a custom callable without `threshold` passed validation with a plausible
   `injected_test_double` descriptor;
2. any callable could be labelled `actual_smallcnn` with a syntactically valid
   SHA/device pair;
3. `SmallCNNClassifier` did not retain the digest that `verify_weight_file()`
   had verified.

Fix: separation of concerns plus a binding check.

| Layer | Function | Responsibility |
|---|---|---|
| Schema | `events.validate_classifier_descriptor` | kinds, exact keys, strict JSON (`allow_nan=False`), finite threshold, lowercase 64-hex SHA, explicit device, opaque semantics |
| Derivation | `image_replay.derive_classifier_descriptor` | descriptor built **only** from the runtime object (exact type check, instance metadata) |
| Binding | `image_replay.bind_classifier_descriptor` | proves the object is a supported implementation whose own metadata matches the descriptor |

`compute_run_identity()` remains a descriptor/identity helper: it validates the
schema but receives no classifier, so it cannot independently prove runtime
behaviour. That limitation is now documented in the contracts.

## Binding matrix (verified by tests)

| Runtime classifier | Descriptor | Result |
|---|---|---|
| `MeanIntensityTestClassifier(127.5)` | matching | reproducible |
| `MeanIntensityTestClassifier(140.0)` | threshold 127.5 | rejected |
| subclass of the supported double | matching | rejected (exact type check) |
| unknown lambda | none | opaque, `reproducible: false` |
| custom callable with `.threshold = 127.5` | none / matching | opaque / **rejected** |
| unknown lambda | plausible actual-SmallCNN descriptor | rejected |
| loaded SmallCNN (verified SHA, cpu) | matching cpu | reproducible |
| loaded SmallCNN (verified SHA, cuda, fake torch) | matching cuda | reproducible |
| loaded SmallCNN (cpu) | descriptor says cuda | rejected |
| loaded SmallCNN | different valid SHA | rejected |
| `SmallCNNClassifier` with no verified SHA | any | never reproducible; explicit claim rejected |
| impostor object exposing `weight_sha256`/`device` | actual-SmallCNN descriptor | rejected (not the supported type) |

Representative rejection messages (no paths, no secrets):

```
reproducible injected_test_double requires the supported
MeanIntensityTestClassifier implementation; the supplied callable is 'Sneaky'
(pass an opaque descriptor for test doubles)

reproducible actual_smallcnn requires a loaded SmallCNNClassifier;
the supplied callable is 'function'

descriptor device 'cuda' does not match the classifier device 'cpu'
```

## Verified metadata from synthetic loader fixtures

```
verified sha == 188889c978c8a536e54c50e0c5e04aa460c5f2135705ed08c6a96f9354375bf0
device        == 'cpu'
derived       == {'kind': 'actual_smallcnn',
                  'weight_sha256': '188889c9…5bf0', 'device': 'cpu'}
SmallCNNClassifier(FakeModel(), FakeTorch(), 'cpu').weight_sha256 is None
```

`load_smallcnn_classifier()` stores exactly the digest returned by
`verify_weight_file()`; a mismatching expectation raises before any classifier
exists, so an unverified SHA can never become instance metadata.

## CLI

`tools/image_replay.py` derives the descriptor from the loaded object
(`derive_classifier_descriptor`), not from `--weights-sha256` / `--device`
arguments, so the CLI cannot assert metadata the object does not carry.

## Tests

| Suite | Result |
|---|---|
| `tests/unit/test_classifier_binding.py` (new) | **23 passed** |
| Full host gate | **913 passed, 0 failed** (unit 806, integration 107) |
| JUnit | `reports/quality/junit.xml` (counts read from the XML, not copied) |

Negative coverage: type substitution, fabricated threshold attribute, impostor
SHA/device object, SHA mismatch, device mismatch, missing verified SHA, and
lambda-as-SmallCNN. Existing 4.7B–4.7F replay, provenance, event, portability
and descriptor tests remain unchanged in intent and pass; the B2 golden tests
are untouched.

## Unchanged

B2 controller, event schema and event-id algorithm, frame counters, image
references, replay status semantics and CLI exit codes.

## Limitations

Synthetic weights and fake torch/model doubles only — no real checkpoint was
loaded in this phase (the real path still requires a verified weight file).
No ground truth, accuracy, FPS or power claim; no production ROI; the replay
chain is still not wired to CSI acquisition.
