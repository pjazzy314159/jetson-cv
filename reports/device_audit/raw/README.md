# Device script provenance

Three public copies replace device-specific home paths with paths relative to
the executing user's home. The replay example uses `$HOME`. The benchmark
logic and recorded outputs are preserved. Historical hash checks apply to the
original snapshots. The public copies have separate hashes.

All original blobs remain available at commit
`434d66fa1afbb70c17a71f72a2bdf6657d43a233` under these same paths. The hashes
below are SHA-256 over Git blob contents, with LF line endings. To recover
the exact original bytes, use the Git object named
`<commit>:reports/device_audit/raw/<filename>`.
Use those original bytes for the recompute CLI's `--pipeline-code` and
`--runner-code` checks. The integration tests read the pinned blobs locally
from Git and verify their hashes through the CLI.

| Script | Original SHA-256 | Public copy SHA-256 |
| --- | --- | --- |
| [bench_components.py](bench_components.py) | `aac3c0cfce5844b595026e007c64aa5763fb7c9eccda293d1f059c08f9fccb98` | `93bd2b726b81a370c1a622e6c9d28dbc6dc9e7b54355b6927dedc0a017035ab8` |
| [nano_replay.py](nano_replay.py) | `897edc49034cd4a3fbd73ca8030d8ec5bf5478526e098394861ddf007e363303` | `f1d041fda41a76c12922fc21eaf71ce78296cb5a6b1fd9b83106bfb37e4d25ea` |
| [rerun_full_corrected.py](rerun_full_corrected.py) | `9052fc0f6f72629a8b0cbcd4eb1cd493a84c51bfd58ad2d29f19f9613ed7d41f` | `54ac860642ece1906c0fc8be59207ff6cd200e15c5976e45ef4bb9ee7167fbd1` |

`probe_stack.py` and `vercheck.py` required no edits. Their dependency and
CUDA probes are generic. Dataset names, file basenames, and temporary output
locations are retained to explain how the evidence was generated.

Device verification remains NOT RUN — intentionally host-only.
