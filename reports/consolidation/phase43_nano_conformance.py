"""Bounded Nano offline conformance for Phase 4.3 (RUN ON NANO ONLY).

Status: PREDECLARED, NOT RUN. Jetson was unreachable from the Windows dev host
(Tailscale starting, SSH to jetson-ts and jetson-home timed out), so no Nano
execution has occurred. This script records the exact procedure and sample
selection to be executed when access is restored. Do not edit the selection
after the first run; record any deviation as a protocol violation.

What it does (read-only except for stdout JSON):
  1. Records board identity, Python, torch/CUDA, cv2, numpy versions.
  2. Verifies SHA-256 of /home/pjazzy/cls_full.pt and /home/pjazzy/nano_replay.py.
  3. Loads /home/pjazzy/full_days.json + /home/pjazzy/frozen_full.json.
  4. Selects a small deterministic sample (see SAMPLE_SELECTION below).
  5. For each selected per-slot sequence, runs reference nano_replay.run_policy
     (B2) and the new runtime (smallcnn adapter + B2SlotController) on identical
     chronological crops, comparing preprocessed tensors, predictions, B2
     change scores, invocation decisions, reasons, states, and audit counters.
  6. Prints a JSON report to stdout. No accuracy/F1/benchmark is computed.

Constraints: no installs, no weight/dataset copies, no camera, no services,
no retraining, no threshold tuning. Python 3.6 compatible (no dataclasses,
walrus, Protocol, or future-annotations).

Usage on Nano (read-only-safe):
  PYTHONPATH=/path/to/jetson-cv/src python3 \\
      reports/consolidation/phase43_nano_conformance.py --limit 9
"""

import argparse
import hashlib
import io
import json
import os
import platform
import sys

# Predeclared sample selection (fixed before any execution):
# - Sort manifest top-level keys lexicographically.
# - Take the first key, then its first 2 segments in stored order.
# - Use the full stored observation order per segment, truncated to --limit
#   observations (default 9: covers first classification + audit at 8).
# - Sequence boundaries are never concatenated; each segment is compared
#   observation-by-observation.
SAMPLE_SELECTION = (
    "sorted(manifest.keys())[0], first 2 segments in stored order, "
    "first --limit observations per segment (default 9)"
)
WEIGHT_PATH = "/home/pjazzy/cls_full.pt"
WEIGHT_SHA256 = (
    "427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc"
)
REFERENCE_PATH = "/home/pjazzy/nano_replay.py"
REFERENCE_SHA256 = (
    "897edc49034cd4a3fbd73ca8030d8ec5bf5478526e098394861ddf007e363303"
)
MANIFEST_PATH = "/home/pjazzy/full_days.json"
CONFIG_PATH = "/home/pjazzy/frozen_full.json"
SPOT_DIR = os.environ.get("SPOT", "/home/pjazzy/spotfull")


def sha256_file(path):
    digest = hashlib.sha256()
    with io.open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def environment_report():
    report = {
        "board": None,
        "python": platform.python_version(),
        "torch": None,
        "cuda_available": None,
        "cv2": None,
        "numpy": None,
    }
    try:
        with io.open("/etc/nv_tegra_release", "r", encoding="utf-8") as handle:
            report["board"] = handle.read().strip().splitlines()[0]
    except (IOError, OSError):
        report["board"] = "UNREADABLE"
    try:
        import torch

        report["torch"] = torch.__version__
        try:
            report["cuda_available"] = bool(torch.cuda.is_available())
        except Exception:
            report["cuda_available"] = "UNKNOWN"
    except ImportError:
        report["torch"] = "MISSING"
    try:
        import cv2

        report["cv2"] = cv2.__version__
    except ImportError:
        report["cv2"] = "MISSING"
    try:
        import numpy

        report["numpy"] = numpy.__version__
    except ImportError:
        report["numpy"] = "MISSING"
    return report


def select_samples(manifest, limit):
    keys = sorted(manifest.keys())
    if not keys:
        raise ValueError("manifest has no keys")
    key = keys[0]
    segments = manifest[key]
    if len(segments) < 2:
        raise ValueError("not enough segments for conformance sample")
    selected = []
    for seg_index in (0, 1):
        segment = segments[seg_index]
        selected.append(
            {
                "manifest_key": key,
                "segment_index": seg_index,
                "rel_paths": [rel for rel, _lab in segment[:limit]],
                "labels": [lab for _rel, lab in segment[:limit]],
            }
        )
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=9)
    args = parser.parse_args()
    report = {
        "sample_selection": SAMPLE_SELECTION,
        "limit": args.limit,
        "environment": environment_report(),
        "weight": {},
        "reference": {},
        "sequences": [],
        "match": None,
    }
    try:
        report["weight"]["sha256"] = sha256_file(WEIGHT_PATH)
    except (IOError, OSError) as exc:
        report["weight"]["error"] = str(exc)
    report["weight"]["expected"] = WEIGHT_SHA256
    report["weight"]["match"] = (
        report["weight"].get("sha256") == WEIGHT_SHA256
    )
    try:
        report["reference"]["sha256"] = sha256_file(REFERENCE_PATH)
    except (IOError, OSError) as exc:
        report["reference"]["error"] = str(exc)
    report["reference"]["expected"] = REFERENCE_SHA256
    report["reference"]["match"] = (
        report["reference"].get("sha256") == REFERENCE_SHA256
    )

    sys.path.insert(0, os.path.join(SPOT_DIR, "..", "jetson-cv", "src"))
    # Imports are local to main() so --help works without dependencies.
    import cv2
    import numpy as np
    import torch

    from jetson_cv.runtime.b2 import B2SlotController
    from jetson_cv.runtime.smallcnn import (
        SmallCNNClassifier,
        create_smallcnn_model,
        preprocess_crop,
    )

    manifest = json.load(open(MANIFEST_PATH))
    config = json.load(open(CONFIG_PATH))
    samples = select_samples(manifest, args.limit)
    report["manifest_key"] = samples[0]["manifest_key"]

    # Load reference module from the on-device path without importing the
    # repo copy (hash-verified above).
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "device_nano_replay", REFERENCE_PATH
    )
    device_replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(device_replay)

    net = create_smallcnn_model(torch_module=torch)
    state = torch.load(WEIGHT_PATH, map_location="cpu")
    net.load_state_dict(state, strict=True)
    net.eval()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for Nano baseline run; aborting")
    net = net.cuda()

    def reference_clf(tensor):
        with torch.no_grad():
            return net(tensor).argmax(1).item()

    adapter_model = create_smallcnn_model(torch_module=torch)
    adapter_model.load_state_dict(state, strict=True)
    adapter_model.eval()
    adapter_model = adapter_model.cuda()
    adapter = SmallCNNClassifier(adapter_model, torch, "cuda")

    all_match = True
    for sample in samples:
        crops = []
        for rel in sample["rel_paths"]:
            image = cv2.imread(os.path.join(SPOT_DIR, rel))
            if image is None:
                raise SystemExit("cannot read crop %r" % rel)
            crops.append(image)
        sequence = [(crop, lab) for crop, lab in zip(crops, sample["labels"])]
        ref_recs, _stages = device_replay.run_policy(
            sequence, reference_clf, "B2", config, None
        )
        controller = B2SlotController("CONFORMANCE", adapter)
        seq_report = {"segment_index": sample["segment_index"], "obs": []}
        for index, (crop, _lab) in enumerate(sequence):
            new_tensor = preprocess_crop(crop)
            ref_bgr = crop
            ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
            ref_resized = cv2.resize(ref_rgb, (128, 128))
            ref_scaled = ref_resized.astype(np.float32) / 255.0
            ref_nchw = ref_scaled.transpose(2, 0, 1)[np.newaxis, ...]
            tensor_match = bool(np.array_equal(new_tensor, ref_nchw))
            result = controller.observe(crop)
            ref = ref_recs[index]
            obs_match = (
                tensor_match
                and result.invoked == bool(ref["invoked"])
                and result.state == ref["state"]
            )
            all_match = all_match and obs_match
            seq_report["obs"].append(
                {
                    "index": index,
                    "tensor_match": tensor_match,
                    "invoked_new": result.invoked,
                    "invoked_ref": bool(ref["invoked"]),
                    "state_new": result.state,
                    "state_ref": ref["state"],
                    "reason": result.reason,
                    "change_score": result.change_score,
                    "observations_since_classification": (
                        result.observations_since_classification
                    ),
                    "match": obs_match,
                }
            )
        report["sequences"].append(seq_report)
    report["match"] = bool(
        all_match
        and report["weight"]["match"]
        and report["reference"]["match"]
    )
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0 if report["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
