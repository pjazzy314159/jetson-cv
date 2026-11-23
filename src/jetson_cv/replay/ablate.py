"""Reproducible policy ablation runner.

Sweeps trigger/audit/period/stabilization configs over observation sequences
using the corrected summarize(). Each experiment saves config, code commit,
dataset manifest ref, raw per-observation decisions, aggregated metrics and
environment — never just an aggregate number.

Ablation mapping (see docs/research/ablation_plan.md):
- trigger-only (no audit): B2 with audit = very large (no periodic re-check).
- hysteresis on/off: P1 (stabilization) vs B2 (single threshold).
- audit sensitivity: B2 over audit in {2, 4, 8, 16}.
- threshold sensitivity: B2 over thr in {8, 12, 16} (P1 uses thr_hi/thr_lo).
- adaptive interval: P1 with audit_min/max variations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import time

from . import run_policy, summarize


def _code_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            text=True).strip()
    except Exception:
        return "NOT AVAILABLE"


def run_ablation(observations, configs, clf, outdir,
                 dataset_manifest="NOT AVAILABLE", model_id="NOT AVAILABLE"):
    """observations: list of per-space [(ts, img, label)] sequences (or synthetic).
    configs: list of {"name", "policy", "cfg"} dicts.
    Returns path of the saved experiment record.
    """
    os.makedirs(outdir, exist_ok=True)
    record = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_commit": _code_sha(),
        "dataset_manifest": dataset_manifest,
        "model_id": model_id,
        "n_sequences": len(observations),
        "n_observations": sum(len(s) for s in observations),
        "results": {},
    }
    for spec in configs:
        name = spec["name"]
        all_recs = []
        for seq in observations:
            recs, _ = run_policy(list(seq), clf, spec["policy"],
                                 copy.deepcopy(spec.get("cfg", {})))
            all_recs.append(recs)
        metrics = summarize(all_recs)
        decisions_path = os.path.join(outdir, "decisions_%s.json" % name)
        with open(decisions_path, "w", encoding="utf-8") as f:
            json.dump([[ {"i": r["i"], "label": r["label"], "state": r["state"],
                           "invoked": bool(r["invoked"])} for r in recs]
                        for recs in all_recs], f)
        record["results"][name] = {
            "policy": spec["policy"], "cfg": spec.get("cfg", {}),
            "metrics": metrics,
            "decisions_sha256": hashlib.sha256(
                open(decisions_path, "rb").read()).hexdigest(),
        }
    rec_path = os.path.join(outdir, "ablation_record.json")
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return rec_path


def default_configs():
    cfgs = [
        {"name": "B0_always", "policy": "B0", "cfg": {}},
        {"name": "B1_period4", "policy": "B1", "cfg": {"period": 4}},
        {"name": "B2_trigger_only", "policy": "B2",
         "cfg": {"thr": 12.0, "audit": 10 ** 9}},
        {"name": "B2_audit8", "policy": "B2",
         "cfg": {"thr": 12.0, "audit": 8}},
    ]
    for audit in (2, 4, 16):
        cfgs.append({"name": "B2_audit%d" % audit, "policy": "B2",
                     "cfg": {"thr": 12.0, "audit": audit}})
    for thr in (8.0, 16.0):
        cfgs.append({"name": "B2_thr%d" % int(thr), "policy": "B2",
                     "cfg": {"thr": thr, "audit": 8}})
    cfgs += [
        {"name": "P1_adaptive", "policy": "P1",
         "cfg": {"thr_hi": 14.0, "thr_lo": 8.0, "ns": 1,
                 "audit_init": 8, "audit_min": 2, "audit_max": 8}},
        {"name": "P1_tight", "policy": "P1",
         "cfg": {"thr_hi": 14.0, "thr_lo": 8.0, "ns": 2,
                 "audit_init": 8, "audit_min": 4, "audit_max": 8}},
    ]
    return cfgs
