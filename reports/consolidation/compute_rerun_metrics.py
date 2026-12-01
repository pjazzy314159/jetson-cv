"""Compute corrected metrics from the Nano per-observation rerun dump.

Input: experiments/benchmarks/jetson/rerun_full_corrected.json
(fetch of /tmp/rerun_full_corrected.json via authenticated SSH access).
- Per-policy corrected summarize() (true macro-F1, accuracy, confusion).
- Paired cluster bootstrap (space clusters) for B2-vs-B0 and P1-vs-B0 diffs.
Output: experiments/results/metrics_full_test.v3.json (VERIFIED recompute).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from jetson_cv.metrics.statistics import paired_cluster_bootstrap  # noqa: E402
from jetson_cv.replay import summarize  # noqa: E402

SRC = (r"E:\LAB\jetson-cv\experiments\benchmarks\jetson"
       r"\rerun_full_corrected.json")
OUT = r"E:\LAB\jetson-cv\experiments\results\metrics_full_test.v3.json"

d = json.load(open(SRC, encoding="utf-8"))
prov = d["provenance"]
policies = {}
clusters = {}
for pol, seqs in d["policies"].items():
    all_recs = [[{"i": i, "label": lab, "state": st, "invoked": bool(inv)}
                 for i, (lab, st, inv) in enumerate(seq)] for seq in seqs]
    policies[pol] = summarize(all_recs)
    cc = []
    for seq in seqs:
        c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for lab, st, _inv in seq:
            if st == 1 and lab == 1:
                c["tp"] += 1
            elif st == 1:
                c["fp"] += 1
            elif lab == 1:
                c["fn"] += 1
            else:
                c["tn"] += 1
        cc.append(c)
    clusters[pol] = cc

comparisons = {}
for cand in ("B2", "P1", "B1"):
    comparisons[cand + "_vs_B0"] = paired_cluster_bootstrap(
        clusters[cand], clusters["B0"],
        metrics=("macro_f1", "occupied_f1", "accuracy"),
        n_boot=10000, seed=20261123, resampling_unit="parking-space sequence")

v3 = {
    "run_id": "CREDIT_FULL_RERUN_NANO_V3_VERIFIED",
    "status": "measured",
    "task": "occupancy",
    "dataset": "CNRPark-EXT full test (18,982 obs, 960 spaces, 3 days)",
    "split": "day-separated 2015-11-20/2015-12-22/2016-01-18",
    "device": "jetson-nano-A02 (torch CUDA SmallCNN, frozen_full config)",
    "created_utc": prov.get("run_utc_start"),
    "provenance": prov,
    "correction": ("true binary macro-F1 recomputed from per-observation "
                   "(label, state, invoked) dump; supersedes v2 NOT VERIFIED"),
    "policies": policies,
    "paired_cluster_bootstrap": comparisons,
}
json.dump(v3, open(OUT, "w", encoding="utf-8"), indent=1)
for pol, m in policies.items():
    print(pol, "n=%d inv=%d macro=%.4f occF1=%.4f acc=%.4f avoided=%.3f" % (
        m["n"], m["invocations"], m["macro_f1"], m["f1"], m["accuracy"],
        m["avoided_frac"]))
for k, c in comparisons.items():
    print(k, c["estimate_diff_a_minus_b"], c["ci_diff_a_minus_b"])
