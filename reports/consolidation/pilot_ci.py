"""Pilot B0 uncertainty: paired cluster bootstrap over parking spaces.

Clusters: (cam, slot) sequences from preds_laptop.jsonl (1906 obs).
Policy: B0 always-on (states = classifier preds). 10,000 resamples, seed fixed.
Output: experiments/statistics/pilot_b0_macro_ci.json
Single-policy CIs are legitimate here; B2-vs-B0 paired CIs on full data remain
BLOCKED (no per-sequence label+state records for gated policies).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from jetson_cv.metrics.statistics import paired_cluster_bootstrap

PREDS = (r"D:\credit_submission\parking_thesis_credit_20261016\laptop"
         r"\experiments\jetson-feasibility\logs\preds_laptop.jsonl")
OUT = r"E:\LAB\jetson-cv\experiments\statistics\pilot_b0_macro_ci.json"

spaces = {}
with open(PREDS, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        spaces.setdefault((r["cam"], r["slot"]), {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        c = spaces[(r["cam"], r["slot"])]
        y, p = r["label"], r["pred"]
        if p == 1 and y == 1:
            c["tp"] += 1
        elif p == 1:
            c["fp"] += 1
        elif y == 1:
            c["fn"] += 1
        else:
            c["tn"] += 1

clusters = list(spaces.values())
print("spaces:", len(clusters), "obs:", sum(sum(c.values()) for c in clusters))
res = paired_cluster_bootstrap(
    clusters,
    metrics=("macro_f1", "occupied_f1", "accuracy", "free_f1"),
    n_boot=10000, seed=20261123, resampling_unit="parking-space sequence")
res["scope"] = ("pilot B0 always-on, CNRPark-EXT 2016-01-18 2-camera subset, "
                "1906 obs; states = classifier predictions")
res["provenance"] = ("preds_laptop.jsonl sha "
                     "0c004f5b31d7416a (first 16); fixed seed 20261123")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
for m in ("macro_f1", "occupied_f1", "accuracy"):
    print(m, res["estimate_a"][m], res["ci_a"][m])
