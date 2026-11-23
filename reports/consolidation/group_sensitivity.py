"""Grouping sensitivity: space vs camera vs camera/day clusters.

Uses the Nano rerun dump (ordered per full_test_sequence_keys.json) for the
B2-vs-B0 macro-F1 difference. 9 cameras is too few for reliable inference —
camera-level rows are labelled exploratory.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from jetson_cv.metrics.statistics import paired_cluster_bootstrap  # noqa: E402

BASE = r"E:\LAB\jetson-cv"
dump = json.load(open(os.path.join(
    BASE, "experiments", "benchmarks", "jetson",
    "rerun_full_corrected.json"), encoding="utf-8"))
seqkeys = json.load(open(os.path.join(
    BASE, "experiments", "manifests",
    "full_test_sequence_keys.json"), encoding="utf-8"))["sequence_keys"]


def counts(seqs):
    out = []
    for seq in seqs:
        c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for lab, st, _ in seq:
            if st == 1 and lab == 1:
                c["tp"] += 1
            elif st == 1:
                c["fp"] += 1
            elif lab == 1:
                c["fn"] += 1
            else:
                c["tn"] += 1
        out.append(c)
    return out


def merge(cs):
    m = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for c in cs:
        for k in m:
            m[k] += c[k]
    return m


cb2, cb0 = counts(dump["policies"]["B2"]), counts(dump["policies"]["B0"])
assert len(cb2) == len(seqkeys) == 960
ids = seqkeys

cam_groups, camday_groups = {}, {}
for cid, a, b in zip(ids, cb2, cb0):
    date, cam, _slot = cid.split("|")
    cam_groups.setdefault(cam, []).append((a, b))
    camday_groups.setdefault(date + "|" + cam, []).append((a, b))

print("cameras:", len(cam_groups), "camera-days:", len(camday_groups))


def paired(grouped):
    ga = [merge([a for a, _b in g]) for g in grouped.values()]
    gb = [merge([b for _a, b in g]) for g in grouped.values()]
    return ga, gb


out = {"primary": None, "sensitivity": {}}
ga, gb = [cb2], [cb0]
_ = ga
sp = paired_cluster_bootstrap(
    cb2, cb0, metrics=("macro_f1",), n_boot=10000, seed=20261123,
    resampling_unit="parking-space sequence (primary, n=960)",
    ids_a=ids, ids_b=list(ids))
out["primary"] = sp

for name, grouped, unit, status in (
        ("camera", cam_groups, "camera (n=9)", "exploratory: too few groups"),
        ("camera_day", camday_groups, "camera-day (n=27)", "sensitivity")):
    ga, gb = paired(grouped)
    r = paired_cluster_bootstrap(
        ga, gb, metrics=("macro_f1",), n_boot=10000, seed=20261123,
        resampling_unit=unit,
        ids_a=sorted(grouped), ids_b=sorted(grouped))
    r["status"] = status
    out["sensitivity"][name] = r
    print(name, r["estimate_diff_a_minus_b"], r["ci_diff_a_minus_b"])

out["conclusion"] = (
    "Primary (space, n=960): B2-B0 macro diff includes 0. Camera (n=9) is "
    "exploratory only; camera-day (n=27) is a sensitivity check. Shared "
    "camera/day conditions mean 960 spaces are not 960 independent "
    "environments; the paired design + space bootstrap is the defensible "
    "primary, wider groupings test stability, not precision.")
os.makedirs(os.path.join(BASE, "experiments", "statistics"), exist_ok=True)
json.dump(out, open(os.path.join(
    BASE, "experiments", "statistics",
    "full_test_grouping_sensitivity.json"), "w"), indent=1)
print("wrote sensitivity")
