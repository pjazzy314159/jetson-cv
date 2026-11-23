"""Lightweight consistency gate: stale phrases, counts, cross-file numbers.

Fails on: known-stale assertions, junit failures, count mismatches,
v3 headline numbers disagreeing across artifacts, placeholder timestamps.
Does NOT re-run heavy recomputation (see `cli recompute`).
"""
import csv
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

BASE = r"E:\LAB\jetson-cv"
FAIL = []


def fail(msg):
    FAIL.append(msg)
    print("INCONSISTENT: " + msg)


STALE = [
    "rerun in progress",
    "still planned",
    "paired CIs BLOCKED",
    "baseline table NOT yet transcribed",
    "transcription (paper located, numbers pending)",
]
DOCS = ["docs/research/experimental_protocol_v2.md",
        "docs/research/data_reconstruction_report.md",
        "docs/research/ablation_plan.md",
        "docs/research/literature_review.md",
        "README.md"]


def check_stale():
    for rel in DOCS:
        t = io.open(os.path.join(BASE, rel), encoding="utf-8-sig").read()
        for s in STALE:
            if s in t:
                fail("%s contains stale phrase %r" % (rel, s))


def check_junit():
    root = ET.parse(os.path.join(BASE, "reports", "quality",
                                 "junit.xml")).getroot().find("testsuite")
    n, f, e = int(root.get("tests")), int(root.get("failures")), int(root.get("errors", 0))
    if f or e:
        fail("junit has failures=%d errors=%d" % (f, e))
    print("junit tests=%d failures=%d errors=%d" % (n, f, e))
    return n


def check_counts(n):
    t = io.open(os.path.join(BASE, "reports", "quality", "README.md"),
                encoding="utf-8-sig").read()
    m = re.search(r"Unit: (\d+).*Integration: (\d+)", t)
    if not m:
        fail("quality README has no Unit/Integration counts")
        return
    u, it = int(m.group(1)), int(m.group(2))
    if u + it != n:
        fail("quality README %d+%d != junit %d" % (u, it, n))
    if (u, it) != (44, 40):
        fail("expected 44 unit + 40 integration, README says %d + %d" % (u, it))


def check_v3_numbers():
    v3 = json.load(open(os.path.join(
        BASE, "experiments", "results", "metrics_full_test.v3.json"),
        encoding="utf-8"))
    macro = v3["policies"]["B2"]["macro_f1"]
    if abs(macro - 0.98621236) > 1e-6:
        fail("v3 B2 macro drifted: %r" % macro)
    rows = list(csv.DictReader(open(os.path.join(
        BASE, "docs", "research", "baseline_comparison.csv"),
        encoding="utf-8-sig")))
    hit = [r for r in rows if r.get("run_id", "") == "" and
           "SmallCNN cls_full (torch CUDA)" in r.get("model", "") and
           "full test" in r.get("dataset_or_target", "")]
    if not hit or abs(float(hit[0]["value"]) - macro) > 1e-4:
        fail("baseline CSV missing/mismatched verified B2 macro row")
    readme = io.open(os.path.join(BASE, "README.md"),
                     encoding="utf-8-sig").read()
    if "0.9862" not in readme:
        fail("README missing verified 0.9862 headline")


def check_manifest_ts():
    man = json.load(open(os.path.join(
        BASE, "experiments", "manifests", "runs.json"), encoding="utf-8"))
    for r in man["runs"]:
        if "V3_VERIFIED" in r.get("run_id", "") or "RAW_DUMP" in r.get("run_id", ""):
            if r.get("created_utc") != "2026-11-23T07:12:39Z":
                fail("%s has placeholder timestamp %r"
                     % (r["run_id"], r.get("created_utc")))


def main():
    check_stale()
    n = check_junit()
    check_counts(n)
    check_v3_numbers()
    check_manifest_ts()
    if FAIL:
        print("FAILURES: %d" % len(FAIL))
        return 1
    print("CONSISTENT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
