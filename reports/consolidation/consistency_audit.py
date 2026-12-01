"""Lightweight consistency gate: stale phrases, counts, cross-file numbers.

Fails on: known-stale assertions, junit failures, count mismatches,
v3 headline numbers disagreeing across artifacts, placeholder timestamps.
Does NOT re-run heavy recomputation (see `cli recompute`).

Location-independent: the repository root is resolved from this file's path
(reports/consolidation/ -> repo root), never from the process working
directory or a hard-coded machine path.
"""
import csv
import io
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = str(REPO_ROOT)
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


def check_no_hardcoded_root():
    src = io.open(str(Path(__file__)), encoding="utf-8-sig").read()
    drive = chr(69) + ":"
    for bad in (drive + chr(92) + "LAB", drive + "/LAB",
                "C:" + chr(92) + "Users"):
        if bad in src:
            fail("audit pins a machine path %r" % bad)


def check_stale():
    for rel in DOCS:
        t = io.open(os.path.join(BASE, rel), encoding="utf-8-sig").read()
        for s in STALE:
            if s in t:
                fail("%s contains stale phrase %r" % (rel, s))


def check_junit(junit_path=None):
    path = junit_path or os.path.join(BASE, "reports", "quality", "junit.xml")
    root = ET.parse(path).getroot().find("testsuite")
    n = int(root.get("tests"))
    f = int(root.get("failures", 0) or 0)
    e = int(root.get("errors", 0) or 0)
    if f or e:
        fail("junit has failures=%d errors=%d" % (f, e))
    print("junit tests=%d failures=%d errors=%d" % (n, f, e))
    return n


def check_counts(n, readme_path=None):
    path = readme_path or os.path.join(BASE, "reports", "quality", "README.md")
    t = io.open(path, encoding="utf-8-sig").read()
    m = re.search(r"Unit: (\d+) \(([^)]*)\)\. Integration: (\d+) \(([^)]*)\)",
                  t)
    if not m:
        fail("quality README has no Unit/Integration counts")
        return
    u, ufiles, it, itfiles = (int(m.group(1)), m.group(2),
                              int(m.group(3)), m.group(4))
    for label, total, files in (("Unit", u, ufiles),
                                ("Integration", it, itfiles)):
        parts = re.findall(r"(\d+)", files)
        if sum(int(x) for x in parts) != total:
            fail("quality README %s per-file counts %s do not sum to %d"
                 % (label, files, total))
    if u + it != n:
        fail("quality README %d+%d != junit %d" % (u, it, n))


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
    hit = [r for r in rows
           if "SmallCNN cls_full (torch CUDA)" in r.get("model", "") and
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


def live_collected_total():
    import os
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "-m", "not jetson and not infra"],
        cwd=str(REPO_ROOT), capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    if not m:
        fail("pytest collection failed: %s" % r.stderr[-300:])
        return None
    return int(m.group(1))


def main(junit_path=None, readme_path=None, include_junit=True):
    del FAIL[:]
    check_no_hardcoded_root()
    check_stale()
    if include_junit:
        n = check_junit(junit_path=junit_path)
        check_counts(n, readme_path=readme_path)
    check_v3_numbers()
    check_manifest_ts()
    if FAIL:
        print("FAILURES: %d" % len(FAIL))
        return 1
    print("CONSISTENT")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Repository consistency audit")
    parser.add_argument("--junit", default=None, help="Path to JUnit XML")
    parser.add_argument("--readme", default=None, help="Path to quality README")
    args = parser.parse_args()
    sys.exit(main(junit_path=args.junit, readme_path=args.readme))
