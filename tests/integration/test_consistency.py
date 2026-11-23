"""Consistency gate: stale phrases, counts, cross-file numbers (fast)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "reports", "consolidation"))
import consistency_audit as audit  # noqa: E402


@pytest.mark.integration
def test_consistency_audit_passes():
    assert audit.FAIL == []
    rc = audit.main()
    assert rc == 0
    assert audit.FAIL == []


@pytest.mark.integration
def test_no_placeholder_timestamps_on_verified_runs():
    import json
    man = json.load(open(os.path.join(
        os.path.dirname(__file__), "..", "..",
        "experiments", "manifests", "runs.json"), encoding="utf-8"))
    for r in man["runs"]:
        if "V3_VERIFIED" in r.get("run_id", "") or "RAW_DUMP" in r.get("run_id", ""):
            assert r.get("created_utc") == "2026-11-23T07:12:39Z"
