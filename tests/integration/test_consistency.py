"""Consistency gate: stale phrases, counts, cross-file numbers (fast)."""

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reports" / "consolidation"))
import consistency_audit as audit  # noqa: E402


@pytest.mark.integration
def test_consistency_audit_passes():
    assert audit.main() == 0


@pytest.mark.integration
def test_audit_is_location_independent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert os.getcwd() != str(audit.REPO_ROOT)
    assert audit.REPO_ROOT.is_dir()
    assert (audit.REPO_ROOT / "pytest.ini").is_file()
    assert audit.main() == 0


@pytest.mark.integration
def test_audit_pins_no_machine_path():
    import io
    src = io.open(str(Path(audit.__file__)), encoding="utf-8-sig").read()
    assert "E:\\LAB" not in src and "E:/LAB" not in src
    assert "C:\\Users" not in src


@pytest.mark.integration
def test_no_placeholder_timestamps_on_verified_runs():
    import json
    man = json.load(open(audit.REPO_ROOT / "experiments" / "manifests" /
                         "runs.json", encoding="utf-8"))
    for r in man["runs"]:
        if "V3_VERIFIED" in r.get("run_id", "") or "RAW_DUMP" in r.get("run_id", ""):
            assert r.get("created_utc") == "2026-11-23T07:12:39Z"
