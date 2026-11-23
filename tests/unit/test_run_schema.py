"""Run-record contract: validation, quarantine, and honest display tokens."""

import pytest

from jetson_cv.schemas.run_record import display_value, validate_run_record


def _measured():
    return {
        "run_id": "RUN_2026_CNREXT_B2",
        "task": "occupancy",
        "dataset": "CNRPark-EXT",
        "split": "day-held-out-2016-01-18",
        "model": "cls_small",
        "backend": "pytorch",
        "device": "laptop-RTX2060",
        "created_utc": "2026-10-16T00:00:00Z",
        "metrics": {"macro_f1": 0.9912},
        "status": "measured",
    }


@pytest.mark.synthetic
def test_valid_measured_record():
    ok, problems = validate_run_record(_measured())
    assert ok and problems == []
    assert display_value(ok, "measured") == "MEASURED"


@pytest.mark.synthetic
def test_missing_fields_not_available():
    ok, problems = validate_run_record({"run_id": "x"})
    assert not ok and problems
    assert display_value(ok, "measured") == "NOT AVAILABLE"


@pytest.mark.synthetic
def test_synthetic_fixture_must_be_labelled():
    rec = _measured()
    rec.update({"status": "synthetic_fixture", "run_id": "SYNTHETIC_FIXTURE_OCC_01"})
    ok, _ = validate_run_record(rec)
    assert display_value(ok, "synthetic_fixture") == "SYNTHETIC_TEST_FIXTURE"


@pytest.mark.synthetic
def test_synthetic_fixture_id_enforced():
    rec = _measured()
    rec.update({"status": "synthetic_fixture", "run_id": "RUN_REAL_SOUNDING"})
    ok, problems = validate_run_record(rec)
    assert not ok and any("SYNTHETIC" in p for p in problems)


@pytest.mark.synthetic
def test_historical_quarantined():
    rec = _measured()
    rec.update({"status": "historical_unverified"})
    ok, problems = validate_run_record(rec)
    assert not ok  # quarantined from headlines
    assert display_value(ok, "historical_unverified") == "NOT VERIFIED"
