"""Dashboard correctness: missing data, v1/v2, CI display (synthetic)."""

import json

import pytest

from dashboard.app import app as dash_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    man = {"runs": [
        {"artifact": "rt_missing.json", "run_id": "RT_MISSING",
         "status": "measured", "task": "runtime", "dataset": "N/A-bench",
         "device": "jetson-nano-A02", "split": "N/A"},
        {"artifact": "occ.v2.json", "run_id": "OCC_V2",
         "status": "measured", "task": "occupancy", "dataset": "X",
         "device": "laptop", "split": "day"},
        {"artifact": "occ.v1.json", "run_id": "OCC_V1",
         "status": "measured", "task": "occupancy", "dataset": "X",
         "device": "laptop", "split": "day"},
    ]}
    res = tmp_path / "results"
    res.mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (res / "rt_missing.json").write_text(json.dumps({"note": "no latency"}),
                                         encoding="utf-8")
    (res / "occ.v2.json").write_text(json.dumps({"policies": {
        "B2": {"n": 10, "invocations": 4, "avoided_frac": 0.6,
               "occupied_f1": 0.9, "free_f1": 0.7, "macro_f1": 0.8,
               "accuracy": 0.85, "missed_rate": 0.1,
               "false_transition_rate": 0.2}}}), encoding="utf-8")
    (res / "occ.v1.json").write_text(json.dumps({"overall": {
        "B2": {"n": 10, "invocations": 4, "avoided_frac": 0.6,
               "f1": 0.9, "macro_f1": 0.9}}}), encoding="utf-8")
    import dashboard.app as appmod
    monkeypatch.setattr(appmod, "MANIFEST", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(appmod, "RESULTS", str(res))
    dash_app.config["TESTING"] = True
    return dash_app.test_client()


@pytest.mark.integration
def test_missing_latency_never_zero(client):
    html = client.get("/benchmark").get_data(as_text=True)
    assert "NOT AVAILABLE" in html
    assert ">0.00<" not in html and ">0.0<" not in html


@pytest.mark.integration
def test_v1_superseded_table_renders(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "Superseded v1" in html
    assert "occupied-F1" in html


@pytest.mark.integration
def test_v2_values_and_definitions(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "0.8000" in html
    assert "Definitions." in html
    assert "60.0%" in html


@pytest.mark.integration
def test_no_ground_truth_token_for_other_tasks(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "No valid evaluation labels available" in html

