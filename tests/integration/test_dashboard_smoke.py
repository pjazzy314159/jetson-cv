"""Smoke tests: dashboard starts with no dataset/Jetson and serves honest states."""

import os
import sys

import pytest

pytest.importorskip("flask", reason="Flask required for dashboard smoke test")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dashboard.app import app as dash_app


@pytest.fixture()
def client():
    dash_app.config["TESTING"] = True
    return dash_app.test_client()


@pytest.mark.integration
def test_dashboard_routes_ok_without_jetson_or_dataset(client):
    for path in ["/", "/metrics", "/benchmark", "/literature",
                 "/novelty", "/data", "/api/runs",
                 "/export/json", "/export/csv", "/export/md"]:
        resp = client.get(path)
        assert resp.status_code == 200, path


@pytest.mark.integration
def test_dashboard_refuses_accuracy_without_ground_truth(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "No valid evaluation labels available" in html


@pytest.mark.integration
def test_dashboard_quarantines_unverified_history(client):
    html = client.get("/benchmark").get_data(as_text=True)
    assert "NOT VERIFIED" in html


@pytest.mark.integration
def test_dashboard_unknown_export_format_404(client):
    assert client.get("/export/xml").status_code == 404


@pytest.mark.integration
def test_dashboard_prefers_verified_v3(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "CREDIT_FULL_RERUN_NANO_V3_VERIFIED" in html
    assert "0.9862" in html


@pytest.mark.integration
def test_dashboard_full_ci_displayed(client):
    html = client.get("/metrics").get_data(as_text=True)
    assert "full_test_policy_comparison.json" in html
    assert "B2_vs_B0" in html
    assert "paired 95% CI includes zero" in html
    assert "NOT a" in html and "formal equivalence" in html
