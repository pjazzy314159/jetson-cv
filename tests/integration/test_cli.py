"""CLI integration tests (synthetic only, temp dirs)."""

import json
import os

import pytest

from jetson_cv.cli import main as cli_main


@pytest.mark.integration
@pytest.mark.synthetic
def test_cli_validate_data_ok_and_bad(tmp_path):
    good = {"val": {"06": {"309": [["2016-01-18T07:40:00", 0, "a.jpg"]]}},
            "test": {}}
    p = tmp_path / "man.json"
    p.write_text(json.dumps(good), encoding="utf-8")
    assert cli_main(["validate-data", "--manifest", str(p)]) == 0
    bad = {"val": {"06": {"309": [["2016-01-18T07:40:00", 0, "a.jpg"],
                                  ["2016-01-18T07:40:00", 2, "b.jpg"]]}}}
    p.write_text(json.dumps(bad), encoding="utf-8")
    assert cli_main(["validate-data", "--manifest", str(p)]) == 2


@pytest.mark.integration
@pytest.mark.synthetic
def test_cli_evaluate_and_ablate_synthetic(tmp_path):
    out = tmp_path / "eval"
    assert cli_main(["evaluate", "--synthetic", "--policy", "B2",
                     "--outdir", str(out)]) == 0
    rec = json.load(open(out / "ablation_record.json", encoding="utf-8"))
    assert rec["results"]["B2"]["metrics"]["n"] == 6 * 24
    out2 = tmp_path / "abl"
    assert cli_main(["ablate", "--synthetic", "--outdir", str(out2)]) == 0
    rec2 = json.load(open(out2 / "ablation_record.json", encoding="utf-8"))
    assert "B2_trigger_only" in rec2["results"]
    assert "P1_adaptive" in rec2["results"]


@pytest.mark.integration
@pytest.mark.synthetic
def test_cli_evaluate_without_data_blocked(tmp_path):
    assert cli_main(["evaluate", "--outdir", str(tmp_path / "x")]) == 3


@pytest.mark.integration
def test_cli_recompute_reproduces_v3(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    rc = cli_main(["recompute",
                   "--raw-dump", os.path.join(
                       base, "experiments", "benchmarks", "jetson",
                       "rerun_full_corrected.json"),
                   "--sequence-keys", os.path.join(
                       base, "experiments", "manifests",
                       "full_test_sequence_keys.json"),
                   "--manifest", os.path.join(
                       base, "reports", "device_audit", "raw",
                       "jetson_full_days.json"),
                   "--expected", os.path.join(
                       base, "experiments", "results",
                       "metrics_full_test.v3.json"),
                   "--n-boot", "500",
                   "--outdir", str(tmp_path / "recomp")])
    assert rc == 0
    d = json.load(open(tmp_path / "recomp" / "recomputed.json",
                       encoding="utf-8"))
    assert all(c["pass"] for c in d["checks"])
    assert d["metrics"]["B2"]["macro_f1"] == pytest.approx(0.98621236, abs=1e-6)


@pytest.mark.integration
@pytest.mark.synthetic
def test_cli_compare_and_report(tmp_path):
    a = {"clusters": {"x": [{"tp": 8, "fp": 2, "fn": 2, "tn": 8}]},
         "resampling_unit": "space"}
    b = {"clusters": {"x": [{"tp": 5, "fp": 5, "fn": 5, "tn": 5}]},
         "resampling_unit": "space"}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    po = tmp_path / "cmp.json"
    assert cli_main(["compare", "--a", str(pa), "--b", str(pb),
                     "--cluster-key", "x", "--n-boot", "500",
                     "--out", str(po)]) == 0
    d = json.load(open(po, encoding="utf-8"))
    assert "estimate_diff_a_minus_b" in d["comparison"]
    assert cli_main(["report", str(po), "--out",
                     str(tmp_path / "rep.md")]) == 0
    assert (tmp_path / "rep.md").read_text(encoding="utf-8").startswith(
        "# Experiment report")
