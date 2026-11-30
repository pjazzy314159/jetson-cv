"""CLI integration tests (synthetic only, temp dirs)."""

import json
import os
import shutil
import subprocess

import pytest

from jetson_cv.cli import main as cli_main


def _original_rerun_script(repo_root, filename):
    revision = "434d66fa1afbb70c17a71f72a2bdf6657d43a233"
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{revision}:reports/device_audit/raw/{filename}"],
        cwd=repo_root,
    )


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
    pipeline = tmp_path / "nano_replay.py"
    runner = tmp_path / "rerun_full_corrected.py"
    pipeline.write_bytes(_original_rerun_script(base, pipeline.name))
    runner.write_bytes(_original_rerun_script(base, runner.name))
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
                   "--provenance", os.path.join(
                       base, "experiments", "manifests",
                       "rerun_provenance.json"),
                   "--pipeline-code", str(pipeline),
                   "--runner-code", str(runner),
                   "--stats", os.path.join(
                       base, "experiments", "statistics",
                       "full_test_policy_comparison.json"),
                   "--outdir", str(tmp_path / "recomp")])
    assert rc == 0
    d = json.load(open(tmp_path / "recomp" / "recomputed.json",
                       encoding="utf-8"))
    assert all(c["pass"] for c in d["checks"])
    assert d["metrics"]["B2"]["macro_f1"] == pytest.approx(0.98621236, abs=1e-6)


def _tampered_dump(base, tmp_path, name, fn):
    import shutil
    src = os.path.join(base, "experiments", "benchmarks", "jetson",
                       "rerun_full_corrected.json")
    dst = str(tmp_path / name)
    shutil.copy(src, dst)
    d = json.load(open(dst, encoding="utf-8"))
    fn(d)
    json.dump(d, open(dst, "w", encoding="utf-8"))
    return dst


def _recompute_args(base, tmp_path, dump):
    return ["recompute", "--raw-dump", dump,
            "--sequence-keys", os.path.join(
                base, "experiments", "manifests",
                "full_test_sequence_keys.json"),
            "--manifest", os.path.join(
                base, "reports", "device_audit", "raw",
                "jetson_full_days.json"),
            "--expected", os.path.join(
                base, "experiments", "results",
                "metrics_full_test.v3.json"),
            "--n-boot", "200",
            "--outdir", str(tmp_path / "out")]


@pytest.mark.integration
def test_cli_recompute_catches_invocation_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        d["policies"]["B2"][0][0][2] = 1 - d["policies"]["B2"][0][0][2]
    dump = _tampered_dump(base, tmp_path, "t1.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump)) == 1


@pytest.mark.integration
def test_cli_recompute_catches_label_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        lab, st, inv = d["policies"]["P1"][5][3]
        d["policies"]["P1"][5][3] = [1 - lab, st, inv]
    dump = _tampered_dump(base, tmp_path, "t2.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump)) == 1


@pytest.mark.integration
def test_cli_recompute_catches_reorder(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        for pol in d["policies"]:
            d["policies"][pol] = d["policies"][pol][::-1]
    dump = _tampered_dump(base, tmp_path, "t3.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump)) == 1


@pytest.mark.integration
def test_cli_recompute_catches_missing_sequence(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        for pol in d["policies"]:
            d["policies"][pol] = d["policies"][pol][1:]
    dump = _tampered_dump(base, tmp_path, "t4.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump)) == 1


@pytest.mark.integration
def test_cli_recompute_catches_provenance_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        d["provenance"]["weights_sha256"] = "0" * 64
    dump = _tampered_dump(base, tmp_path, "t5.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump) +
                    ["--provenance", os.path.join(
                        base, "experiments", "manifests",
                        "rerun_provenance.json")]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_config_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")

    def tamper(d):
        d["provenance"]["config"]["thr"] = 99.0
    dump = _tampered_dump(base, tmp_path, "t6.json", tamper)
    assert cli_main(_recompute_args(base, tmp_path, dump) +
                    ["--provenance", os.path.join(
                        base, "experiments", "manifests",
                        "rerun_provenance.json")]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_order_tamper(tmp_path):
    import shutil
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    keys = json.load(open(os.path.join(
        base, "experiments", "manifests",
        "full_test_sequence_keys.json"), encoding="utf-8"))
    bad = dict(keys)
    bad["sequence_keys"] = list(reversed(bad["sequence_keys"]))
    kp = str(tmp_path / "keys_bad.json")
    json.dump(bad, open(kp, "w", encoding="utf-8"))
    shutil.copy(os.path.join(base, "experiments", "benchmarks", "jetson",
                             "rerun_full_corrected.json"),
                str(tmp_path / "dump_ok.json"))
    assert cli_main(_recompute_args(base, tmp_path,
                                    str(tmp_path / "dump_ok.json")) +
                    ["--sequence-keys", kp]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_stats_ci_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    st = json.load(open(os.path.join(
        base, "experiments", "statistics",
        "full_test_policy_comparison.json"), encoding="utf-8"))
    st["per_policy"]["B2"]["ci_a"]["macro_f1"] = [0.0, 0.0]
    sp = str(tmp_path / "stats_bad.json")
    json.dump(st, open(sp, "w", encoding="utf-8"))
    args = _recompute_args(base, tmp_path, os.path.join(
        base, "experiments", "benchmarks", "jetson",
        "rerun_full_corrected.json"))
    assert cli_main(args + ["--stats", sp]) == 1


@pytest.mark.integration
def test_cli_recompute_malformed_input_is_clean_failure(tmp_path):
    bad = str(tmp_path / "bad.json")
    open(bad, "w", encoding="utf-8").write("{not json")
    assert cli_main(["recompute", "--raw-dump", bad,
                     "--sequence-keys", os.path.join(
                         os.path.dirname(__file__), "..", "..",
                         "experiments", "manifests",
                         "full_test_sequence_keys.json"),
                     "--outdir", str(tmp_path / "o")]) == 1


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


@pytest.mark.integration
def test_cli_recompute_catches_manifest_hash_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    src = os.path.join(base, "reports", "device_audit", "raw",
                       "jetson_full_days.json")
    dst = str(tmp_path / "man_tampered.json")
    shutil.copy(src, dst)
    with open(dst, "a", encoding="utf-8") as f:
        f.write("\n")
    args = _recompute_args(base, tmp_path, os.path.join(
        base, "experiments", "benchmarks", "jetson",
        "rerun_full_corrected.json"))
    args = [a if a != src else dst for a in args]
    assert cli_main(args + ["--provenance", os.path.join(
        base, "experiments", "manifests",
        "rerun_provenance.json")]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_pipeline_sha_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    dst = tmp_path / "nano_tampered.py"
    dst.write_bytes(_original_rerun_script(base, "nano_replay.py") + b"# tampered\n")
    args = _recompute_args(base, tmp_path, os.path.join(
        base, "experiments", "benchmarks", "jetson",
        "rerun_full_corrected.json"))
    assert cli_main(args + ["--provenance", os.path.join(
        base, "experiments", "manifests",
        "rerun_provenance.json"),
        "--pipeline-code", str(dst)]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_runner_sha_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    dst = tmp_path / "runner_tampered.py"
    dst.write_bytes(_original_rerun_script(base, "rerun_full_corrected.py") + b"# tampered\n")
    args = _recompute_args(base, tmp_path, os.path.join(
        base, "experiments", "benchmarks", "jetson",
        "rerun_full_corrected.json"))
    assert cli_main(args + ["--provenance", os.path.join(
        base, "experiments", "manifests",
        "rerun_provenance.json"),
        "--runner-code", str(dst)]) == 1


@pytest.mark.integration
def test_cli_recompute_catches_provenance_record_tamper(tmp_path):
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    prov = json.load(open(os.path.join(
        base, "experiments", "manifests",
        "rerun_provenance.json"), encoding="utf-8"))
    prov["inputs"]["model"]["sha256"] = "0" * 64
    pp = str(tmp_path / "prov_bad.json")
    json.dump(prov, open(pp, "w", encoding="utf-8"))
    args = _recompute_args(base, tmp_path, os.path.join(
        base, "experiments", "benchmarks", "jetson",
        "rerun_full_corrected.json"))
    assert cli_main(args + ["--provenance", pp]) == 1
