"""Run-record contract for persisted experiment results.

Statuses:
  measured               — live measurement with raw samples + provenance.
  synthetic_fixture      — hand-computable fixture; MUST be labelled SYNTHETIC and
                           MUST NOT appear in headline comparisons.
  historical_unverified  — recovered number without full provenance (device, engine,
                           command, warmup, raw output). Quarantined from headlines.

Display rule: anything that is not a validated ``measured`` record for the
requested task shows NOT MEASURED / NOT AVAILABLE / BLOCKED — never zero.
"""

from __future__ import annotations

STATUSES = ("measured", "synthetic_fixture", "historical_unverified")

REQUIRED_MEASURED_FIELDS = (
    "run_id", "task", "dataset", "split", "model", "backend",
    "device", "created_utc", "metrics",
)

RECOMMENDED_PROVENANCE_FIELDS = (
    "git_commit", "config_sha256", "model_sha256", "dataset_manifest",
    "resolution", "precision", "batch_size", "warmup", "repetitions",
    "includes_preprocessing", "includes_postprocessing", "raw_samples_ref",
    "command", "runtime_versions",
)


def validate_run_record(rec):
    """Return (ok, problems). Never raises; dashboard/test code branches on this."""
    problems = []
    if not isinstance(rec, dict):
        return False, ["record is not an object"]
    status = rec.get("status", "measured")
    if status not in STATUSES:
        problems.append("unknown status %r" % (status,))
    if status == "synthetic_fixture" and not str(rec.get("run_id", "")).startswith("SYNTHETIC"):
        problems.append("synthetic fixture run_id must start with SYNTHETIC")
    for f in REQUIRED_MEASURED_FIELDS:
        if f not in rec:
            problems.append("missing required field %r" % f)
    if status == "historical_unverified":
        problems.append("historical_unverified: quarantined from headline metrics")
    return (len(problems) == 0), problems


def display_value(validation_ok, record_status):
    """Map validation outcome to the honest display token."""
    if record_status == "synthetic_fixture":
        return "SYNTHETIC_TEST_FIXTURE"
    if record_status == "historical_unverified":
        return "NOT VERIFIED"
    return "MEASURED" if validation_ok else "NOT AVAILABLE"
