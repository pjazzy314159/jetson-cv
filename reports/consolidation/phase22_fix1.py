"""Phase 2.2 doc patches batch 1: quality counts + protocol statistics."""
import io

BASE = r"E:\LAB\jetson-cv\\"


def patch(rel, old, new):
    p = BASE + rel
    t = io.open(p, encoding="utf-8-sig").read()
    assert old in t, rel
    io.open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
    print("patched", rel)


patch("reports\\quality\\README.md",
      "Unit: 40 (incl. statistics +\n  generator goldens). Integration: 31 (replay 6, macrofix 8, no-GT 4,\n  dashboard 9, CLI 4).",
      "Unit: 44 (benchmark_generators 4, geometry 8, metrics_detection 6, "
      "metrics_dwell_benchmark 7, metrics_occupancy 5, run_schema 5, "
      "statistics 9). Integration: 33 (cli 5, dashboard_data 4, "
      "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8). "
      "Counts verified programmatically from junit.xml testcase classnames.")

patch("docs\\research\\experimental_protocol_v2.md",
      "Full-data paired CIs BLOCKED (no per-sequence label+state records for gated\nreplay); pilot-B0 single-policy CIs reported instead.",
      "A. Archival limitation (pre-rerun): the credit package held no per-sequence\n"
      "label+state records for gated replay, so full-data paired CIs were BLOCKED\n"
      "and only pilot-B0 single-policy CIs existed.\n\n"
      "B. Completed Jetson rerun (2026-11-23, authoritative): 18,982 observations,\n"
      "960 parking-space sequences, 3 dates, policies B0/B1/B2/P1, frozen config,\n"
      "corrected per-observation labels, states and invocation flags persisted in\n"
      "`experiments/benchmarks/jetson/rerun_full_corrected.json`. Full binary\n"
      "Macro-F1 per policy; paired cluster bootstrap over shared verified sequence\n"
      "identities (960 clusters, 10,000 resamples, seed 20261123, 95% percentile\n"
      "CIs) for B2\u2212B0, P1\u2212B0, B1\u2212B0. B2\u2212B0 macro diff +0.00006 "
      "CI [\u22120.00086, +0.00104]\n(descriptive only \u2014 no equivalence claim without a "
      "pre-specified margin).\n\n"
      "C. Sensitivity: camera-level (n=9, exploratory \u2014 too few groups for\n"
      "inference) and camera-day (n=27) groupings agree (CIs include 0). Do not\n"
      "claim 960 independent environments. Pilot-B0 CIs retained for reference.\n"
      "No naive frame bootstrap anywhere.")
print("ok")
