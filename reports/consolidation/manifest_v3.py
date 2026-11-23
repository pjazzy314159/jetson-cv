"""Append v3 verified rerun + raw dump manifest entries."""
import json

MAN = r"E:\LAB\jetson-cv\experiments\manifests\runs.json"
man = json.load(open(MAN, encoding="utf-8"))
have = {r["artifact"] for r in man["runs"]}
new_entries = [
 {"artifact": "metrics_full_test.v3.json",
  "run_id": "CREDIT_FULL_RERUN_NANO_V3_VERIFIED", "status": "measured",
  "task": "occupancy", "dataset": "CNRPark-EXT full test (18,982 obs)",
  "split": "day-separated 2015-11-20/2015-12-22/2016-01-18",
  "device": "jetson-nano-A02 (torch CUDA, frozen_full)",
  "created_utc": "2026-11-23T00:00:00Z",
  "provenance": ("per-observation rerun on jetson-ts 2026-11-23 "
                 "(weights sha 427ddc08, manifest full_days.json); "
                 "metrics via corrected summarize + paired cluster bootstrap; "
                 "raw dump experiments/benchmarks/jetson/rerun_full_corrected.json"),
  "notes": ("VERIFIED recompute: B2 macro 0.9862 = B0 macro 0.9862 "
            "(diff CI includes 0), avoided 48.7%; P1 macro 0.9844.")},
 {"artifact": "../benchmarks/jetson/rerun_full_corrected.json",
  "run_id": "CREDIT_FULL_RERUN_NANO_RAW_DUMP", "status": "measured",
  "task": "occupancy", "dataset": "CNRPark-EXT full test (18,982 obs)",
  "split": "day-separated", "device": "jetson-nano-A02",
  "created_utc": "2026-11-23T00:00:00Z",
  "provenance": "raw per-observation (label, state, invoked) x4 policies",
  "notes": "843KB evidence file; dashboard reads the v3 aggregate."},
]
for e in new_entries:
    if e["artifact"] not in have:
        man["runs"].append(e)
json.dump(man, open(MAN, "w", encoding="utf-8"), indent=1)
print("runs:", len(man["runs"]))
