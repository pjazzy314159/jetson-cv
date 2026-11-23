"""Append v2 macrofix run entries to the experiment manifest."""
import json

MAN = r"E:\LAB\jetson-cv\experiments\manifests\runs.json"
man = json.load(open(MAN, encoding="utf-8"))

V2 = [
    ("metrics_full_test.v2.json", "CREDIT_CNREXT_FULL_REPLAY_V2_MACROFIX",
     "occupancy", "CNRPark-EXT", "day-separated val/test R1-R5",
     "laptop-RTX2060-PyTorch",
     "Occupied F1 carried (=old pooled F1); true macro-F1 NOT VERIFIED "
     "(per-obs labels unavailable for gated replay)."),
    ("metrics_pklot_T1.v2.json", "CREDIT_PKLOT_T1_TRANSFER_V2_MACROFIX",
     "occupancy", "PKLot", "PKLot day-separated",
     "laptop-RTX2060-PyTorch", "Transfer T1; macro NOT VERIFIED."),
    ("metrics_pklot_T2a.v2.json", "CREDIT_PKLOT_T2A_V2_MACROFIX",
     "occupancy", "PKLot", "PKLot day-separated",
     "laptop-RTX2060-PyTorch", "Transfer T2a; macro NOT VERIFIED."),
    ("metrics_pklot_T2b.v2.json", "CREDIT_PKLOT_T2B_V2_MACROFIX",
     "occupancy", "PKLot", "PKLot day-separated",
     "laptop-RTX2060-PyTorch", "Transfer T2b; macro NOT VERIFIED."),
    ("metrics_test.v2.json", "CREDIT_PILOT_SUBSET_V2_MACROFIX",
     "occupancy", "CNRPark-EXT-subset", "subset",
     "laptop-RTX2060-PyTorch",
     "Pilot B0 TRUE macro-F1 0.9833 recomputed from preds_laptop.jsonl "
     "(1906 obs); gated-policy macro NOT VERIFIED."),
    ("nano_replay_full.v2.json", "CREDIT_NANO_REPLAY_FULL_V2_MACROFIX",
     "occupancy", "CNRPark-EXT", "day-separated",
     "jetson-nano-A02",
     "On-device replay; occupied F1 carried; macro NOT VERIFIED."),
]

have = {r["artifact"] for r in man["runs"]}
for artifact, run_id, task, ds, split, dev, notes in V2:
    if artifact in have:
        continue
    man["runs"].append({
        "artifact": artifact, "run_id": run_id, "status": "measured",
        "task": task, "dataset": ds, "split": split, "device": dev,
        "created_utc": "2026-11-23T00:00:00Z",
        "provenance": ("generated 2026-11-23 by reports/consolidation/gen_v2.py "
                       "from byte-identical credit-package copies; supersedes "
                       + artifact.replace(".v2.json", ".json")),
        "notes": notes,
    })

json.dump(man, open(MAN, "w", encoding="utf-8"), indent=1)
print("runs:", len(man["runs"]))
