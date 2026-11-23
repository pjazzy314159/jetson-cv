"""Phase 2.2: CSV evidence states, drop superseded placeholder rows."""
import csv

P = r"E:\LAB\jetson-cv\docs\research\baseline_comparison.csv"
rows = list(csv.DictReader(open(P, encoding="utf-8-sig")))
keep = []
for r in rows:
    m = r["model"]
    if m == "MetaPKLot teacher/student baselines":
        continue  # obsolete placeholder; detailed ULightPK/dwell/GraphSpot rows supersede it
    if m == "dual-trigger+MobileNetV2-SSD (Kim 2025)":
        continue  # stale duplicate; detailed SSD-MobileNetV2 row supersedes it
    keep.append(r)

for r in keep:
    cit = r.get("citation", "")
    if "secondary extraction 2026-11-23" in cit:
        r["evidence_state"] = ("SECONDARY_EXTRACTION_RECORDED; "
                               "PRIMARY_SPOT_CHECK_REQUIRED before defense")
    elif "Kim et al. 2025" in cit:
        r["evidence_state"] = ("SECONDARY_EXTRACTION_RECORDED; queue/check-count "
                               "details NOT_VERIFIED from primary full text")
        r["comparability"] = "NOT_COMPARABLE"
        r["notes"] = ("closest prior art; per-space occupancy gating with dual "
                      "triggers on Odroid N2+, private lot; internal mechanics "
                      "NOT_VERIFIED - see literature_review.md")
    elif "NOT VERIFIED" in (r.get("value") or ""):
        r["evidence_state"] = "NOT_VERIFIED"
    elif "historical" in (r.get("value") or "").lower():
        r["evidence_state"] = "NOT_VERIFIED"
    elif "DIRECT (internal)" in r.get("comparability", ""):
        r["evidence_state"] = "PRIMARY_SOURCE_VERIFIED"
    elif "Amato" in r.get("model", ""):
        r["evidence_state"] = "NOT_VERIFIED"
    else:
        r["evidence_state"] = "NOT_VERIFIED"

with open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
    w.writeheader()
    w.writerows(keep)
print("rows:", len(keep))
