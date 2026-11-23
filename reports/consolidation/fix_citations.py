"""Phase 2.1 citation corrections."""
import csv

P = r"E:\LAB\jetson-cv\docs\research\baseline_comparison.csv"
rows = list(csv.DictReader(open(P, encoding="utf-8")))
for r in rows:
    cit = r.get("citation", "")
    if "secondary extraction 2026-11-23" in cit and "NCA 2026" in cit:
        if "Table7" in cit and "PDF p" not in cit:
            r["citation"] = cit.replace("Table7", "Table7, PDF p.20")
        elif "Tables8-9" in cit and "PDF p" not in cit:
            r["citation"] = cit.replace("Tables8-9", "Tables8-9, PDF pp.23-24")
        elif "Table11" in cit and "PDF p" not in cit:
            r["citation"] = cit.replace("Table11", "Table11, PDF p.28")
    if "Kim" in cit or "Sensors 2025" in cit:
        r["notes"] = ("closest prior art; queue/stabilization mechanics + "
                      "check-count figures NOT VERIFIED from primary full text")
        r["citation"] = ("Kim et al. 2025, Sensors 25(7):2181 "
                         "(title/authors DOI-verified 2026-11-23)")
with open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("rows:", len(rows))
