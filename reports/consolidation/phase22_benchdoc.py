"""Append grouping-sensitivity section to the benchmark report (BOM-safe)."""
import io

p = r"E:\LAB\jetson-cv\docs\research\jetson_benchmark_report.md"
t = io.open(p, encoding="utf-8-sig").read()
add = ("\n## Grouping sensitivity (accuracy CIs, same rerun)\n\n"
       "Primary: parking-space sequence (n=960). B2-B0 macro-F1 diff +0.00006,\n"
       "95% CI [-0.00086, +0.00104] (includes 0; descriptive only).\n\n"
       "Sensitivity: camera-level (n=9, EXPLORATORY - too few groups for\n"
       "inference) CI [-0.00058, +0.00078]; camera-day (n=27) CI [-0.00056,\n"
       "+0.00073]. Both include 0, consistent with the primary result.\n"
       "960 spaces are NOT claimed as 960 independent environments.\n"
       "Source: `experiments/statistics/full_test_grouping_sensitivity.json`.\n")
assert "Grouping sensitivity" not in t
io.open(p, "w", encoding="utf-8", newline="").write(t + add)
print("appended")
