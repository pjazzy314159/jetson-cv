"""Fix quality counts to verified truth: 44 unit + 38 integration = 82."""
import io

p = r"E:\LAB\jetson-cv\reports\quality\README.md"
t = io.open(p, encoding="utf-8-sig").read()
old = ("Unit: 44 (benchmark_generators 4, geometry 8, metrics_detection 6, "
       "metrics_dwell_benchmark 7, metrics_occupancy 5, run_schema 5, "
       "statistics 9). Integration: 33 (cli 5, dashboard_data 4, "
       "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8).")
assert old in t
new = ("Unit: 44 (benchmark_generators 4, geometry 8, metrics_detection 6, "
       "metrics_dwell_benchmark 7, metrics_occupancy 5, run_schema 5, "
       "statistics 9). Integration: 38 (cli 10, dashboard_data 4, "
       "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8). "
       "Total 82. Counts verified programmatically from junit.xml "
       "testcase classnames (see reports/consolidation/count_tests.py).")
io.open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
print("ok")
