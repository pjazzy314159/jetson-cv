import io
import re

p = r"E:\LAB\jetson-cv\reports\quality\README.md"
t = io.open(p, encoding="utf-8-sig").read()
t = re.sub(r"Integration: 38 \(.*?Total 82\. Counts verified programmatically "
           r"from junit\.xml testcase classnames \(see "
           r"reports/consolidation/count_tests\.py\)\. Counts verified "
           r"programmatically from junit\.xml testcase classnames\.",
           "Integration: 40 (cli 10, consistency 2, dashboard_data 4, "
           "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8). "
           "Total 84. Counts verified programmatically from junit.xml "
           "testcase classnames (see reports/consolidation/count_tests.py).",
           t, flags=re.S)
io.open(p, "w", encoding="utf-8", newline="").write(t)
print("ok")
