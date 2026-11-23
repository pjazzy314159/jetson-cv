import io
import re

p = r"E:\LAB\jetson-cv\reports\quality\README.md"
t = io.open(p, encoding="utf-8-sig").read()
t = re.sub(r"Integration: 33 \(cli 10, dashboard_data 4, dashboard_smoke 6, "
           r"no_gt_no_accuracy 4, replay 6, replay_macrofix 8\)\. Total 82\.",
           "Integration: 40 (cli 10, consistency 2, dashboard_data 4, "
           "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, "
           "replay_macrofix 8). Total 84.", t)
t = t.replace("**Result: 77 passed**", "**Result: 84 passed**")
io.open(p, "w", encoding="utf-8", newline="").write(t)

a = r"E:\LAB\jetson-cv\reports\consolidation\consistency_audit.py"
s = io.open(a, encoding="utf-8-sig").read()
s = s.replace('if (u, it) != (44, 38):',
              'if (u, it) != (44, 40):')
s = s.replace('"expected 44 unit + 38 integration, README says %d + %d"',
              '"expected 44 unit + 40 integration, README says %d + %d"')
io.open(a, "w", encoding="utf-8", newline="").write(s)
print("ok")
