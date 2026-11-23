"""Phase 2.2 doc fixes with BOM-safe writes."""
import io

BASE = r"E:\LAB\jetson-cv\\"


def patch(rel, old, new):
    p = BASE + rel
    t = io.open(p, encoding="utf-8-sig").read()
    assert old in t, (rel, old[:60])
    io.open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
    print("patched", rel)


patch("reports\\quality\\README.md",
      "71 passed", "77 passed")
patch("reports\\quality\\README.md",
      "40 unit + 31 integration",
      "44 unit (benchmark_generators 4, geometry 8, metrics_detection 6, "
      "metrics_dwell_benchmark 7, metrics_occupancy 5, run_schema 5, "
      "statistics 9) + 33 integration (cli 5, dashboard_data 4, "
      "dashboard_smoke 6, no_gt_no_accuracy 4, replay 6, replay_macrofix 8)")

patch("docs\\research\\experimental_protocol_v2.md",
      "Full-data paired CIs COMPUTED from the 2026-11-23 Jetson rerun",
      "Full-data paired CIs COMPUTED from the 2026-11-23 Jetson rerun (archival "
      "BLOCKED-state resolved; pilot-only CI was the pre-rerun interim)")

print("ok")
