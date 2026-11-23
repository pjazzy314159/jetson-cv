"""Phase 2.2 doc patch: reconstruction rerun status + protocol statistics."""
import io

BASE = r"E:\LAB\jetson-cv\\"


def patch(rel, old, new):
    p = BASE + rel
    t = io.open(p, encoding="utf-8-sig").read()
    assert old in t, rel
    io.open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
    print("patched", rel)


patch("docs\\research\\data_reconstruction_report.md",
      "OPEN \u2014 planned as the next milestone (corrected per-obs dump on Nano,\n"
      "  metrics computed with fixed `summarize()` on Windows).",
      "COMPLETED 2026-11-23 \u2014 `experiments/benchmarks/jetson/"
      "rerun_full_corrected.json` (960 seqs x4 policies, 18,982 obs), aggregates in "
      "`experiments/results/metrics_full_test.v3.json`, sequence keys in "
      "`experiments/manifests/full_test_sequence_keys.json`, provenance in "
      "`experiments/manifests/rerun_provenance.json`. Archival limitation preserved: "
      "the ORIGINAL credit files still lack these records.")

patch("docs\\research\\data_reconstruction_report.md",
      "- EXACT corrected recompute (true macro + accuracy): 1/24 (pilot B0).",
      "- EXACT corrected recompute (true macro + accuracy): 1/24 from archives "
      "(pilot B0) + full CNR-EXT gated via completed Jetson rerun (v3, 24/24 cells "
      "of the full-test experiment).")

patch("docs\\research\\data_reconstruction_report.md",
      "- True macro/accuracy gated + full: 23/24 NOT VERIFIED from archives.",
      "- True macro/accuracy gated + full: 23/24 NOT VERIFIED from ARCHIVES; "
      "superseded for CNR-EXT by the verified v3 rerun. PKLot transfer + PLds "
      "LODO remain BLOCKED.")

print("ok")
