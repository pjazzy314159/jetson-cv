"""Phase 2.2: protocol/reconstruction status rewrite (BOM-safe)."""
import io

BASE = r"E:\LAB\jetson-cv\\"


def patch(rel, old, new):
    p = BASE + rel
    t = io.open(p, encoding="utf-8-sig").read()
    assert old in t, rel
    io.open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
    print("patched", rel)


patch("docs\\research\\experimental_protocol_v2.md",
      "## Statistics\n\nPaired cluster bootstrap over shared cluster indices (parking-space sequences);\n10,000 resamples, seed 20261123, 95% percentile CIs for macro/occupied-F1,\naccuracy, avoided, and B2\u2212B0 / P1\u2212B2 differences. No naive frame bootstrap.\nFull-data paired CIs BLOCKED (no per-sequence label+state records for gated\nreplay); pilot-B0 single-policy CIs reported instead.",
      "## Statistics\n\nA. Archival limitation (pre-rerun): the credit package held no per-sequence\nlabel+state records for gated replay, so full-data paired CIs were BLOCKED\nand only pilot-B0 single-policy CIs existed.\n\nB. Completed Jetson rerun (2026-11-23, authoritative): 18,982 observations,\n960 parking-space sequences, 3 dates, policies B0/B1/B2/P1, frozen config,\ncorrected per-observation labels, states and invocation flags persisted in\n`experiments/benchmarks/jetson/rerun_full_corrected.json`. Full binary\nMacro-F1 per policy; paired cluster bootstrap over shared verified sequence\nidentities (960 clusters, 10,000 resamples, seed 20261123, 95% percentile\nCIs) for B2\u2212B0, P1\u2212B0, B1\u2212B0. Results: B2\u2212B0 macro diff +0.00006\nCI [\u22120.00086, +0.00104] (includes 0, descriptive only \u2014 no equivalence claim);\nP1\u2212B0 \u22120.0017 (CI excludes 0); B1\u2212B0 \u22120.127.\n\nC. Sensitivity: camera-level (n=9, exploratory \u2014 too few groups for\ninference) and camera-day (n=27) groupings agree (both include 0). Do not\nclaim 960 independent environments; shared camera/day conditions correlate\nspaces. Pilot-B0 CIs retained in `experiments/statistics/` for reference.\nNo naive frame bootstrap anywhere.")

print("ok")
