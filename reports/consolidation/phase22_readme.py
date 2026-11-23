"""Phase 2.2: README scope alignment (BOM-safe)."""
import io

p = r"E:\LAB\jetson-cv\README.md"
t = io.open(p, encoding="utf-8-sig").read()


def rep(old, new):
    global t
    assert old in t, old[:70]
    t = t.replace(old, new)


rep("## Research focus and scope",
    "## Research focus and scope\n\n"
    "Primary research contribution: **change-triggered temporal inference for "
    "parking-slot occupancy monitoring on resource-constrained edge hardware**.")
rep("- VERIFIED (Nano rerun 2026-11-23): full CNR-EXT test B2 macro-F1 0.9862 =\n"
    "  B0 0.9862 (paired diff CI includes 0) at 48.7% fewer invocations; P1 0.9844;",
    "- VERIFIED (Nano rerun 2026-11-23): full CNR-EXT test B2 macro-F1 0.9862 =\n"
    "  B0 0.9862 (paired diff CI includes 0; descriptive only, not an equivalence "
    "claim) at 48.7% fewer invocations; P1 0.9844;")
rep("- BLOCKED: detection/tracking/dwell/spot-extraction accuracy (no licensed\n"
    "  labels in repo); MetaPKLot baseline transcription (paper located, numbers\n"
    "  pending); PLds LODO fold (needs author access).",
    "- AUXILIARY / BLOCKED / FUTURE (not implemented as a system; do not present "
    "the pipeline diagram as built): YOLOv5n/v8n detection comparison (auxiliary "
    "experiment only); vehicle tracking, dwell-time estimation, parking-spot "
    "extraction, edge/host LLM reasoning (no licensed ground truth in repo). "
    "MetaPKLot LODO evaluation BLOCKED (PLds needs author access; our baseline rows "
    "are secondary extractions).")
io.open(p, "w", encoding="utf-8", newline="").write(t)
print("ok")
