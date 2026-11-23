"""Phase 2.2: literature contradiction fix (line-based)."""
import io

p = r"E:\LAB\jetson-cv\docs\research\literature_review.md"
lines = io.open(p, encoding="utf-8-sig").read().splitlines()
assert lines[18].startswith("- **Status: paper located"), lines[18][:60]
assert "references are recorded" in lines[20], lines[20][:60]
new = ("- **Status: MetaPKLot baselines are SECONDARY_EXTRACTION_RECORDED with "
       "section/table/page references (Table 7 p.20, Tables 8\u20139 pp.23\u201324, "
       "Table 11 p.28); PRIMARY_SPOT_CHECK_REQUIRED against the PDF before any "
       "thesis defense. They are NOT upgraded to PRIMARY_SOURCE_VERIFIED. "
       "Comparability stays CONTEXT_ONLY and is recorded per row in "
       "`baseline_comparison.csv`.**")
lines[18:21] = [new]
io.open(p, "w", encoding="utf-8", newline="").write("\n".join(lines) + "\n")
print("patched")
