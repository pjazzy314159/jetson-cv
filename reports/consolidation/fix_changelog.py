import io

p = r"E:\LAB\jetson-cv\CHANGELOG.md"
t = io.open(p, encoding="utf-8-sig").read()
bad = "## Unreleased (branch esearch/phase2-final-lock\\)"
assert bad in t, "anchor"
t = t.replace(bad, "## Unreleased (branch `research/phase2-final-lock`)")
io.open(p, "w", encoding="utf-8", newline="").write(t)
print("fixed")
