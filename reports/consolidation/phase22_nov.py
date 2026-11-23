import io

p = r"E:\LAB\jetson-cv\docs\research\novelty_assessment.md"
t = io.open(p, encoding="utf-8-sig").read()
old = "| AdaScale, Virtuoso, LOTUS | \u2014 | none | implement + ablate | FUTURE_WORK |"
assert old in t
t = t.replace(old, "| AdaScale, Virtuoso, LOTUS | no implementation; nothing to differentiate yet | none | implement + ablate | FUTURE_WORK |")
old2 = "| Edge YOLO cloud split | \u2014 | none | implement + measure | FUTURE_WORK |"
assert old2 in t
t = t.replace(old2, "| Edge YOLO cloud split | no implementation; nothing to differentiate yet | none | implement + measure | FUTURE_WORK |")
io.open(p, "w", encoding="utf-8", newline="").write(t)
print("ok")
