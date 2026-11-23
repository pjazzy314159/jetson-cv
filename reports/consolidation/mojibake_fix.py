"""Repair cp1252/latin-1 mojibake in docs (conservative, reported)."""
import io

FILES = [
    "docs/research/ablation_plan.md",
    "docs/research/data_reconstruction_report.md",
    "docs/research/experimental_protocol_v2.md",
    "docs/research/literature_review.md",
    "docs/research/novelty_assessment.md",
    "README.md",
    "reports/quality/README.md",
]

FLAG = "\U0001f6a9"


def repair_run(run):
    try:
        raw = run.encode("cp1252")
    except UnicodeEncodeError:
        return None
    try:
        fixed = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if any(ord(c) < 32 and c not in ("\t", "\n") for c in fixed):
        return None
    if fixed == run:
        return None
    return fixed


for rel in FILES:
    p = r"E:\LAB\jetson-cv\\" + rel
    t = io.open(p, encoding="utf-8-sig").read()
    out, i, n = [], 0, 0
    while i < len(t):
        if ord(t[i]) > 127:
            j = i
            while j < len(t) and ord(t[j]) > 127:
                j += 1
            run = t[i:j]
            fixed = repair_run(run)
            if fixed is None:
                out.append(FLAG + run)
            else:
                out.append(fixed)
                n += 1
            i = j
        else:
            out.append(t[i])
            i += 1
    t2 = "".join(out)
    left = t2.count(FLAG)
    t2 = t2.replace(FLAG, "")
    io.open(p, "w", encoding="utf-8", newline="").write(t2)
    print("%s repaired=%d leftover-flags=%d" % (rel, n, left))
