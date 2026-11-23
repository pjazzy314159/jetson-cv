"""Forensic sweep 2: grid files, subset manifest, nano parity, label semantics."""
import json
from collections import Counter

L = (r"D:\credit_submission\parking_thesis_credit_20261016\laptop"
     r"\experiments\jetson-feasibility")
LOGS = L + r"\logs"

g = json.load(open(LOGS + r"\grid_full_val.json", encoding="utf-8"))
print("grid_full_val type:", type(g).__name__)
if isinstance(g, dict):
    ks = list(g.keys())
    print("n_keys:", len(ks), "first:", ks[0])
    print("val0:", json.dumps(g[ks[0]])[:400])
elif isinstance(g, list):
    print("len:", len(g), "first:", json.dumps(g[0])[:400])

sub = json.load(open(L + r"\subset.json", encoding="utf-8"))
print("subset keys:", list(sub.keys()))
for split in ("val", "test"):
    sp = sub[split]
    ncam = len(sp)
    nobs = sum(len(o) for cam in sp.values() for o in cam.values())
    print(split, "day:", sub.get("val_day" if split == "val" else "test_day"),
          "cams:", ncam, "obs:", nobs)

lap = json.load(open(LOGS + r"\decisions_full_test.json", encoding="utf-8"))
nan = json.load(open(LOGS + r"\nano_replay_full_decisions.json", encoding="utf-8"))
for pol in ("B0", "B1", "B2", "P1"):
    a, b = lap[pol], nan[pol]
    ca = Counter(tuple((s, i) for s, i in seg) for seg in a)
    cb = Counter(tuple((s, i) for s, i in seg) for seg in b)
    agree = sum((ca & cb).values())
    to = sum(len(r) for r in a)
    mo = sum(len(s) * c for s, c in (ca & cb).items())
    print(pol, "agree_segs %d/%d obs-in-agree %d/%d (%.4f)" % (agree, len(a), mo, to, mo / to))

print("== train_small load_items ==")
src = open(L + r"\train_small.py", encoding="utf-8").read()
i = src.find("def load_items")
print(src[i:i + 1200])
