"""Phase-2 forensic sweep: schema/count/hash over credit logs + key scripts."""
import hashlib
import json
import os

L = (r"D:\credit_submission\parking_thesis_credit_20261016\laptop"
     r"\experiments\jetson-feasibility")
LOGS = os.path.join(L, "logs")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def head_jsonl(p, k=2):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if len(rows) >= k:
                    break
    return rows


print("== jsonl files ==")
for fn in ("preds_laptop.jsonl", "preds_nano.jsonl"):
    p = os.path.join(LOGS, fn)
    n = sum(1 for _ in open(p, encoding="utf-8"))
    print(fn, "lines:", n, "sha:", sha(p)[:16])
    print("  sample:", json.dumps(head_jsonl(p, 1)[0]))

print("== decisions files ==")
for fn in ("decisions_full_test.json", "nano_replay_full_decisions.json"):
    p = os.path.join(LOGS, fn)
    d = json.load(open(p, encoding="utf-8"))
    print(fn, "keys:", list(d.keys()),
          "n_seq:", {k: len(v) for k, v in d.items()},
          "sha:", sha(p)[:16])
    k0 = list(d.keys())[0]
    print("  seq0 len:", len(d[k0][0]), "first3:", json.dumps(d[k0][0][:3]))

print("== frozen/grid configs ==")
for fn in ("frozen.json", "frozen_full.json", "frozen_pklot_T1.json",
           "frozen_pklot_T2a.json", "frozen_pklot_T2b.json"):
    print(fn, open(os.path.join(LOGS, fn), encoding="utf-8").read().strip()[:200])
for fn in ("grid_full_val.json", "grid_pklot_val.json", "grid_val.json"):
    d = json.load(open(os.path.join(LOGS, fn), encoding="utf-8"))
    print(fn, "type:", type(d).__name__,
          "len/keys:", len(d), "sha:", sha(os.path.join(LOGS, fn))[:16])

print("== subset.json (credit) ==")
p = os.path.join(L, "subset.json")
print("bytes:", os.path.getsize(p), "sha:", sha(p)[:16])
d = json.load(open(p, encoding="utf-8"))
print("type:", type(d).__name__, "keys:", list(d.keys())[:5] if isinstance(d, dict) else len(d))

print("== compare_decisions.py ==")
print(open(os.path.join(L, "compare_decisions.py"), encoding="utf-8").read())
