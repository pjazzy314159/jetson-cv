import hashlib
import json
import os

J = r"E:\LAB\jetson-cv\reports\device_audit\raw\jetson_full_days.json"
d = json.load(open(J, encoding="utf-8"))
keys = sorted(d.keys())
print("spaces:", len(keys))
cams = sorted({k.split("|")[1] for k in keys})
days = sorted({k.split("|")[0] for k in keys})
print("cams:", cams, "days:", days)
print("obs:", sum(len(seg) for v in d.values() for seg in v))
h = hashlib.sha256("\n".join(keys).encode()).hexdigest()
print("sequence_order_sha256:", h)
rec = {"manifest": "jetson ~/full_days.json",
       "n_spaces": len(keys), "cameras": cams, "days": days,
       "sequence_keys": keys, "sequence_order_sha256": h}
json.dump(rec, open(r"E:\LAB\jetson-cv\experiments\manifests\full_test_sequence_keys.json", "w"), indent=1)
print("wrote mapping")
