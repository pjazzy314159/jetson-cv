"""Generate macro-F1-corrected v2 result artifacts (deterministic, no hand edits).

Reads original credit-package copies in experiments/results/, emits
*.v2.json alongside them. Old pooled-F1 numbers are carried unchanged but
RELABELED as occupied-class values (that is exactly what the pooled
computation equals). True macro-F1 / accuracy / free-F1 are recomputed only
where per-observation labels exist (pilot B0 via preds_laptop.jsonl);
everywhere else they are the string "NOT VERIFIED" — never estimated.
"""
import json
import os

BASE = r"E:\LAB\jetson-cv\experiments\results"
PREDS = (r"D:\credit_submission\parking_thesis_credit_20261016\laptop"
         r"\experiments\jetson-feasibility\logs\preds_laptop.jsonl")

PILOT_B0 = None
ys, ps = [], []
with open(PREDS, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            ys.append(r["label"])
            ps.append(r["pred"])
assert len(ys) == 1906, len(ys)


def occ_f1_of(y_true, y_pred):
    tp = sum(1 for y, p in zip(y_true, y_pred) if p == 1 and y == 1)
    fp = sum(1 for y, p in zip(y_true, y_pred) if p == 1 and y == 0)
    fn = sum(1 for y, p in zip(y_true, y_pred) if p == 0 and y == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if p == 0 and y == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1o = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fprec = tn / (tn + fn) if (tn + fn) else 0.0
    frec = tn / (tn + fp) if (tn + fp) else 0.0
    f1f = 2 * fprec * frec / (fprec + frec) if (fprec + frec) else 0.0
    return {"occupied_precision": prec, "occupied_recall": rec,
            "occupied_f1": f1o, "free_precision": fprec,
            "free_recall": frec, "free_f1": f1f,
            "macro_f1": (f1o + f1f) / 2.0,
            "accuracy": (tp + tn) / len(y_true),
            "confusion_matrix": {"0": {"0": tn, "1": fp},
                                 "1": {"0": fn, "1": tp}},
            "support": {"0": tn + fp, "1": tp + fn}}


PILOT_B0 = occ_f1_of(ys, ps)
print("pilot B0 macro:", PILOT_B0["macro_f1"], "acc:", PILOT_B0["accuracy"])

V2_OF = {
    "metrics_full_test.json": ("CREDIT_CNREXT_FULL_REPLAY_V2_MACROFIX", None),
    "metrics_pklot_T1.json": ("CREDIT_PKLOT_T1_TRANSFER_V2_MACROFIX", None),
    "metrics_pklot_T2a.json": ("CREDIT_PKLOT_T2A_V2_MACROFIX", None),
    "metrics_pklot_T2b.json": ("CREDIT_PKLOT_T2B_V2_MACROFIX", None),
    "metrics_test.json": ("CREDIT_PILOT_SUBSET_V2_MACROFIX", {"B0": PILOT_B0}),
    "nano_replay_full.json": ("CREDIT_NANO_REPLAY_FULL_V2_MACROFIX", None),
}

for fname, (run_id, recomputed) in V2_OF.items():
    with open(os.path.join(BASE, fname), encoding="utf-8") as f:
        orig = json.load(f)
    src = orig.get("overall", orig.get("policies"))
    if src is None:
        src = {k: v for k, v in orig.items()
               if isinstance(v, dict) and "n" in v}
    policies = {}
    for pol, m in sorted(src.items()):
        if not isinstance(m, dict) or "n" not in m:
            continue
        rec = recomputed.get(pol) if recomputed else None
        entry = {
            "n": m["n"],
            "invocations": m["invocations"],
            "avoided_frac": m.get("avoided_frac"),
            "occupied_precision": m.get("precision"),
            "occupied_recall": m.get("recall"),
            "occupied_f1": m.get("f1"),
            "free_f1": rec["free_f1"] if rec else "NOT VERIFIED",
            "macro_f1": rec["macro_f1"] if rec else "NOT VERIFIED",
            "accuracy": rec["accuracy"] if rec else "NOT VERIFIED",
            "confusion_matrix": rec["confusion_matrix"] if rec else "NOT VERIFIED",
            "support": rec["support"] if rec else "NOT VERIFIED",
            "state_flips": m.get("state_flips"),
            "false_transitions": m.get("false_transitions"),
            "false_transition_rate": m.get("false_transition_rate"),
            "retained": m.get("retained"),
            "retained_wrong": m.get("retained_wrong"),
            "retained_wrong_rate": m.get("retained_wrong_rate"),
            "labelled_transitions": m.get("labelled_transitions"),
            "missed_transitions": m.get("missed_transitions"),
            "missed_rate": m.get("missed_rate"),
        }
        policies[pol] = entry
    v2 = {
        "run_id": run_id,
        "status": "measured",
        "supersedes_artifact": fname,
        "correction": ("2026-11-23 macro-F1 fix: original pooled F1 relabeled "
                       "as occupied-class values (unchanged numbers); true "
                       "binary macro-F1 recomputed only where per-observation "
                       "labels exist, else NOT VERIFIED (never estimated)."),
        "provenance": ("derived deterministically from " + fname +
                       " (byte-identical credit-package copy); pilot B0 "
                       "recomputed from preds_laptop.jsonl 1906 obs."),
        "policies": policies,
    }
    out = os.path.join(BASE, fname.replace(".json", ".v2.json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(v2, f, indent=1)
    print("wrote", out)
