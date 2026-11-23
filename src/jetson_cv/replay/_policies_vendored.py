"""Policy replay harness: B0/B1/B2/P1 over per-space observation sequences.

Label-blind: trigger decisions use images only; labels used solely for metrics.
R1-R5: caller supplies pre-filtered eligible observations, day-separated splits,
identical initial states and classifier outputs across policies.

Observation: dict(ts, img, label). Classifier: fn(img) -> 0/1.
Change signal: mean abs diff of 32x32 grayscale vs last CLASSIFIED crop.

Policies return per-observation records + summary metrics (see THESIS.md for
operational definitions).

CORRECTION 2026-11-23 (macro_f1): the original summarize() returned
"macro_f1": f1 where f1 is the pooled positive-class (occupied) F1 — NOT a
class average. The corrected summarize() below keeps precision/recall/f1 as
occupied-class values (documented), adds free_precision/free_recall/free_f1,
and computes macro_f1 as the TRUE unweighted mean of both class F1 scores,
plus accuracy, confusion_matrix and support. run_policy() is UNCHANGED.
Byte-identical original: D:\\credit_submission\\...\\policies.py,
SHA-256 0751e4d0ae4396e36df625e45a69edf30946315238a8f3cb0e2725b7ee6d4098
(per-file hash in that package's MANIFEST.csv). Original archives untouched.
"""
import numpy as np
from PIL import Image

def sig_small(img):
    g = np.asarray(img.convert("L").resize((32, 32)), dtype=np.float32)
    return g

def run_policy(obs, clf, policy, cfg):
    """obs: list of (ts, img, label) in chronological order."""
    recs = []
    state = None
    last_crop = None
    stable = 0
    inv = 0
    interval = cfg.get("audit_init", cfg.get("audit", 8))
    since_audit = 0
    recent_change = 0
    for i, (ts, img, lab) in enumerate(obs):
        do_clf = False
        g = sig_small(img)
        if policy == "B0":
            do_clf = True
        elif policy == "B1":
            do_clf = (i % cfg.get("period", 4) == 0)
        elif policy in ("B2", "P1"):
            d = float(np.abs(g - last_crop).mean()) if last_crop is not None else 1e9
            if policy == "B2":
                if d > cfg.get("thr", 12.0):
                    do_clf = True
            else:  # P1 adaptive
                if d > cfg.get("thr_hi", 14.0):
                    stable += 1
                elif d < cfg.get("thr_lo", 8.0):
                    stable = 0
                if stable >= cfg.get("ns", 2):
                    do_clf = True
                    stable = 0
            since_audit += 1
            if policy == "B2":
                if since_audit >= cfg.get("audit", 8):
                    do_clf = True
                    since_audit = 0
            else:
                if since_audit >= interval:
                    do_clf = True
                    since_audit = 0
        if i == 0:
            do_clf = True  # R5: identical initial states via first-observation classify
        pred = None
        if do_clf:
            pred = clf(img)
            inv += 1
            state = pred
            last_crop = g
            since_audit = 0
            if policy == "P1":
                # adapt interval on observed state change (prediction-based, label-blind)
                if len(recs) and state != recs[-1]["state"]:
                    recent_change = 3
                if recent_change > 0:
                    recent_change -= 1
                    interval = max(cfg.get("audit_min", 2), interval - 2)
                else:
                    interval = min(cfg.get("audit_max", 16), interval + 1)
        recs.append({"i": i, "label": lab, "state": state, "invoked": do_clf})
    return recs, {"invocations": inv}

def summarize(all_recs):
    """all_recs: list of per-space rec lists. Returns metric dict.

    Label contract: every rec needs state/label in {0, 1} (0=free, 1=occupied).
    Empty input or any other label raises ValueError (no silent misaccounting).

    Metric definitions (CORRECTED 2026-11-23; see header):
    - precision/recall/f1: OCCUPIED-class (positive-class) values. This matches
      the pre-correction convention, so historical "f1" numbers keep their value
      but must be read as occupied-class F1, not as a task average.
    - free_precision/free_recall/free_f1: FREE-class values.
    - macro_f1: TRUE unweighted mean of free-F1 and occupied-F1.
    - accuracy: (tp + tn) / n. confusion_matrix/support: explicit counts.
    """
    tp = fp = fn = tn = 0
    flips = false_flips = 0
    retained = retained_wrong = 0
    trans = missed = 0
    inv = tot = 0
    for recs in all_recs:
        prev_state = None
        prev_lab = None
        for r in recs:
            tot += 1
            inv += 1 if r["invoked"] else 0
            s, y = r["state"], r["label"]
            if s not in (0, 1) or y not in (0, 1):
                raise ValueError(
                    "invalid label: state=%r label=%r (expected 0/1)" % (s, y))
            tp += (s == 1 and y == 1); fp += (s == 1 and y == 0)
            fn += (s == 0 and y == 1); tn += (s == 0 and y == 0)
            if not r["invoked"]:
                retained += 1
                retained_wrong += (s != y)
            if prev_state is not None and s != prev_state:
                flips += 1
                false_flips += (y == prev_lab)
            if prev_lab is not None and y != prev_lab:
                trans += 1
                missed += (s == prev_state)
            prev_state, prev_lab = s, y
    if tot == 0:
        raise ValueError("empty replay: metric NOT AVAILABLE")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    free_prec = tn / (tn + fn) if (tn + fn) else 0.0
    free_rec = tn / (tn + fp) if (tn + fp) else 0.0
    free_f1 = (2 * free_prec * free_rec / (free_prec + free_rec)
               if (free_prec + free_rec) else 0.0)
    return {
        "n": tot, "invocations": inv, "avoided_frac": 1 - inv / tot,
        "precision": prec, "recall": rec, "f1": f1,
        "free_precision": free_prec, "free_recall": free_rec,
        "free_f1": free_f1,
        "macro_f1": (free_f1 + f1) / 2.0,
        "accuracy": (tp + tn) / tot,
        "confusion_matrix": {"0": {"0": tn, "1": fp}, "1": {"0": fn, "1": tp}},
        "support": {"0": tn + fp, "1": tp + fn},
        "state_flips": flips, "false_transitions": false_flips,
        "false_transition_rate": false_flips / max(1, flips),
        "retained": retained, "retained_wrong": retained_wrong,
        "retained_wrong_rate": retained_wrong / max(1, retained),
        "labelled_transitions": trans, "missed_transitions": missed,
        "missed_rate": missed / max(1, trans),
    }
