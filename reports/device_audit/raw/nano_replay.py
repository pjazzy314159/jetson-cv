"""Nano replay harness: B0/B1/B2/P1 with torch-CUDA classifier, stage-split timing.

Mirrors experiments/jetson-feasibility/policies.py exactly, except the 32x32
grayscale signal uses cv2 (no PIL on Nano). Reports per-policy metrics +
stage timings (load/decode, signal, preprocess, infer, update) and decision
agreement vs the laptop replay is checked offline (compare JSONLs).
torch+cv2+numpy only. Runs on Nano; SUBSET_JSON paths rewritten to $SPOT.
Usage (on Nano): SPOT="$HOME/spotfull" python3 nano_replay.py CONFIG OUT
"""
import json, os, sys, time
import cv2
import numpy as np
import torch
import torch.nn as nn

SPOT = os.environ.get("SPOT", os.path.expanduser("~/spotfull"))

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(64*16, 64), nn.ReLU(),
                               nn.Linear(64, 2))
    def forward(self, x):
        return self.c(self.f(x))

def sig_of(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (32, 32)).astype(np.float32)

def run_policy(seq, clf, policy, cfg, T):
    """seq: list of (img_bgr, label). Returns (recs, stage_ms dict)."""
    recs = []
    S = {"load": 0.0, "signal": 0.0, "pre": 0.0, "infer": 0.0, "update": 0.0}
    state = None
    last_sig = None
    stable = 0
    interval = cfg.get("audit_init", cfg.get("audit", 8))
    since_audit = 0
    recent_change = 0
    for i, (bgr, lab) in enumerate(seq):
        t0 = time.time()
        g = sig_of(bgr)
        t1 = time.time()
        S["signal"] += (t1 - t0) * 1000
        do_clf = False
        if policy == "B0":
            do_clf = True
        elif policy == "B1":
            do_clf = (i % cfg.get("period", 4) == 0)
        elif policy in ("B2", "P1"):
            d = float(np.abs(g - last_sig).mean()) if last_sig is not None else 1e9
            if policy == "B2":
                if d > cfg.get("thr", 12.0):
                    do_clf = True
            else:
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
            do_clf = True
        t4 = t1
        if do_clf:
            t2 = time.time()
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (128, 128)).astype(np.float32) / 255.0
            x = torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0)
            if torch.cuda.is_available():
                x = x.cuda()
            t3 = time.time()
            S["pre"] += (t3 - t2) * 1000
            with torch.no_grad():
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                pred = clf(x)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            t4 = time.time()
            S["infer"] += (t4 - t3) * 1000
            state = pred
            last_sig = g
            since_audit = 0
            if policy == "P1":
                if len(recs) and state != recs[-1]["state"]:
                    recent_change = 3
                if recent_change > 0:
                    recent_change -= 1
                    interval = max(cfg.get("audit_min", 2), interval - 2)
                else:
                    interval = min(cfg.get("audit_max", 16), interval + 1)
        t5 = time.time()
        S["update"] += max(0.0, (t5 - (t4 if do_clf else t1)) * 1000)
        recs.append({"i": i, "label": lab, "state": state, "invoked": do_clf})
    return recs, S

def summarize(all_recs):
    tp = fp = fn = tn = 0
    flips = false_flips = 0
    retained = retained_wrong = 0
    trans = missed = 0
    inv = tot = 0
    for recs in all_recs:
        prev_state = prev_lab = None
        for r in recs:
            tot += 1
            inv += r["invoked"]
            s, y = r["state"], r["label"]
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
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"n": tot, "invocations": inv, "avoided_frac": 1 - inv / max(1, tot),
            "precision": prec, "recall": rec, "f1": f1,
            "state_flips": flips, "false_transitions": false_flips,
            "false_transition_rate": false_flips / max(1, flips),
            "retained": retained, "retained_wrong": retained_wrong,
            "retained_wrong_rate": retained_wrong / max(1, retained),
            "labelled_transitions": trans, "missed_transitions": missed,
            "missed_rate": missed / max(1, trans)}

def main():
    cfg = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    weights = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/cls_full.pt")
    manifest = json.load(open(sys.argv[4] if len(sys.argv) > 4
                              else os.path.expanduser("~/full_days.json")))
    net = SmallCNN()
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    net.eval()
    if torch.cuda.is_available():
        net = net.cuda()
    def clf(x):
        return net(x).argmax(1).item()
    out = {}
    for pol in ("B0", "B1", "B2", "P1"):
        all_recs, S, dec = [], {"load": 0.0, "signal": 0.0, "pre": 0.0,
                                "infer": 0.0, "update": 0.0}, []
        n_seg = 0
        for key, segs in manifest.items():
            for seg in segs:
                seq = []
                for rel, lab in seg:
                    t0 = time.time()
                    bgr = cv2.imread(os.path.join(SPOT, rel))
                    S["load"] += (time.time() - t0) * 1000
                    seq.append((bgr, lab))
                recs, s = run_policy(seq, clf, pol, cfg, None)
                for k in S:
                    S[k] += s[k]
                all_recs.append(recs)
                dec.append([(r["state"], int(r["invoked"])) for r in recs])
                n_seg += 1
        m = summarize(all_recs)
        m["stage_ms_total"] = S
        m["n_segments"] = n_seg
        out[pol] = {"metrics": m, "decisions": dec}
        print("%s: f1=%.4f miss=%.4f inv=%d e2e_stages=%s" % (
            pol, m["f1"], m["missed_rate"], m["invocations"],
            {k: round(v, 1) for k, v in S.items()}), flush=True)
    json.dump({"config": cfg, "policies": {p: v["metrics"] for p, v in out.items()}},
              open(out_path, "w"), indent=1)
    json.dump({p: v["decisions"] for p, v in out.items()},
              open(out_path.replace(".json", "_decisions.json"), "w"))

if __name__ == "__main__":
    main()
