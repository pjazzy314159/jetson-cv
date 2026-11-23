"""Detection metrics: greedy matching + AP (all-point) + AP@[.50:.95].

Matching rule (documented, pinned): predictions sorted by descending score,
each matched to the unmatched ground-truth box with highest IoU >= threshold.
Unmatched predictions are false positives; unmatched GT are false negatives.
"""

from __future__ import annotations

from .geometry import box_iou


def match_predictions(preds, gts, iou_threshold=0.5):
    """preds: [(box, score)], gts: [box]. Returns (tp_list, fp_list, n_gt)."""
    if not gts:
        raise ValueError("no ground-truth boxes: metric NOT AVAILABLE")
    order = sorted(range(len(preds)), key=lambda i: preds[i][1], reverse=True)
    matched = [False] * len(gts)
    tp, fp = [], []
    for i in order:
        box, _ = preds[i]
        best, best_iou = -1, iou_threshold
        for j, g in enumerate(gts):
            if matched[j]:
                continue
            v = box_iou(box, g)
            if v >= best_iou:
                best, best_iou = j, v
        if best >= 0:
            matched[best] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    return tp, fp, len(gts)


def average_precision(tp, fp, n_gt):
    """All-point interpolation AP. Golden: tp=[1,0,1,1,0],fp=[0,1,0,0,1] -> ~0.8333."""
    if n_gt <= 0:
        raise ValueError("no ground-truth instances: metric NOT AVAILABLE")
    tp_c, fp_c = 0, 0
    precisions, recalls = [], []
    for t, f in zip(tp, fp):
        tp_c += t
        fp_c += f
        precisions.append(tp_c / (tp_c + fp_c))
        recalls.append(tp_c / n_gt)
    # all-point interpolation
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls):
        ap += p * (r - prev_r)
        prev_r = r
    # VOC-style correction: interpolate over max precision to the right
    mprec = [0.0] * (len(precisions) + 1)
    for i in range(len(precisions) - 1, -1, -1):
        mprec[i] = max(precisions[i], mprec[i + 1])
    ap_interp = 0.0
    prev_r = 0.0
    for i, r in enumerate(recalls):
        ap_interp += mprec[i] * (r - prev_r)
        prev_r = r
    return ap_interp


def precision_recall_f1(tp, fp, n_gt):
    tp_n = sum(tp)
    fp_n = sum(fp)
    prec = tp_n / (tp_n + fp_n) if (tp_n + fp_n) else 0.0
    rec = tp_n / n_gt if n_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def ap_at_thresholds(preds, gts, thresholds=None):
    thresholds = thresholds or [0.5 + 0.05 * i for i in range(10)]
    aps = []
    for t in thresholds:
        tp, fp, n = match_predictions(preds, gts, t)
        aps.append(average_precision(tp, fp, n))
    out = {"thresholds": thresholds, "aps": aps}
    out["ap50"] = aps[0]
    out["ap50_95"] = sum(aps) / len(aps)
    return out
