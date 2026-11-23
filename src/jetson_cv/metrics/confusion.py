"""Classification / occupancy metrics from explicit confusion counts.

Golden-test values (see tests/unit/test_metrics_occupancy.py):
  y_true=[0,0,1,1], y_pred=[0,1,1,1] -> macro_f1 ~= 0.5667, accuracy 0.5.
"""

from __future__ import annotations


def confusion_counts(y_true, y_pred, labels=(0, 1)):
    y_true = list(y_true)
    y_pred = list(y_pred)
    if len(y_true) == 0:
        raise ValueError("empty ground truth: metric NOT AVAILABLE")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred length mismatch")
    label_set = set(labels)
    for v in list(y_true) + list(y_pred):
        if v not in label_set:
            raise ValueError("label %r not in %r" % (v, labels))
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def per_class_prf(matrix, labels=(0, 1)):
    out = {}
    for c in labels:
        tp = matrix[c][c]
        fp = sum(matrix[t][c] for t in labels if t != c)
        fn = sum(matrix[c][p] for p in labels if p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1,
                  "support": sum(matrix[c].values())}
    return out


def macro_f1(per_class):
    fs = [v["f1"] for v in per_class.values()]
    return sum(fs) / len(fs) if fs else 0.0


def accuracy(matrix, labels=(0, 1)):
    correct = sum(matrix[c][c] for c in labels)
    total = sum(matrix[t][p] for t in labels for p in labels)
    if total == 0:
        raise ValueError("empty confusion matrix: metric NOT AVAILABLE")
    return correct / total


def occupancy_summary(y_true, y_pred, labels=(0, 1)):
    """Full occupancy-classification summary incl. invocation accounting hooks."""
    m = confusion_counts(y_true, y_pred, labels)
    prf = per_class_prf(m, labels)
    return {
        "n": len(list(y_true)),
        "confusion_matrix": {str(t): {str(p): m[t][p] for p in labels} for t in labels},
        "per_class": prf,
        "macro_f1": macro_f1(prf),
        "accuracy": accuracy(m, labels),
    }
