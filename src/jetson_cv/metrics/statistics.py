"""Paired cluster bootstrap for policy comparison.

Why clusters: thousands of correlated frames from the same parking space are
NOT independent samples. The defensible resampling unit is the independent
grouping supported by the data (parking-space sequence, camera/day group).
Each policy is evaluated on the SAME sequences, so resampling uses SHARED
cluster indices (paired) — never a naive independent-frame bootstrap.

Count-based: clusters carry confusion counts, so 10k resamples stay cheap.
"""

from __future__ import annotations

import random


def macro_from_counts(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec_o = tp / (tp + fp) if (tp + fp) else 0.0
    rec_o = tp / (tp + fn) if (tp + fn) else 0.0
    f1_o = 2 * prec_o * rec_o / (prec_o + rec_o) if (prec_o + rec_o) else 0.0
    prec_f = tn / (tn + fn) if (tn + fn) else 0.0
    rec_f = tn / (tn + fp) if (tn + fp) else 0.0
    f1_f = 2 * prec_f * rec_f / (prec_f + rec_f) if (prec_f + rec_f) else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return {"occupied_f1": f1_o, "free_f1": f1_f, "macro_f1": (f1_o + f1_f) / 2.0,
            "accuracy": acc}


def _check_clusters(clusters_a, clusters_b, ids_a=None, ids_b=None):
    if not clusters_a:
        raise ValueError("no clusters: uncertainty NOT AVAILABLE")
    if clusters_b is None:
        if ids_b is not None:
            raise ValueError("ids_b given without clusters_b")
    elif (ids_a is None) != (ids_b is None):
        raise ValueError("cluster ids must be given for both policies or neither")
    if ids_a is not None and clusters_b is None:
        if len(ids_a) != len(clusters_a):
            raise ValueError("ids length must match clusters length")
        if len(set(ids_a)) != len(ids_a):
            raise ValueError("duplicate cluster ids")
        return
    if ids_a is not None:
        if len(ids_a) != len(clusters_a) or len(ids_b) != len(clusters_b):
            raise ValueError("ids length must match clusters length")
        if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
            raise ValueError("duplicate cluster ids")
        if set(ids_a) != set(ids_b):
            raise ValueError("paired policies need identical cluster identities")
    elif clusters_b is not None and len(clusters_b) != len(clusters_a):
        raise ValueError("paired policies need identical cluster identities")
    for c in list(clusters_a) + list(clusters_b or []):
        if set(c.keys()) != {"tp", "fp", "fn", "tn"}:
            raise ValueError("cluster must carry tp/fp/fn/tn counts")
        if any((not isinstance(v, int)) or v < 0 for v in c.values()):
            raise ValueError("counts must be non-negative ints")


def _sum_counts(clusters, idx):
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for i in idx:
        c = clusters[i]
        out["tp"] += c["tp"]; out["fp"] += c["fp"]
        out["fn"] += c["fn"]; out["tn"] += c["tn"]
    return out


def _quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    rank = (q / 100) * (n - 1)
    lo = int(rank); hi = min(lo + 1, n - 1); frac = rank - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def paired_cluster_bootstrap(clusters_a, clusters_b=None, metrics=("macro_f1",),
                             n_boot=10000, seed=20261123, alpha=0.05,
                             resampling_unit="unspecified",
                             ids_a=None, ids_b=None):
    """Paired percentile bootstrap over shared cluster indices.

    When ids_a/ids_b are given, pairing is verified by stable cluster identity
    (unique, identical sets; B is reordered to A's order) instead of trusting
    array position. Mismatched, missing or duplicate ids raise ValueError.

    Returns estimates + two-sided (1-alpha) percentile CIs for A, B (if given)
    and A-B, plus n_clusters, n_boot, seed and resampling unit for the record.
    """
    if n_boot < 100:
        raise ValueError("n_boot too small for a defensible interval")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    _check_clusters(clusters_a, clusters_b, ids_a, ids_b)
    if ids_a is not None and clusters_b is not None:
        order = {cid: i for i, cid in enumerate(ids_b)}
        perm = [order[cid] for cid in ids_a]
        clusters_b = [clusters_b[i] for i in perm]
    rng = random.Random(seed)
    n = len(clusters_a)
    est_a = macro_from_counts(_sum_counts(clusters_a, range(n)))
    est_b = (macro_from_counts(_sum_counts(clusters_b, range(n)))
             if clusters_b is not None else None)
    boots = {m: [] for m in metrics}
    boots_diff = {m: [] for m in metrics} if clusters_b is not None else {}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = macro_from_counts(_sum_counts(clusters_a, idx))
        sb = (macro_from_counts(_sum_counts(clusters_b, idx))
              if clusters_b is not None else None)
        for m in metrics:
            boots[m].append(sa[m])
            if sb is not None:
                boots_diff[m].append(sa[m] - sb[m])
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {"n_clusters": n, "n_boot": n_boot, "seed": seed,
           "alpha": alpha, "resampling_unit": resampling_unit,
           "cluster_ids_verified": ids_a is not None,
           "estimate_a": {m: est_a[m] for m in metrics},
           "ci_a": {m: [_quantile(sorted(boots[m]), lo_q),
                        _quantile(sorted(boots[m]), hi_q)] for m in metrics}}
    if clusters_b is not None:
        out["estimate_b"] = {m: est_b[m] for m in metrics}
        out["estimate_diff_a_minus_b"] = {
            m: est_a[m] - est_b[m] for m in metrics}
        out["ci_diff_a_minus_b"] = {
            m: [_quantile(sorted(boots_diff[m]), lo_q),
                _quantile(sorted(boots_diff[m]), hi_q)] for m in metrics}
    return out
