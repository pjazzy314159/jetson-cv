"""Unit tests for paired cluster bootstrap (synthetic fixtures)."""

import pytest

from jetson_cv.metrics.statistics import (
    macro_from_counts,
    paired_cluster_bootstrap,
)

C1 = {"tp": 8, "fp": 2, "fn": 2, "tn": 8}
C2 = {"tp": 5, "fp": 0, "fn": 5, "tn": 0}


@pytest.mark.synthetic
def test_macro_from_counts_hand_value():
    m = macro_from_counts({"tp": 1, "fp": 0, "fn": 1, "tn": 2})
    assert m["occupied_f1"] == pytest.approx(2 / 3)
    assert m["free_f1"] == pytest.approx(0.8)
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert m["accuracy"] == pytest.approx(0.75)


@pytest.mark.synthetic
def test_bootstrap_deterministic_same_seed():
    cls = [dict(C1), dict(C2), dict(C1)]
    r1 = paired_cluster_bootstrap(cls, n_boot=500, seed=7)
    r2 = paired_cluster_bootstrap(cls, n_boot=500, seed=7)
    assert r1 == r2


@pytest.mark.synthetic
def test_bootstrap_ci_contains_estimate():
    cls = [dict(C1), dict(C2), dict(C1), dict(C2)]
    r = paired_cluster_bootstrap(cls, metrics=("macro_f1", "accuracy"),
                                 n_boot=2000, seed=11,
                                 resampling_unit="space")
    assert r["n_clusters"] == 4 and r["resampling_unit"] == "space"
    for m in ("macro_f1", "accuracy"):
        lo, hi = r["ci_a"][m]
        assert lo <= r["estimate_a"][m] <= hi
        assert lo <= hi


@pytest.mark.synthetic
def test_paired_identical_policies_diff_zero():
    cls = [dict(C1), dict(C2), dict(C1)]
    r = paired_cluster_bootstrap(cls, cls, metrics=("macro_f1",),
                                 n_boot=500, seed=5)
    assert r["estimate_diff_a_minus_b"]["macro_f1"] == pytest.approx(0.0)
    lo, hi = r["ci_diff_a_minus_b"]["macro_f1"]
    assert (lo, hi) == pytest.approx((0.0, 0.0))


@pytest.mark.synthetic
def test_bootstrap_refusals():
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([])
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([dict(C1)], [dict(C1), dict(C2)])
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([{"tp": 1}], n_boot=500)
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([dict(C1)], n_boot=10)


@pytest.mark.synthetic
def test_ids_reorder_pairs_correctly():
    a = [dict(C1), dict(C2)]
    b = [dict(C2), dict(C1)]
    r = paired_cluster_bootstrap(a, b, metrics=("macro_f1",), n_boot=500,
                                 seed=5, ids_a=["s1", "s2"], ids_b=["s2", "s1"])
    assert r["estimate_diff_a_minus_b"]["macro_f1"] == pytest.approx(0.0)
    assert r["cluster_ids_verified"] is True


@pytest.mark.synthetic
def test_ids_missing_cluster_refuses():
    a = [dict(C1), dict(C2)]
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(a, a, ids_a=["s1", "s2"], ids_b=["s1", "sX"])


@pytest.mark.synthetic
def test_ids_duplicate_refuses():
    a = [dict(C1), dict(C2)]
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(a, a, ids_a=["s1", "s1"], ids_b=["s1", "s2"])


@pytest.mark.synthetic
def test_ids_annotated_single_policy_ok():
    a = [dict(C1)]
    r = paired_cluster_bootstrap(a, None, metrics=("macro_f1",),
                                 n_boot=500, seed=5,
                                 ids_a=["s1"], ids_b=None)
    assert r["cluster_ids_verified"] is True
    assert r["n_clusters"] == 1
