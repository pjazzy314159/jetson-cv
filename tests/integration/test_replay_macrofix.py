"""Regression tests for the 2026-11-23 macro-F1 correction.

Hand-computable fixture from the audit: GT [0,0,1,1], pred [0,0,0,1].
  class 0 (free): tp=2 fp=1 fn=0 -> P=2/3 R=1.0 F1=0.8
  class 1 (occupied): tp=1 fp=0 fn=1 -> P=1.0 R=0.5 F1=2/3
  macro = (0.8 + 2/3)/2 = 0.73333; occupied F1 = 2/3; accuracy = 3/4.
"""

import pytest

from jetson_cv.metrics.confusion import occupancy_summary
from jetson_cv.replay import summarize

FIX_GT = [0, 0, 1, 1]
FIX_PRED = [0, 0, 0, 1]


def _recs(labels, states, invoked=True):
    return [[{"i": i, "label": y, "state": s, "invoked": invoked}
             for i, (y, s) in enumerate(zip(labels, states))]]


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_fixture_values():
    out = summarize(_recs(FIX_GT, FIX_PRED))
    assert out["free_f1"] == pytest.approx(0.8)
    assert out["f1"] == pytest.approx(2 / 3)
    assert out["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert out["accuracy"] == pytest.approx(0.75)


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_confusion_and_support():
    out = summarize(_recs(FIX_GT, FIX_PRED))
    assert out["confusion_matrix"] == {"0": {"0": 2, "1": 0},
                                       "1": {"0": 1, "1": 1}}
    assert out["support"] == {"0": 2, "1": 2}
    assert out["n"] == 4 and out["invocations"] == 4


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_perfect_classification():
    out = summarize(_recs([0, 0, 1, 1], [0, 0, 1, 1]))
    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["accuracy"] == pytest.approx(1.0)
    assert out["f1"] == pytest.approx(1.0)
    assert out["free_f1"] == pytest.approx(1.0)


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_all_free():
    out = summarize(_recs([0, 0, 0], [0, 0, 0]))
    assert out["free_f1"] == pytest.approx(1.0)
    assert out["f1"] == pytest.approx(0.0)
    assert out["macro_f1"] == pytest.approx(0.5)
    assert out["accuracy"] == pytest.approx(1.0)


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_all_occupied():
    out = summarize(_recs([1, 1, 1], [1, 1, 1]))
    assert out["f1"] == pytest.approx(1.0)
    assert out["free_f1"] == pytest.approx(0.0)
    assert out["macro_f1"] == pytest.approx(0.5)
    assert out["accuracy"] == pytest.approx(1.0)


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_empty_refuses():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([[]])


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_invalid_labels_refuse():
    with pytest.raises(ValueError):
        summarize(_recs([0, 2, 1, 1], [0, 0, 0, 1]))
    with pytest.raises(ValueError):
        summarize(_recs([0, 0, 1, 1], [0, 0, 3, 1]))


@pytest.mark.integration
@pytest.mark.synthetic
def test_macrofix_consistent_with_standalone_metrics():
    out = summarize(_recs(FIX_GT, FIX_PRED))
    ref = occupancy_summary(FIX_GT, FIX_PRED)
    assert out["macro_f1"] == pytest.approx(ref["macro_f1"])
    assert out["accuracy"] == pytest.approx(ref["accuracy"])
    assert out["f1"] == pytest.approx(ref["per_class"][1]["f1"])
    assert out["free_f1"] == pytest.approx(ref["per_class"][0]["f1"])
