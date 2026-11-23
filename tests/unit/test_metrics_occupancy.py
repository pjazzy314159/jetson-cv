"""Golden tests: occupancy classification (hand-computed).

y_true=[0,0,1,1], y_pred=[0,1,1,1]:
  class0: tp=1 fp=0 fn=1 -> P=1.0 R=0.5 F1=2/3
  class1: tp=2 fp=1 fn=0 -> P=2/3 R=1.0 F1=0.8
  macro-F1 = (2/3 + 0.8)/2 = 0.7333..., accuracy = 3/4 = 0.75
"""

import pytest

from jetson_cv.metrics.confusion import (
    accuracy,
    confusion_counts,
    macro_f1,
    occupancy_summary,
    per_class_prf,
)

Y_TRUE = [0, 0, 1, 1]
Y_PRED = [0, 1, 1, 1]


@pytest.mark.synthetic
def test_confusion_counts():
    m = confusion_counts(Y_TRUE, Y_PRED)
    assert m == {0: {0: 1, 1: 1}, 1: {0: 0, 1: 2}}


@pytest.mark.synthetic
def test_per_class_prf():
    prf = per_class_prf(confusion_counts(Y_TRUE, Y_PRED))
    assert prf[0]["precision"] == pytest.approx(1.0)
    assert prf[0]["recall"] == pytest.approx(0.5)
    assert prf[0]["f1"] == pytest.approx(2 / 3)
    assert prf[1]["precision"] == pytest.approx(2 / 3)
    assert prf[1]["recall"] == pytest.approx(1.0)
    assert prf[1]["f1"] == pytest.approx(0.8)


@pytest.mark.synthetic
def test_macro_f1_and_accuracy():
    prf = per_class_prf(confusion_counts(Y_TRUE, Y_PRED))
    assert macro_f1(prf) == pytest.approx((2 / 3 + 0.8) / 2)
    assert accuracy(confusion_counts(Y_TRUE, Y_PRED)) == pytest.approx(0.75)


@pytest.mark.synthetic
def test_occupancy_summary_contract():
    s = occupancy_summary(Y_TRUE, Y_PRED)
    assert s["n"] == 4
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert s["accuracy"] == pytest.approx(0.75)


@pytest.mark.synthetic
def test_empty_ground_truth_refuses():
    with pytest.raises(ValueError):
        confusion_counts([], [])
