"""Golden tests: detection matching + AP (hand-computed).

tp=[1,0,1,1,0], fp=[0,1,0,0,1], n_gt=3:
  recalls    1/3 1/3 2/3 1 1 ; precisions 1 1/2 2/3 3/4 3/5
  VOC-interp AP = 1/3 + 0.25 + 0.25 = 0.8333...
"""

import pytest

from jetson_cv.metrics.detection import (
    ap_at_thresholds,
    average_precision,
    match_predictions,
    precision_recall_f1,
)


@pytest.mark.synthetic
def test_average_precision_golden():
    tp = [1, 0, 1, 1, 0]
    fp = [0, 1, 0, 0, 1]
    assert average_precision(tp, fp, 3) == pytest.approx(0.8333333, abs=1e-4)


@pytest.mark.synthetic
def test_average_precision_no_gt_refuses():
    with pytest.raises(ValueError):
        average_precision([], [], 0)


@pytest.mark.synthetic
def test_match_perfect_detection():
    gts = [(0, 0, 2, 2), (5, 5, 7, 7)]
    preds = [((0, 0, 2, 2), 0.9), ((5, 5, 7, 7), 0.8)]
    tp, fp, n = match_predictions(preds, gts, 0.5)
    assert (tp, fp, n) == ([1, 1], [0, 0], 2)
    assert precision_recall_f1(tp, fp, n)["f1"] == pytest.approx(1.0)


@pytest.mark.synthetic
def test_match_duplicate_prediction_is_fp():
    gts = [(0, 0, 2, 2)]
    preds = [((0, 0, 2, 2), 0.9), ((0, 0, 2, 2), 0.4)]
    tp, fp, n = match_predictions(preds, gts, 0.5)
    assert (tp, fp) == ([1, 0], [0, 1])


@pytest.mark.synthetic
def test_match_no_gt_refuses():
    with pytest.raises(ValueError):
        match_predictions([((0, 0, 1, 1), 0.9)], [], 0.5)


@pytest.mark.synthetic
def test_ap_thresholds_consistency():
    gts = [(0, 0, 2, 2)]
    preds = [((0, 0, 2, 2), 0.9)]
    out = ap_at_thresholds(preds, gts)
    assert len(out["thresholds"]) == 10
    assert out["ap50"] == pytest.approx(1.0)
    assert out["ap50_95"] == pytest.approx(1.0)
    assert out["ap50_95"] == pytest.approx(sum(out["aps"]) / len(out["aps"]))
