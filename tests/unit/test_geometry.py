"""Golden tests: box IoU and convex-polygon IoU (hand-computed)."""

import pytest

from jetson_cv.metrics.geometry import box_iou, polygon_area, polygon_iou


@pytest.mark.synthetic
def test_box_iou_one_third():
    # inter=2 (x in [1,2], y in [0,2]), union=4+4-2=6 -> 1/3
    assert box_iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)


@pytest.mark.synthetic
def test_box_iou_identical_is_one():
    assert box_iou((0, 0, 5, 5), (0, 0, 5, 5)) == pytest.approx(1.0)


@pytest.mark.synthetic
def test_box_iou_disjoint_is_zero():
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == pytest.approx(0.0)


@pytest.mark.synthetic
def test_box_iou_degenerate_raises():
    with pytest.raises(ValueError):
        box_iou((1, 1, 1, 3), (0, 0, 2, 2))


@pytest.mark.synthetic
def test_polygon_area_triangle():
    assert polygon_area([(0, 0), (2, 0), (0, 2)]) == pytest.approx(2.0)


@pytest.mark.synthetic
def test_polygon_iou_rectangles_one_third():
    a = [(0, 0), (2, 0), (2, 2), (0, 2)]
    b = [(1, 0), (3, 0), (3, 2), (1, 2)]
    assert polygon_iou(a, b) == pytest.approx(1 / 3)


@pytest.mark.synthetic
def test_polygon_iou_half_overlap():
    a = [(0, 0), (2, 0), (2, 2), (0, 2)]
    b = [(0, 0), (2, 0), (2, 1), (0, 1)]
    assert polygon_iou(a, b) == pytest.approx(0.5)


@pytest.mark.synthetic
def test_polygon_iou_nonconvex_raises():
    arrow = [(0, 0), (2, 0), (2, 2), (1, 1), (0, 2)]
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    with pytest.raises(ValueError):
        polygon_iou(arrow, sq)
