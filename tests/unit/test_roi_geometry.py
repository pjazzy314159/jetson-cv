"""Polygon geometry validation tests for the ROI validator.

All polygons are SYNTHETIC_TEST_FIXTURE geometry, not real parking slots.
"""

import copy

import pytest

from jetson_cv.runtime.roi import parse_roi_config, validate_roi_config

BASE = {
    "schema_version": 1,
    "camera_id": "synthetic-camera-0",
    "reference_frame": {"width": 1280, "height": 720},
    "coordinate_convention": "normalized_topleft_xy",
    "slots": [],
}


def config_with(points, slot_id="SYNTHETIC_POLY"):
    data = copy.deepcopy(BASE)
    data["slots"] = [{"slot_id": slot_id, "polygon": points}]
    return data


def problems_for(points):
    ok, problems = validate_roi_config(config_with(points))
    return ok, problems


@pytest.mark.synthetic
def test_triangle_is_valid():
    ok, problems = problems_for([[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]])
    assert ok, problems


@pytest.mark.synthetic
def test_rectangle_clockwise_and_counterclockwise_are_valid():
    ccw = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
    cw = list(reversed(ccw))
    for points in (ccw, cw):
        ok, problems = problems_for(points)
        assert ok, problems


@pytest.mark.synthetic
def test_concave_but_simple_polygon_is_valid():
    # Non-convex ROI polygons exist in real scenes; only self-intersection and
    # degeneracy are rejected here.
    points = [
        [0.1, 0.1],
        [0.4, 0.1],
        [0.4, 0.4],
        [0.3, 0.2],
        [0.2, 0.4],
    ]
    ok, problems = problems_for(points)
    assert ok, problems


@pytest.mark.synthetic
def test_collinear_points_have_zero_area_and_are_rejected():
    ok, problems = problems_for([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    assert not ok
    assert any("degenerate" in problem for problem in problems)


@pytest.mark.synthetic
def test_duplicate_points_have_zero_area_and_are_rejected():
    ok, problems = problems_for([[0.2, 0.2], [0.2, 0.2], [0.2, 0.2]])
    assert not ok
    assert any("degenerate" in problem or "repeated vertex" in problem
               for problem in problems)


@pytest.mark.synthetic
def test_bowtie_self_intersection_is_rejected():
    points = [
        [0.1, 0.1],
        [0.3, 0.3],
        [0.1, 0.3],
        [0.3, 0.1],
    ]
    ok, problems = problems_for(points)
    assert not ok
    assert any("self-intersects" in problem for problem in problems)


@pytest.mark.synthetic
def test_non_adjacent_edge_touching_is_rejected():
    # Edge (0.2,0.1)->(0.1,0.4) touches the first edge at (0.2,0.1).
    points = [
        [0.1, 0.1],
        [0.4, 0.1],
        [0.4, 0.4],
        [0.2, 0.4],
        [0.2, 0.1],
        [0.1, 0.4],
    ]
    ok, problems = problems_for(points)
    assert not ok
    assert any("self-intersects" in problem for problem in problems)


@pytest.mark.synthetic
def test_five_vertex_star_polygon_self_intersection_is_rejected():
    # Pentagram-style traversal: each edge crosses a non-adjacent edge.
    points = [
        [0.5, 0.0],
        [0.6, 0.9],
        [0.0, 0.3],
        [1.0, 0.3],
        [0.4, 0.9],
    ]
    ok, problems = problems_for(points)
    assert not ok
    assert any("self-intersects" in problem for problem in problems)


@pytest.mark.synthetic
def test_tiny_positive_area_below_epsilon_is_rejected():
    epsilon = 1e-7
    points = [
        [0.5, 0.5],
        [0.5 + epsilon, 0.5],
        [0.5 + epsilon, 0.5 + epsilon],
        [0.5, 0.5 + epsilon],
    ]
    ok, problems = problems_for(points)
    assert not ok
    assert any("degenerate" in problem for problem in problems)


@pytest.mark.synthetic
def test_polygon_touching_frame_edges_is_valid():
    points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    ok, problems = problems_for(points)
    assert ok, problems
    config = parse_roi_config(config_with(points))
    assert config.slots[0].area == pytest.approx(1.0)
