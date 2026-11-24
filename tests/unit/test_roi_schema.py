"""ROI schema v1 validity/invalidity tests.

All polygons are SYNTHETIC_TEST_FIXTURE geometry. No real parking-slot
coordinates are present in the repository and none are invented here.
"""

import copy
import json

import pytest

from jetson_cv.runtime.roi import (
    COORDINATE_CONVENTION,
    ROI_SCHEMA_VERSION,
    ROIConfig,
    ROIConfigError,
    load_roi_config,
    parse_roi_config,
    validate_roi_config,
)

SYNTHETIC_SLOT = {
    "slot_id": "SYNTHETIC_A1",
    "polygon": [
        [0.10, 0.20],
        [0.30, 0.20],
        [0.30, 0.50],
        [0.10, 0.50],
    ],
}


def valid_config():
    """SYNTHETIC_TEST_FIXTURE: one rectangular normalized slot."""
    return {
        "schema_version": ROI_SCHEMA_VERSION,
        "camera_id": "synthetic-camera-0",
        "reference_frame": {"width": 1280, "height": 720},
        "coordinate_convention": COORDINATE_CONVENTION,
        "slots": [copy.deepcopy(SYNTHETIC_SLOT)],
    }


def test_valid_config_parses_to_explicit_values():
    config = parse_roi_config(valid_config())
    assert isinstance(config, ROIConfig)
    assert config.schema_version == 1
    assert config.camera_id == "synthetic-camera-0"
    assert config.width == 1280
    assert config.height == 720
    assert config.coordinate_convention == COORDINATE_CONVENTION
    assert config.slot_ids == ("SYNTHETIC_A1",)
    assert config.slot("SYNTHETIC_A1").area == pytest.approx(0.06)


def test_validate_returns_ok_for_valid_config():
    ok, problems = validate_roi_config(valid_config())
    assert ok is True
    assert problems == []


def test_unknown_slot_id_lookup_raises_keyerror():
    config = parse_roi_config(valid_config())
    with pytest.raises(KeyError):
        config.slot("NOPE")


@pytest.mark.parametrize("data", [None, 3, "config", [], [valid_config()]])
def test_validate_never_raises_and_rejects_non_object(data):
    ok, problems = validate_roi_config(data)
    assert ok is False
    assert problems


@pytest.mark.synthetic
def test_duplicate_slot_ids_rejected():
    data = valid_config()
    data["slots"].append(copy.deepcopy(SYNTHETIC_SLOT))
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("duplicated" in problem for problem in problems)


@pytest.mark.synthetic
def test_missing_reference_frame_rejected():
    data = valid_config()
    del data["reference_frame"]
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("reference_frame" in problem for problem in problems)


@pytest.mark.synthetic
@pytest.mark.parametrize("width", [0, -1, 1280.0, True, "1280", None])
def test_invalid_width_rejected(width):
    data = valid_config()
    data["reference_frame"]["width"] = width
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("reference_frame.width" in problem for problem in problems)


@pytest.mark.synthetic
@pytest.mark.parametrize("height", [0, -5, 720.0, False, "720"])
def test_invalid_height_rejected(height):
    data = valid_config()
    data["reference_frame"]["height"] = height
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("reference_frame.height" in problem for problem in problems)


@pytest.mark.synthetic
@pytest.mark.parametrize("version", [2, 0, "1", None, True])
def test_invalid_schema_version_rejected(version):
    data = valid_config()
    data["schema_version"] = version
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("schema_version" in problem for problem in problems)


@pytest.mark.synthetic
def test_unsupported_coordinate_convention_rejected():
    data = valid_config()
    data["coordinate_convention"] = "pixel_topleft_xy"
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("coordinate_convention" in problem for problem in problems)


@pytest.mark.synthetic
def test_missing_coordinate_convention_rejected():
    data = valid_config()
    del data["coordinate_convention"]
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("coordinate_convention" in problem for problem in problems)


@pytest.mark.synthetic
def test_empty_camera_id_rejected():
    data = valid_config()
    data["camera_id"] = "   "
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("camera_id" in problem for problem in problems)


@pytest.mark.synthetic
def test_empty_slots_rejected():
    data = valid_config()
    data["slots"] = []
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("at least one slot" in problem for problem in problems)


@pytest.mark.synthetic
def test_fewer_than_three_vertices_rejected():
    data = valid_config()
    data["slots"][0]["polygon"] = [[0.1, 0.1], [0.2, 0.2]]
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("at least 3 vertices" in problem for problem in problems)


@pytest.mark.synthetic
@pytest.mark.parametrize(
    "point",
    [
        [1.01, 0.5],
        [-0.01, 0.5],
        [0.5, 1.5],
        [0.5, -0.5],
        [0.5],
        [0.5, 0.5, 0.5],
        ["0.5", 0.5],
        [True, 0.5],
        [float("nan"), 0.5],
        [float("inf"), 0.5],
    ],
)
def test_invalid_polygon_vertex_rejected(point):
    data = valid_config()
    data["slots"][0]["polygon"][0] = point
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("polygon[0]" in problem for problem in problems)


@pytest.mark.synthetic
def test_polygon_must_be_an_array():
    data = valid_config()
    data["slots"][0]["polygon"] = "not-a-polygon"
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("polygon must be an array" in problem for problem in problems)


@pytest.mark.synthetic
def test_repeated_consecutive_vertex_rejected():
    data = valid_config()
    data["slots"][0]["polygon"] = [
        [0.1, 0.1],
        [0.3, 0.1],
        [0.3, 0.1],
        [0.2, 0.4],
    ]
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("repeated vertex" in problem for problem in problems)


@pytest.mark.synthetic
def test_unknown_top_level_key_rejected():
    data = valid_config()
    data["frame_width"] = 1280
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("unknown key" in problem for problem in problems)


@pytest.mark.synthetic
def test_unknown_slot_key_rejected():
    data = valid_config()
    data["slots"][0]["color"] = "red"
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("unknown key" in problem for problem in problems)


@pytest.mark.synthetic
def test_unknown_reference_frame_key_rejected():
    data = valid_config()
    data["reference_frame"]["channels"] = 3
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("unknown key" in problem for problem in problems)


@pytest.mark.synthetic
def test_slot_must_be_object():
    data = valid_config()
    data["slots"][0] = [SYNTHETIC_SLOT["slot_id"]]
    ok, problems = validate_roi_config(data)
    assert not ok
    assert any("must be an object" in problem for problem in problems)


@pytest.mark.synthetic
def test_parse_raises_with_every_problem():
    data = valid_config()
    data["schema_version"] = 9
    data["camera_id"] = ""
    with pytest.raises(ROIConfigError) as excinfo:
        parse_roi_config(data)
    assert len(excinfo.value.problems) >= 2
    assert "schema_version" in str(excinfo.value)


@pytest.mark.synthetic
def test_load_valid_json_file(tmp_path):
    path = tmp_path / "roi_synthetic.json"
    path.write_text(json.dumps(valid_config()), encoding="utf-8")
    config = load_roi_config(path)
    assert config.slot_ids == ("SYNTHETIC_A1",)


def test_load_invalid_json_file_raises(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ROIConfigError) as excinfo:
        load_roi_config(path)
    assert "invalid JSON" in str(excinfo.value)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(ROIConfigError) as excinfo:
        load_roi_config(tmp_path / "absent.json")
    assert "cannot read" in str(excinfo.value)
