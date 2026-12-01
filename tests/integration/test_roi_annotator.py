"""Backend tests for the local ROI annotation tool (Phase 4.6C).

Synthetic reference frames only: no CNR-EXT imagery, no camera, no Jetson, no
SmallCNN inference. The browser UI (canvas drawing) cannot be automated in this
environment and is covered by the manual checklist in
``tools/roi_annotator/README.md``.
"""

import base64
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("flask", reason="Flask required for the ROI annotator")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOL_DIR = os.path.join(REPO_ROOT, "tools", "roi_annotator")
for path in (REPO_ROOT, os.path.join(REPO_ROOT, "src"), TOOL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import annotator  # noqa: E402

FRAME_W = 640
FRAME_H = 480


def synthetic_frame(width=FRAME_W, height=FRAME_H):
    """SYNTHETIC_TEST_FIXTURE: deterministic BGR frame (blue/green/red ramps)."""
    rows = np.arange(height, dtype=np.uint16).reshape(height, 1, 1)
    cols = np.arange(width, dtype=np.uint16).reshape(1, width, 1)
    base = ((rows * 5 + cols * 3) % 251).astype(np.uint8)
    return np.dstack([base, np.flipud(base), np.fliplr(base)])


def write_png(path, image):
    import cv2

    assert cv2.imwrite(str(path), image)


@pytest.fixture()
def frame_path(tmp_path):
    path = tmp_path / "reference.png"
    write_png(path, synthetic_frame())
    return str(path)


@pytest.fixture()
def app(frame_path):
    application = annotator.create_app(frame_path)
    application.config["TESTING"] = True
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


def config(slots=None, camera_id="camera-test", width=FRAME_W, height=FRAME_H,
           schema_version=1, convention="normalized_topleft_xy"):
    return {
        "schema_version": schema_version,
        "camera_id": camera_id,
        "reference_frame": {"width": width, "height": height},
        "coordinate_convention": convention,
        "slots": slots if slots is not None else [square_slot()],
    }


def square_slot(slot_id="S01"):
    """Pixel-square slot: 120x120 px at (160, 120) on a 640x480 frame."""
    return {
        "slot_id": slot_id,
        "polygon": [
            [0.25, 0.25],
            [0.4375, 0.25],
            [0.4375, 0.5],
            [0.25, 0.5],
        ],
    }


def wide_slot(slot_id="S02"):
    return {
        "slot_id": slot_id,
        "polygon": [[0.1, 0.6], [0.9, 0.6], [0.9, 0.8], [0.1, 0.8]],
    }


# --------------------------------------------------------------- frame/app


def test_valid_reference_image_loads_with_metadata(app):
    meta = app.config["ROI_METADATA"]
    assert meta["width"] == FRAME_W
    assert meta["height"] == FRAME_H
    assert meta["filename"] == "reference.png"
    assert meta["schema_version"] == 1
    assert meta["coordinate_convention"] == "normalized_topleft_xy"


def test_missing_reference_image_is_rejected(tmp_path):
    with pytest.raises(annotator.ReferenceImageError):
        annotator.create_app(str(tmp_path / "nope.png"))


def test_undecodable_reference_image_is_rejected(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(annotator.ReferenceImageError):
        annotator.create_app(str(bad))


def test_empty_reference_image_is_rejected(tmp_path):
    # A zero-byte file is the degenerate "empty image" the tool must refuse.
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(annotator.ReferenceImageError):
        annotator.create_app(str(empty))


def test_non_image_bytes_are_rejected(tmp_path):
    bogus = tmp_path / "bogus.png"
    bogus.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    with pytest.raises(annotator.ReferenceImageError):
        annotator.create_app(str(bogus))


def test_reference_frame_is_read_only(app):
    frame = app.config["ROI_FRAME"]
    assert frame.flags["WRITEABLE"] is False
    with pytest.raises(ValueError):
        frame[0, 0, 0] = 1


# ------------------------------------------------------------------ schema


def test_valid_config_is_accepted(client):
    resp = client.post("/api/validate", json={"config": config()})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["valid"] is True
    assert body["slot_count"] == 1
    assert body["slot_ids"] == ["S01"]


def test_empty_slot_list_is_rejected_by_shared_schema(client):
    # ROI schema v1 requires at least one slot; the tool does not relax it.
    resp = client.post("/api/validate", json={"config": config(slots=[])})
    assert resp.status_code == 400
    assert any("at least one slot" in p for p in resp.get_json()["problems"])


def test_duplicate_slot_ids_are_rejected(client):
    resp = client.post("/api/validate", json={
        "config": config(slots=[square_slot("S01"), wide_slot("S01")])
    })
    assert resp.status_code == 400
    assert any("duplicated" in p for p in resp.get_json()["problems"])


def test_invalid_polygon_is_rejected(client):
    bad = {"slot_id": "S01", "polygon": [[0.1, 0.1], [0.2, 0.2]]}
    resp = client.post("/api/validate", json={"config": config(slots=[bad])})
    assert resp.status_code == 400
    assert any("at least 3 vertices" in p for p in resp.get_json()["problems"])


def test_out_of_range_coordinate_is_rejected(client):
    bad = {"slot_id": "S01", "polygon": [[-0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}
    resp = client.post("/api/validate", json={"config": config(slots=[bad])})
    assert resp.status_code == 400
    assert any("within [0, 1]" in p for p in resp.get_json()["problems"])


def test_self_intersecting_polygon_is_rejected(client):
    bowtie = {"slot_id": "S01",
              "polygon": [[0.1, 0.1], [0.4, 0.4], [0.4, 0.1], [0.1, 0.4]]}
    resp = client.post("/api/validate", json={"config": config(slots=[bowtie])})
    assert resp.status_code == 400
    assert any("self-intersect" in p for p in resp.get_json()["problems"])


def test_reference_frame_mismatch_is_rejected(client):
    resp = client.post("/api/validate", json={
        "config": config(width=1280, height=720)
    })
    assert resp.status_code == 400
    assert "does not match the loaded image" in resp.get_json()["error"]


def test_missing_camera_id_is_rejected(client):
    resp = client.post("/api/validate", json={"config": config(camera_id="  ")})
    assert resp.status_code == 400
    assert any("camera_id" in p for p in resp.get_json()["problems"])


# ------------------------------------------------------------ crop preview


def test_crop_preview_uses_existing_crop_utility(client, app):
    from jetson_cv.runtime.cropping import roi_to_classifier_crop
    from jetson_cv.runtime.roi import parse_roi_config

    cfg = config()
    resp = client.post("/api/crop-preview",
                       json={"config": cfg, "slot_id": "S01"})
    assert resp.status_code == 200
    body = resp.get_json()

    parsed = parse_roi_config(cfg)
    expected = roi_to_classifier_crop(
        app.config["ROI_FRAME"], parsed.slot("S01"), parsed
    )
    assert body["crop_size"] == [int(expected.shape[1]), int(expected.shape[0])]
    assert body["pipeline"] == "jetson_cv.runtime.cropping.roi_to_classifier_crop"
    assert body["max_crop_side"] == 150


def test_crop_preview_dimensions_follow_box_aspect(client):
    square = client.post("/api/crop-preview",
                         json={"config": config(), "slot_id": "S01"})
    assert square.status_code == 200
    assert square.get_json()["crop_size"] == [150, 150]

    wide = client.post("/api/crop-preview",
                       json={"config": config(slots=[wide_slot()]),
                             "slot_id": "S02"})
    assert wide.status_code == 200
    size = wide.get_json()["crop_size"]
    assert size[0] == 150
    assert size[1] < 150


def test_crop_preview_preserves_channel_order(client, app):
    import cv2

    resp = client.post("/api/crop-preview",
                       json={"config": config(), "slot_id": "S01"})
    payload = resp.get_json()["image"].split(",", 1)[1]
    raw = np.frombuffer(base64.b64decode(payload), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert image is not None and image.shape[2] == 3
    # Compare per-channel means with the source rectangle: resizing must not
    # permute B/G/R channels.
    frame = np.asarray(app.config["ROI_FRAME"])
    source = frame[120:240, 160:280]
    assert image.reshape(-1, 3).mean(axis=0) == pytest.approx(
        source.reshape(-1, 3).mean(axis=0), rel=0.05
    )


def test_crop_preview_reports_bbox_from_backend(client):
    body = client.post("/api/crop-preview",
                       json={"config": config(), "slot_id": "S01"}).get_json()
    x0, y0, x1, y1 = body["bbox"]
    assert (x0, y0, x1, y1) == (160, 120, 280, 240)
    assert body["bbox_size"] == [120, 120]


def test_unknown_slot_id_is_rejected(client):
    resp = client.post("/api/crop-preview",
                       json={"config": config(), "slot_id": "nope"})
    assert resp.status_code == 400
    assert "unknown slot_id" in resp.get_json()["error"]


def test_invalid_geometry_returns_error_not_stale_crop(client):
    bad = {"slot_id": "S01",
           "polygon": [[0.5000, 0.2], [0.5001, 0.2], [0.5001, 0.4], [0.5000, 0.4]]}
    resp = client.post("/api/crop-preview",
                       json={"config": config(slots=[bad]), "slot_id": "S01"})
    assert resp.status_code == 400
    body = resp.get_json()
    assert "error" in body
    assert "image" not in body


def test_crop_preview_does_not_mutate_reference_frame(client, app):
    before = np.array(app.config["ROI_FRAME"], copy=True)
    client.post("/api/crop-preview", json={"config": config(), "slot_id": "S01"})
    assert np.array_equal(np.asarray(app.config["ROI_FRAME"]), before)


# ------------------------------------------------------------ import/export


def test_export_contains_exactly_schema_keys(client):
    body = client.post("/api/export", json={"config": config()}).get_json()
    assert body["valid"] is True
    assert set(body["config"]) == set(annotator.CONFIG_KEYS)
    assert body["config"]["schema_version"] == 1
    assert body["config"]["coordinate_convention"] == "normalized_topleft_xy"
    assert body["config"]["reference_frame"] == {"width": FRAME_W, "height": FRAME_H}
    assert body["config"]["slots"][0]["slot_id"] == "S01"
    # No UI state, bbox, or preview data may leak into the export.
    dumped = json.dumps(body["config"])
    assert "bbox" not in dumped and "crop" not in dumped


def test_export_refused_for_invalid_config(client):
    resp = client.post("/api/export", json={"config": config(camera_id="")})
    assert resp.status_code == 400
    assert "config" not in resp.get_json()


def test_import_accepts_valid_config(client):
    text = json.dumps(config(slots=[square_slot("A1"), wide_slot("A2")]))
    resp = client.post("/api/import", json={"text": text})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["slot_count"] == 2
    assert [s["slot_id"] for s in body["config"]["slots"]] == ["A1", "A2"]


def test_import_export_round_trip_preserves_everything(client):
    original = config(slots=[square_slot("A1"), wide_slot("A2")],
                      camera_id="lot-a-cam1")
    exported = client.post("/api/export", json={"config": original}).get_json()
    text = json.dumps(exported["config"])
    imported = client.post("/api/import", json={"text": text}).get_json()
    assert imported["config"] == exported["config"]
    assert imported["config"]["camera_id"] == "lot-a-cam1"
    assert imported["config"]["reference_frame"] == original["reference_frame"]
    assert [s["polygon"] for s in imported["config"]["slots"]] == [
        s["polygon"] for s in original["slots"]
    ]


def test_import_rejects_frame_size_mismatch(client):
    text = json.dumps(config(width=1280, height=720))
    resp = client.post("/api/import", json={"text": text})
    assert resp.status_code == 400
    assert "does not match the loaded image" in resp.get_json()["error"]


def test_import_failure_leaves_state_untouched(client):
    good = json.dumps(config(slots=[square_slot("KEEP")]))
    first = client.post("/api/import", json={"text": good}).get_json()
    assert first["slot_count"] == 1
    before = first["config"]

    bad = client.post("/api/import", json={"text": "{not json"})
    assert bad.status_code == 400

    # Re-importing the good text must still yield the original state; the tool
    # never mutates server state on a failed import (stateless by design).
    again = client.post("/api/import", json={"text": good}).get_json()
    assert again["config"] == before


# --------------------------------------------------------------------- api


def test_index_page_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "ROI annotator" in html
    assert "reference frame" in html.lower()
    assert "{{" not in html


def test_metadata_endpoint(client):
    body = client.get("/api/metadata").get_json()
    assert body["width"] == FRAME_W
    assert body["height"] == FRAME_H
    assert body["filename"] == "reference.png"


def test_frame_endpoint_returns_png_data_url(client):
    body = client.get("/api/frame").get_json()
    assert body["image"].startswith("data:image/png;base64,")
    assert body["width"] == FRAME_W


def test_malformed_json_receives_clear_error(client):
    resp = client.post("/api/validate", data="{oops",
                       content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["error"]


def test_non_json_body_receives_clear_error(client):
    resp = client.post("/api/validate", data="plain", content_type="text/plain")
    assert resp.status_code == 400
    assert "application/json" in resp.get_json()["error"]


def test_missing_config_key_receives_clear_error(client):
    resp = client.post("/api/validate", json={"nope": 1})
    assert resp.status_code == 400
    assert "'config'" in resp.get_json()["error"]


def test_unknown_endpoint_returns_json_404(client):
    resp = client.get("/api/nope")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "unknown endpoint"


def test_no_filesystem_path_endpoints(client):
    # Any attempt to read arbitrary files through the API must fail.
    for path in ("/api/frame?path=/etc/passwd", "/api/frame/C:/Windows/win.ini"):
        resp = client.get(path)
        assert resp.status_code in (200, 404)
        if resp.status_code == 200:
            # The documented endpoint ignores query parameters entirely.
            assert resp.get_json()["width"] == FRAME_W


# --------------------------------------------------- loopback binding (4.6C.1)


def load_runner():
    """Import tools/roi_annotator/run.py under an isolated module name."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "roi_annotator_run", os.path.join(TOOL_DIR, "run.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loopback_host_constant_is_loopback():
    assert annotator.LOOPBACK_HOST == "127.0.0.1"


def test_cli_has_no_host_option(frame_path):
    runner = load_runner()
    options = [opt for action in runner.build_parser()._actions
               for opt in action.option_strings]
    assert "--host" not in options
    # A host override must be rejected outright, not silently ignored.
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--image", frame_path, "--host", "0.0.0.0"])


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "192.168.0.10", "::"])
def test_cli_rejects_any_host_override(frame_path, bad_host):
    runner = load_runner()
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--image", frame_path, "--host", bad_host])


def test_main_binds_loopback_and_disables_debug(frame_path, monkeypatch, capsys):
    runner = load_runner()
    captured = {}

    class FakeApp(object):
        config = {"ROI_METADATA": {"filename": "ref.png", "width": 8, "height": 6}}

        def run(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runner, "create_app",
        lambda path, camera_id_hint=None: FakeApp()
    )
    assert runner.main(["--image", frame_path, "--port", "9123"]) == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9123
    assert captured["debug"] is False
    assert captured["use_reloader"] is False
    out = capsys.readouterr().out
    assert "http://127.0.0.1:9123/" in out
    assert "loopback only" in out


def test_main_reports_bad_image_with_exit_code_two(tmp_path):
    runner = load_runner()
    assert runner.main(["--image", str(tmp_path / "missing.png")]) == 2


def test_index_loads_guard_before_annotator(client):
    html = client.get("/").get_data(as_text=True)
    guard_at = html.find("request_guard.js")
    annotator_at = html.find("annotator.js")
    assert guard_at != -1 and annotator_at != -1
    assert guard_at < annotator_at


# ------------------------------------------------- stale-response guard (4.6C.1)


def read_tool_file(*parts):
    path = os.path.join(REPO_ROOT, "tools", "roi_annotator", *parts)
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def test_annotator_js_tracks_pointer_movement_at_window_level():
    source = read_tool_file("static", "annotator.js")
    assert 'window.addEventListener("mousemove", onPointerMove)' in source
    # The canvas must not own movement, or drags stop at the canvas edge.
    assert 'canvas.addEventListener("mousemove"' not in source
    assert "function screenToImage" in source


def test_annotator_js_uses_request_guard_for_both_requests():
    source = read_tool_file("static", "annotator.js")
    assert "Guard.createGuard()" in source
    assert source.count("Guard.createGuard()") == 2
    assert "state.validateGuard.isCurrent" in source
    assert "state.cropGuard.isCurrent" in source
    assert "function invalidateCrop" in source


def test_export_revocation_is_deferred():
    source = read_tool_file("static", "annotator.js")
    assert "setTimeout(function () { URL.revokeObjectURL(url); }, 20000);" in source


def test_request_guard_node_suite_passes():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not available for the request-guard suite")
    script = os.path.join(REPO_ROOT, "tests", "js", "test_request_guard.js")
    completed = subprocess.run(
        [node, script], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "request-guard tests passed" in completed.stdout


def test_annotator_ui_node_suite_passes():
    """Runs the real annotator.js against the DOM shim (no browser needed)."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not available for the annotator UI suite")
    script = os.path.join(REPO_ROOT, "tests", "js", "test_annotator_ui.js")
    completed = subprocess.run(
        [node, script], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "annotator UI tests passed" in completed.stdout


def test_draft_rendering_handles_zero_vertices():
    # Regression: drawDraft() dereferenced poly[0] on a fresh, empty draft and
    # threw as soon as "New polygon" was pressed.
    source = read_tool_file("static", "annotator.js")
    assert "if (!poly || !poly.length) { return; }" in source


def test_delete_schedules_validation():
    source = read_tool_file("static", "annotator.js")
    start = source.index("function deleteSelected()")
    end = source.index("function renameSelected()")
    body = source[start:end]
    assert "scheduleValidate()" in body


def test_crop_requests_are_blocked_during_drag():
    source = read_tool_file("static", "annotator.js")
    start = source.index("function runCropPreview()")
    end = source.index("function showValidity")
    body = source[start:end]
    assert "if (state.drag)" in body
    assert "cancelScheduledCrop()" in body
