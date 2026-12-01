"""SYNTHETIC_TEST_FIXTURE inspections with no device, tools or capture."""

import ast
import importlib.util
import io
import json
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "csi_device_preflight.py"
SPEC = importlib.util.spec_from_file_location("csi_device_preflight", SCRIPT)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


@pytest.fixture
def local(monkeypatch):
    class Local:
        system = "Linux"
        machine = "aarch64"
        tools = {"gst-inspect-1.0", "systemctl"}
        opencv = "YES"
        backend = True
        calls = []
        paths = []
        replies = {
            ("gst-inspect-1.0", "--version"): (0, "GStreamer 1.14.5\n"),
            ("gst-inspect-1.0", "nvarguscamerasrc"): (0, "  Version 1.0.0\n"),
            ("systemctl", "is-active", "nvargus-daemon.service"): (0, "active\n"),
        }

    local = Local()

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected camera or network call")

    def import_module(name):
        assert name == "cv2"
        if local.opencv is None:
            raise ModuleNotFoundError("missing", name="cv2")
        module = SimpleNamespace(
            __version__="4.1.1", VideoCapture=forbidden,
            getBuildInformation=lambda: "   GStreamer: %s\n" % local.opencv,
        )
        if local.backend:
            module.CAP_GSTREAMER = 1800
        return module

    def read_release(path, **kwargs):
        local.paths.append(path)
        assert path == "/etc/nv_tegra_release"
        return io.StringIO("# R32 (release), REVISION: 6.1, PRIVATE_HINT=secret-user\n")

    def run(args, **kwargs):
        command = tuple(args)
        local.calls.append(command)
        assert kwargs["timeout"] == 5
        assert not kwargs.get("shell")
        assert kwargs["env"]["GST_REGISTRY_UPDATE"] == "no"
        reply = local.replies[command]
        if isinstance(reply, BaseException):
            raise reply
        return subprocess.CompletedProcess(args, reply[0], reply[1])

    monkeypatch.setattr(preflight, "platform", SimpleNamespace(
        system=lambda: local.system, machine=lambda: local.machine,
        python_version=lambda: "3.6.9", node=forbidden,
    ))
    monkeypatch.setattr(preflight, "importlib", SimpleNamespace(import_module=import_module))
    monkeypatch.setattr(preflight, "open", read_release, raising=False)
    monkeypatch.setattr(preflight, "shutil", SimpleNamespace(
        which=lambda executable: executable if executable in local.tools else None,
    ))
    monkeypatch.setattr(preflight.subprocess, "run", run)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    return local


def test_preflight_reports_software_and_leaves_hardware_unchecked(local, capsys):
    assert preflight.main() == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["platform"] == {
        "status": "available", "system": "Linux", "machine": "aarch64", "python": "3.6.9",
        "l4t": {"status": "available", "release": "R32.6.1"}, "appears_jetson": True,
    }
    assert all(check["status"] == "available" for check in report["software"].values())
    assert report["software"]["nvarguscamerasrc"]["version"] == "1.0.0"
    assert report["software"]["gstreamer"]["version"] == "1.14.5"
    assert report["software"]["argus_service"]["state"] == "active"
    for key in ("static_configuration", "camera_hardware", "frame_capture"):
        assert report[key]["status"] == "not_checked"
    assert local.calls == list(local.replies)
    assert local.paths == ["/etc/nv_tegra_release"]
    assert "secret-user" not in captured.out + captured.err
    assert "Camera hardware and capture: not_checked" in captured.err


def test_preflight_missing_opencv_and_tools(local):
    local.opencv = None
    local.tools.clear()
    software = preflight.inspect()["software"]
    assert software["opencv"]["status"] == "unavailable"
    assert software["opencv_gstreamer"]["status"] == "not_checked"
    assert software["opencv_backend"]["status"] == "not_checked"
    assert software["gst_inspect"]["status"] == "unavailable"
    assert software["nvarguscamerasrc"]["status"] == "not_checked"
    assert software["argus_service"]["status"] == "unavailable"
    assert not local.calls


def test_preflight_distinguishes_opencv_build_and_backend(local):
    local.opencv = "NO"
    software = preflight.inspect()["software"]
    assert software["opencv"]["status"] == "available"
    assert software["opencv_gstreamer"]["status"] == "unavailable"
    assert software["opencv_backend"]["status"] == "available"
    local.backend = False
    assert preflight.inspect()["software"]["opencv_backend"]["status"] == "unavailable"


def test_preflight_plugin_absent_and_service_inactive(local):
    local.replies[("gst-inspect-1.0", "nvarguscamerasrc")] = (
        255, "No such element or plugin 'nvarguscamerasrc'\n",
    )
    local.replies[("systemctl", "is-active", "nvargus-daemon.service")] = (3, "inactive\n")
    software = preflight.inspect()["software"]
    assert software["nvarguscamerasrc"] == {
        "status": "unavailable", "returncode": 255, "excerpt": "nvarguscamerasrc not found",
    }
    assert software["argus_service"] == {"status": "unavailable", "returncode": 3,
                                        "state": "inactive"}


def test_preflight_timeout_nonzero_and_output_sanitization(local):
    secret = "username@private-host TOKEN=private-value"
    local.machine = secret
    local.replies[("gst-inspect-1.0", "--version")] = (
        subprocess.TimeoutExpired("gst-inspect-1.0", 5, output=secret)
    )
    local.replies[("gst-inspect-1.0", "nvarguscamerasrc")] = (9, secret)
    local.replies[("systemctl", "is-active", "nvargus-daemon.service")] = (1, secret)
    report = preflight.inspect()
    software = report["software"]
    assert software["gstreamer"] == {"status": "error", "detail": "command timed out"}
    assert software["nvarguscamerasrc"]["status"] == "error"
    assert software["nvarguscamerasrc"]["returncode"] == 9
    assert software["argus_service"]["status"] == "error"
    assert report["platform"]["machine"] == "other"
    assert secret not in json.dumps(report)


def test_preflight_non_linux_avoids_l4t_and_service_queries(local):
    local.system, local.machine = "Windows", "AMD64"
    report = preflight.inspect()
    assert report["platform"]["l4t"]["status"] == "not_applicable"
    assert report["platform"]["appears_jetson"] is False
    assert report["software"]["argus_service"]["status"] == "not_applicable"
    assert all(command[0] != "systemctl" for command in local.calls)
    assert not local.paths


def test_preflight_has_python36_syntax():
    ast.parse(SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 6))
