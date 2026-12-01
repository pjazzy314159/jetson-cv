"""Inspect local CSI software prerequisites without starting capture."""

import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys


_RELEASE = "/etc/nv_tegra_release"
_TIMEOUT = 5
_VERSION = r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}"
_SYSTEMS = ("Linux", "Windows", "Darwin")
_MACHINES = ("aarch64", "arm64", "armv7l", "x86_64", "AMD64", "i386", "i686")
_SERVICE_STATES = ("active", "inactive", "failed", "activating", "deactivating",
                   "reloading", "maintenance", "unknown")


def _check(status, **facts):
    return dict(status=status, **facts)


def _version(value):
    if isinstance(value, str) and re.fullmatch(_VERSION, value):
        return value
    return None


def _l4t_release():
    try:
        with open(_RELEASE, encoding="utf-8", errors="replace") as stream:
            line = stream.readline(512)
    except FileNotFoundError:
        return _check("unavailable")
    except OSError:
        return _check("error", detail="could not read L4T release")
    match = re.match(r"^# R([0-9]{1,3}) \(release\), REVISION: ([0-9]{1,3}\.[0-9]{1,3})(?:,|\s|$)",
                     line)
    if match is None:
        return _check("error", detail="unrecognized L4T release format")
    return _check("available", release="R%s.%s" % match.groups())


def _opencv_checks():
    try:
        cv2 = importlib.import_module("cv2")
    except ModuleNotFoundError as exc:
        status = "unavailable" if exc.name == "cv2" else "error"
        return (_check(status, detail="OpenCV import failed"),
                _check("not_checked"), _check("not_checked"))
    except Exception:
        return (_check("error", detail="OpenCV import failed"),
                _check("not_checked"), _check("not_checked"))

    module = _check("available", version=_version(getattr(cv2, "__version__", None)))
    backend = _check("available" if hasattr(cv2, "CAP_GSTREAMER") else "unavailable")
    try:
        info = cv2.getBuildInformation()
        match = re.search(r"^\s*GStreamer:[ \t]*(YES|NO)\b", info, re.MULTILINE)
    except Exception:
        return module, _check("error", detail="OpenCV build inspection failed"), backend
    if match is None:
        return module, _check("not_checked", detail="GStreamer build flag missing"), backend
    return module, _check("available" if match[1] == "YES" else "unavailable"), backend


def _command(executable, *args):
    if not shutil.which(executable):
        return _check("unavailable", detail="tool missing"), ""
    env = dict(os.environ, LC_ALL="C", GST_REGISTRY_UPDATE="no", GST_DEBUG="0")
    try:
        result = subprocess.run(
            [executable] + list(args), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=_TIMEOUT, env=env,
            encoding="utf-8", errors="replace", check=False,
        )
    except subprocess.TimeoutExpired:
        return _check("error", detail="command timed out"), ""
    except OSError:
        return _check("error", detail="command could not start"), ""
    status = "available" if result.returncode == 0 else "error"
    return _check(status, returncode=result.returncode), result.stdout


def _gstreamer_checks():
    executable = "gst-inspect-1.0"
    version, output = _command(executable, "--version")
    tool = _check("unavailable" if version.get("detail") == "tool missing" else "available")
    if version["status"] == "available":
        match = re.search(r"^GStreamer (" + _VERSION + r")\s*$", output, re.MULTILINE)
        if match:
            version.update(version=match[1], excerpt="GStreamer " + match[1])
        else:
            version.update(status="error", detail="GStreamer version line missing")
    if tool["status"] == "unavailable":
        return tool, version, _check("not_checked", detail="gst-inspect-1.0 missing")

    plugin, output = _command(executable, "nvarguscamerasrc")
    if plugin["status"] == "available":
        plugin["excerpt"] = "nvarguscamerasrc inspection succeeded"
        match = re.search(r"^[ \t]*Version[ \t]+(" + _VERSION + r")\s*$",
                          output, re.MULTILINE)
        if match:
            plugin["version"] = match[1]
    elif re.search(r"^No such element or plugin ['\"]?nvarguscamerasrc['\"]?\s*$",
                   output, re.MULTILINE):
        plugin.update(status="unavailable", excerpt="nvarguscamerasrc not found")
    elif "returncode" in plugin:
        plugin["detail"] = "nvarguscamerasrc inspection failed"
    return tool, version, plugin


def _argus_state(system):
    if system != "Linux":
        return _check("not_applicable")
    state, output = _command("systemctl", "is-active", "nvargus-daemon.service")
    value = output.strip()
    if value in _SERVICE_STATES:
        status = "available" if state["returncode"] == 0 and value == "active" else "unavailable"
        state.update(status=status, state=value)
    elif "returncode" in state:
        state.update(status="error", detail="Argus state could not be queried")
    return state


def inspect():
    """Return sanitized facts from local software inspection only."""
    system = platform.system()
    machine = platform.machine()
    release = _l4t_release() if system == "Linux" else _check("not_applicable")
    opencv, build, backend = _opencv_checks()
    tool, gst_version, plugin = _gstreamer_checks()
    candidate = machine in ("aarch64", "arm64") and release["status"] == "available"
    return {
        "schema_version": 1,
        "platform": _check(
            "available", system=system if system in _SYSTEMS else "other",
            machine=machine if machine in _MACHINES else "other",
            python=_version(platform.python_version()), l4t=release,
            appears_jetson=candidate,
        ),
        "static_configuration": _check("not_checked", detail="explicit camera profile required"),
        "software": {
            "opencv": opencv, "opencv_gstreamer": build, "opencv_backend": backend,
            "gst_inspect": tool, "gstreamer": gst_version, "nvarguscamerasrc": plugin,
            "argus_service": _argus_state(system),
        },
        "camera_hardware": _check("not_checked"),
        "frame_capture": _check("not_checked"),
    }


def main():
    report = inspect()
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    print()
    print("Software: " + ", ".join(
        "%s=%s" % (name, check["status"])
        for name, check in sorted(report["software"].items())
    ) + ". Camera hardware and capture: not_checked.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
