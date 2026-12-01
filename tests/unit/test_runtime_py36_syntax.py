"""Python 3.6 compatibility checks for the new runtime package."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reports" / "consolidation"))

import check_py36_syntax as checker  # noqa: E402


def test_runtime_package_passes_py36_check():
    assert checker.main() == 0


def test_runtime_package_has_modules_to_check():
    paths = checker.runtime_sources()
    names = set(path.name for path in paths)
    assert {
        "__init__.py",
        "frame_source.py",
        "adapters.py",
        "roi.py",
        "cropping.py",
        "mailbox.py",
        "live.py",
        "image_replay.py",
        "state.py",
        "events.py",
        "cadence.py",
        "b2.py",
        "smallcnn.py",
    }.issubset(names)


def test_checker_rejects_walrus_operator():
    problems = checker.check_source("value = (x := 1)\n", "walrus.py")
    assert problems
    assert "not valid Python 3.6 syntax" in problems[0]


def test_checker_rejects_future_annotations():
    problems = checker.check_source(
        "from __future__ import annotations\n", "future.py"
    )
    assert any("annotations" in problem for problem in problems)


def test_checker_rejects_dataclasses_import():
    for source in ("import dataclasses\n", "from dataclasses import dataclass\n"):
        problems = checker.check_source(source, "dataclasses_case.py")
        assert any("dataclasses" in problem for problem in problems)


def test_checker_rejects_typing_protocol():
    problems = checker.check_source(
        "from typing import Protocol\n", "protocol.py"
    )
    assert any("Protocol" in problem for problem in problems)

    problems = checker.check_source(
        "import typing\nclass X(typing.Protocol):\n    pass\n", "protocol2.py"
    )
    assert any("Protocol" in problem for problem in problems)


def test_checker_rejects_module_level_camera_and_ml_imports():
    for module in ("cv2", "torch", "tensorrt", "gi", "gst", "app"):
        problems = checker.check_source("import %s\n" % module, "imports.py")
        assert any("module-level import" in problem for problem in problems)


def test_checker_allows_lazy_imports_inside_functions():
    problems = checker.check_source(
        "def open_camera():\n    import cv2\n    return cv2\n", "lazy.py"
    )
    assert problems == []


def test_checker_accepts_plain_runtime_dependencies():
    problems = checker.check_source(
        "import math\nimport time\nimport numpy\n", "plain.py"
    )
    assert problems == []
