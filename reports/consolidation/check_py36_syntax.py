"""Python 3.6 grammar/import-boundary check for ``jetson_cv.runtime``.

The Nano target runs Python 3.6.9. This check statically parses every module in
``src/jetson_cv/runtime`` with the 3.6 grammar and rejects known runtime
hazards that a grammar check alone cannot see:

- ``from __future__ import annotations`` (Python 3.7+ only),
- ``dataclasses`` imports (not in the 3.6 stdlib),
- ``typing.Protocol`` (Python 3.8+),
- module-level imports of OpenCV, torch, TensorRT, GStreamer, PyCUDA, or the
  Jetson-only ``app`` module. Lazy imports inside functions are allowed.

This is a static check, not proof of end-to-end 3.6 execution. It does not
detect every newer stdlib/API difference (for example PEP 585 generics parse
fine under the 3.6 grammar).
"""

import ast
import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = REPO_ROOT / "src" / "jetson_cv" / "runtime"

_MODULE_LEVEL_FORBIDDEN = frozenset(
    ("cv2", "torch", "torchvision", "tensorrt", "gi", "gst", "pycuda", "app")
)
_FORBIDDEN_IMPORTS_ANYWHERE = frozenset(("dataclasses",))


def runtime_sources():
    """Return runtime module paths in deterministic order."""
    return sorted(RUNTIME_DIR.rglob("*.py"))


def _module_level_import_roots(tree):
    roots = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                roots.append(node.module.split(".")[0])
    return roots


def check_source(source, filename="<string>"):
    """Return a list of Python 3.6 compatibility problems for one source."""
    problems = []
    try:
        tree = ast.parse(source, filename=filename, feature_version=(3, 6))
    except SyntaxError as exc:
        return ["%s: not valid Python 3.6 syntax: %s" % (filename, exc)]

    for root in _module_level_import_roots(tree):
        if root in _MODULE_LEVEL_FORBIDDEN:
            problems.append(
                "%s: module-level import of %r is forbidden (must be lazy)"
                % (filename, root)
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            for alias in node.names:
                if alias.name == "annotations":
                    problems.append(
                        "%s: 'from __future__ import annotations' is 3.7+"
                        % (filename,)
                    )
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS_ANYWHERE:
                    problems.append(
                        "%s: import of %r is not available on Python 3.6"
                        % (filename, root)
                    )
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_IMPORTS_ANYWHERE:
                    problems.append(
                        "%s: import of %r is not available on Python 3.6"
                        % (filename, root)
                    )
            if node.module == "typing":
                for alias in node.names:
                    if alias.name == "Protocol":
                        problems.append(
                            "%s: typing.Protocol is Python 3.8+" % (filename,)
                        )
        if isinstance(node, ast.Attribute):
            value = node.value
            if (
                isinstance(value, ast.Name)
                and value.id == "typing"
                and node.attr == "Protocol"
            ):
                problems.append(
                    "%s: typing.Protocol is Python 3.8+" % (filename,)
                )
    return problems


def check_file(path):
    """Return problems for one file path (UTF-8)."""
    source = io.open(str(path), "r", encoding="utf-8").read()
    return check_source(source, filename=str(path))


def main():
    sources = runtime_sources()
    if not sources:
        print("PY36 CHECK FAILED: no runtime modules found under %s" % RUNTIME_DIR)
        return 1
    problems = []
    for path in sources:
        problems.extend(check_file(path))
    if problems:
        print("PY36 CHECK FAILED (%d problem(s)):" % len(problems))
        for problem in problems:
            print("  " + problem)
        return 1
    print(
        "PY36 CHECK OK: %d runtime module(s) parse under Python 3.6 grammar"
        % (len(sources),)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
