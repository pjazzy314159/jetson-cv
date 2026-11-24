"""Integration checks for the Phase 4.1 runtime foundations (no camera, no B2)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jetson_cv.runtime.adapters import InMemoryFrameSource
from jetson_cv.runtime.cadence import (
    MODE_FRAME_STRIDE,
    ObservationCadence,
    ObservationCadenceSampler,
)
from jetson_cv.runtime.frame_source import Frame, FrameReadError, FrameSource
from jetson_cv.runtime.roi import load_roi_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def bgr(value):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame."""
    return np.full((6, 8, 3), value, dtype=np.uint8)


def synthetic_roi():
    """SYNTHETIC_TEST_FIXTURE: two rectangular slots, not real coordinates."""
    return {
        "schema_version": 1,
        "camera_id": "synthetic-camera-0",
        "reference_frame": {"width": 1280, "height": 720},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [
            {
                "slot_id": "SYNTHETIC_A",
                "polygon": [
                    [0.10, 0.10],
                    [0.40, 0.10],
                    [0.40, 0.40],
                    [0.10, 0.40],
                ],
            },
            {
                "slot_id": "SYNTHETIC_B",
                "polygon": [
                    [0.50, 0.10],
                    [0.80, 0.10],
                    [0.80, 0.40],
                    [0.50, 0.40],
                ],
            },
        ],
    }


class StepClock(object):
    def __init__(self, start=0.0, step=0.5):
        self.value = start
        self.step = step

    def __call__(self):
        current = self.value
        self.value += self.step
        return current


@pytest.mark.synthetic
@pytest.mark.integration
def test_roi_file_plus_frame_stride_cadence_replay(tmp_path):
    path = tmp_path / "roi_synthetic.json"
    path.write_text(json.dumps(synthetic_roi()), encoding="utf-8")
    config = load_roi_config(path)
    assert config.slot_ids == ("SYNTHETIC_A", "SYNTHETIC_B")

    source = InMemoryFrameSource(
        [bgr(1), bgr(2), bgr(3), bgr(4), bgr(5)], clock=StepClock()
    )
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=2), config.slot_ids
    )

    observed = []
    for frame in source:
        due = sampler.observations_for(frame)
        if due:
            observed.append((frame.index, due))

    assert observed == [
        (0, ("SYNTHETIC_A", "SYNTHETIC_B")),
        (2, ("SYNTHETIC_A", "SYNTHETIC_B")),
        (4, ("SYNTHETIC_A", "SYNTHETIC_B")),
    ]
    stats = sampler.stats()
    assert stats["frames_read"] == 5
    assert stats["observations"] == {"SYNTHETIC_A": 3, "SYNTHETIC_B": 3}
    assert stats["skipped_frames"] == 2


@pytest.mark.synthetic
@pytest.mark.integration
def test_failed_read_does_not_create_observation():
    class FlakySource(FrameSource):
        def __init__(self):
            FrameSource.__init__(self)
            self.images = [bgr(1), bgr(2)]
            self.position = 0
            self.failed_once = False

        def read(self):
            self._ensure_open()
            if self.position == 1 and not self.failed_once:
                self.failed_once = True
                raise FrameReadError("simulated decode failure")
            if self.position >= len(self.images):
                return None
            frame = Frame(self.position, self.images[self.position], 0.0)
            self.position += 1
            return frame

    source = FlakySource()
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=1), ["SYNTHETIC_A"]
    )
    while True:
        try:
            frame = source.read()
        except FrameReadError:
            sampler.note_failed_read()
            continue
        if frame is None:
            break
        sampler.observations_for(frame)

    stats = sampler.stats()
    assert stats["frames_read"] == 2
    assert stats["failed_reads"] == 1
    assert stats["observations"] == {"SYNTHETIC_A": 2}


@pytest.mark.integration
def test_runtime_import_does_not_pull_optional_or_camera_modules():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + existing if existing else ""
    )
    code = (
        "import sys\n"
        "import jetson_cv.runtime.adapters\n"
        "import jetson_cv.runtime.roi\n"
        "import jetson_cv.runtime.cadence\n"
        "import jetson_cv.runtime.b2\n"
        "import jetson_cv.runtime.smallcnn\n"
        "forbidden = [name for name in "
        "('cv2', 'torch', 'tensorrt', 'gi', 'gst', 'app') "
        "if name in sys.modules]\n"
        "print(','.join(forbidden))\n"
        "sys.exit(1 if forbidden else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
