"""Integration: Phase 4.1 cadence plus the Phase 4.2 B2 controller.

No camera, ROI crop extraction, model, or B2 live validation is involved.
"""

import numpy as np
import pytest

from jetson_cv.runtime.adapters import InMemoryFrameSource
from jetson_cv.runtime.b2 import B2MultiSlotController
from jetson_cv.runtime.cadence import (
    MODE_FRAME_STRIDE,
    ObservationCadence,
    ObservationCadenceSampler,
)
from jetson_cv.runtime.frame_source import Frame, FrameReadError, FrameSource
from jetson_cv.runtime.roi import parse_roi_config


def frame_image(value):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR frame used directly as a crop."""
    return np.full((32, 32, 3), value, dtype=np.uint8)


def synthetic_roi():
    """SYNTHETIC_TEST_FIXTURE: slot IDs only; polygons are not real ROIs."""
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


@pytest.mark.synthetic
@pytest.mark.integration
def test_cadence_selects_slots_and_controller_observes_only_those():
    config = parse_roi_config(synthetic_roi())
    source = InMemoryFrameSource(
        [frame_image(value) for value in (0, 0, 0, 0, 0)]
    )
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=2), config.slot_ids
    )
    controller = B2MultiSlotController(
        config.slot_ids, lambda observed_crop: 1
    )

    for frame in source:
        due = sampler.observations_for(frame)
        for slot_id in due:
            controller.observe(slot_id, frame.image)

    # Frames 0, 2, 4 are due; odd frames produce no per-slot observation.
    for slot_id in config.slot_ids:
        slot = controller.controller(slot_id)
        assert slot.observation_count == 3
        assert slot.invocation_count == 1
        assert slot.observations_since_classification == 2

    stats = sampler.stats()
    assert stats["frames_read"] == 5
    assert stats["observations"] == {
        "SYNTHETIC_A": 3,
        "SYNTHETIC_B": 3,
    }


@pytest.mark.synthetic
@pytest.mark.integration
def test_failed_frame_read_creates_no_b2_observation():
    class FlakySource(FrameSource):
        def __init__(self):
            FrameSource.__init__(self)
            self.images = [frame_image(0), frame_image(0)]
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
    controller = B2MultiSlotController(
        ["SYNTHETIC_A"], lambda observed_crop: 1
    )

    while True:
        try:
            frame = source.read()
        except FrameReadError:
            sampler.note_failed_read()
            continue
        if frame is None:
            break
        for slot_id in sampler.observations_for(frame):
            controller.observe(slot_id, frame.image)

    slot = controller.controller("SYNTHETIC_A")
    assert slot.observation_count == 2
    assert slot.invocation_count == 1
    assert sampler.stats()["failed_reads"] == 1
    assert sampler.stats()["observations"] == {"SYNTHETIC_A": 2}
