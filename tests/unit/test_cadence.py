"""Observation-cadence configuration and sampler tests.

Timestamps are injected deterministically; no camera or real clock is used.
"""

import numpy as np
import pytest

from jetson_cv.runtime.cadence import (
    MODE_FRAME_STRIDE,
    MODE_TIME_INTERVAL,
    CadenceConfigError,
    ObservationCadence,
    ObservationCadenceSampler,
    cadence_from_dict,
)
from jetson_cv.runtime.frame_source import Frame


def frame(index, timestamp):
    """SYNTHETIC_TEST_FIXTURE frame with an explicit capture timestamp."""
    return Frame(index, np.zeros((2, 2, 3), dtype=np.uint8), timestamp)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"stride": 2},
        {"mode": "unknown", "stride": 2},
        {"mode": MODE_FRAME_STRIDE},
        {"mode": MODE_FRAME_STRIDE, "stride": 0},
        {"mode": MODE_FRAME_STRIDE, "stride": -3},
        {"mode": MODE_FRAME_STRIDE, "stride": 2.0},
        {"mode": MODE_FRAME_STRIDE, "stride": True},
        {"mode": MODE_FRAME_STRIDE, "stride": 2, "interval_seconds": 1.0},
        {"mode": MODE_TIME_INTERVAL},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": 0},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": -0.5},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": float("nan")},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": float("inf")},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": True},
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": 0.5, "stride": 2},
        {"mode": MODE_FRAME_STRIDE, "stride": 2, "fps": 30},
    ],
)
def test_invalid_or_ambiguous_cadence_config_is_rejected(data):
    with pytest.raises(CadenceConfigError):
        cadence_from_dict(data)


@pytest.mark.parametrize("data", [None, 3, "frame_stride", []])
def test_cadence_config_must_be_object(data):
    with pytest.raises(CadenceConfigError):
        cadence_from_dict(data)


def test_frame_stride_config_is_explicit():
    cadence = cadence_from_dict({"mode": MODE_FRAME_STRIDE, "stride": 3})
    assert cadence.mode == MODE_FRAME_STRIDE
    assert cadence.stride == 3
    assert cadence.interval_seconds is None


def test_time_interval_config_is_explicit():
    cadence = cadence_from_dict(
        {"mode": MODE_TIME_INTERVAL, "interval_seconds": 0.5}
    )
    assert cadence.mode == MODE_TIME_INTERVAL
    assert cadence.interval_seconds == pytest.approx(0.5)
    assert cadence.stride is None


def test_no_implicit_default_exists():
    with pytest.raises(CadenceConfigError):
        ObservationCadence(MODE_FRAME_STRIDE)


def test_sampler_rejects_empty_or_duplicate_slots():
    cadence = ObservationCadence(MODE_FRAME_STRIDE, stride=2)
    with pytest.raises(CadenceConfigError):
        ObservationCadenceSampler(cadence, [])
    with pytest.raises(CadenceConfigError):
        ObservationCadenceSampler(cadence, ["A", "A"])


@pytest.mark.synthetic
def test_frame_stride_samples_zero_and_multiples_of_stride():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=2), ["A", "B"]
    )
    emitted = {}
    for index in range(6):
        emitted[index] = sampler.observations_for(frame(index, float(index)))
    assert emitted[0] == ("A", "B")
    assert emitted[1] == ()
    assert emitted[2] == ("A", "B")
    assert emitted[3] == ()
    assert emitted[4] == ("A", "B")
    assert emitted[5] == ()

    stats = sampler.stats()
    assert stats["mode"] == MODE_FRAME_STRIDE
    assert stats["frames_read"] == 6
    assert stats["skipped_frames"] == 3
    assert stats["observations"] == {"A": 3, "B": 3}
    assert stats["skipped"] == {"A": 3, "B": 3}
    assert stats["failed_reads"] == 0


@pytest.mark.synthetic
def test_frame_stride_emits_independent_of_capture_timestamps():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=3), ["A"]
    )
    # Deliberately irregular timestamps: stride mode must ignore them.
    timestamps = [0.0, 99.0, 0.1, 50.0, 0.2, 0.3]
    for index, timestamp in enumerate(timestamps):
        sampler.observations_for(frame(index, timestamp))
    assert sampler.stats()["observations"] == {"A": 2}


@pytest.mark.synthetic
def test_time_interval_samples_on_elapsed_monotonic_capture_time():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_TIME_INTERVAL, interval_seconds=0.5), ["A"]
    )
    timestamps = [0.0, 0.4, 1.0, 1.6, 2.1]
    emitted = [sampler.observations_for(frame(i, ts)) for i, ts in enumerate(timestamps)]
    assert emitted == [("A",), (), ("A",), ("A",), ("A",)]
    stats = sampler.stats()
    assert stats["frames_read"] == 5
    assert stats["observations"] == {"A": 4}
    assert stats["skipped"] == {"A": 1}
    assert stats["skipped_frames"] == 1


@pytest.mark.synthetic
def test_time_interval_emits_exactly_at_interval_boundary():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_TIME_INTERVAL, interval_seconds=0.5), ["A"]
    )
    assert sampler.observations_for(frame(0, 10.0)) == ("A",)
    assert sampler.observations_for(frame(1, 10.499)) == ()
    assert sampler.observations_for(frame(2, 10.5)) == ("A",)


@pytest.mark.synthetic
def test_time_interval_rejects_backwards_capture_timestamp():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_TIME_INTERVAL, interval_seconds=0.5), ["A"]
    )
    sampler.observations_for(frame(0, 5.0))
    with pytest.raises(CadenceConfigError):
        sampler.observations_for(frame(1, 4.9))


@pytest.mark.synthetic
def test_sampler_rejects_repeated_or_decreasing_frame_index():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=2), ["A"]
    )
    sampler.observations_for(frame(2, 0.0))
    with pytest.raises(CadenceConfigError):
        sampler.observations_for(frame(2, 1.0))
    with pytest.raises(CadenceConfigError):
        sampler.observations_for(frame(1, 2.0))


@pytest.mark.synthetic
def test_failed_read_creates_no_observation_and_no_skip():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=1), ["A", "B"]
    )
    sampler.observations_for(frame(0, 0.0))
    before = sampler.stats()
    sampler.note_failed_read()
    sampler.note_failed_read()
    after = sampler.stats()

    assert after["failed_reads"] == 2
    assert after["frames_read"] == before["frames_read"]
    assert after["observations"] == before["observations"]
    assert after["skipped"] == before["skipped"]
    assert after["skipped_frames"] == before["skipped_frames"]
    assert after["observations"] == {"A": 1, "B": 1}


@pytest.mark.synthetic
def test_stats_returns_copies():
    sampler = ObservationCadenceSampler(
        ObservationCadence(MODE_FRAME_STRIDE, stride=1), ["A"]
    )
    stats = sampler.stats()
    stats["observations"]["A"] = 999
    stats["failed_reads"] = 42
    assert sampler.stats()["observations"] == {"A": 0}
    assert sampler.stats()["failed_reads"] == 0
