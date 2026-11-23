"""Regression tests: latency stats accept single-pass generators intact."""

import pytest

from jetson_cv.metrics.benchmark import summarize_latency


def _gen():
    for x in range(1, 11):
        yield float(x)


@pytest.mark.synthetic
def test_generator_matches_list():
    from_list = summarize_latency([float(x) for x in range(1, 11)], warmup=2)
    from_gen = summarize_latency(_gen(), warmup=2)
    assert from_gen == from_list
    assert from_gen["n_total"] == 10
    assert from_gen["n_warmup_excluded"] == 2
    assert from_gen["n_steady"] == 8
    assert from_gen["median_ms"] == pytest.approx(6.5)


@pytest.mark.synthetic
def test_generator_fully_consumed_by_warmup_refuses():
    with pytest.raises(ValueError):
        summarize_latency(iter([1.0, 2.0]), warmup=2)


@pytest.mark.synthetic
def test_negative_warmup_refuses():
    with pytest.raises(ValueError):
        summarize_latency([1.0, 2.0, 3.0], warmup=-1)


@pytest.mark.synthetic
def test_empty_generator_refuses():
    with pytest.raises(ValueError):
        summarize_latency(iter([]))
