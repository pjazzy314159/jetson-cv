"""Golden tests: dwell-time errors and benchmark latency stats."""

import math

import pytest

from jetson_cv.metrics.benchmark import percentile, summarize_latency
from jetson_cv.metrics.dwell import dwell_summary, filter_valid, mae, rmse


@pytest.mark.synthetic
def test_dwell_mae_rmse_golden():
    pairs = [(11.0, 10.0), (12.0, 10.0), (13.0, 10.0), (5.0, None)]
    s = dwell_summary(pairs)
    assert s["n_valid"] == 3
    assert s["n_censored_excluded"] == 1
    assert s["mae_seconds"] == pytest.approx(2.0)
    assert s["rmse_seconds"] == pytest.approx(math.sqrt(14 / 3))


@pytest.mark.synthetic
def test_dwell_all_censored_refuses():
    with pytest.raises(ValueError):
        dwell_summary([(5.0, None)])


@pytest.mark.synthetic
def test_filter_valid_counts_censored():
    valid, censored = filter_valid([(1.0, 2.0), (3.0, None)])
    assert valid == [(1.0, 2.0)] and censored == 1
    assert mae([1.0, 2.0, 3.0]) == pytest.approx(2.0)


@pytest.mark.synthetic
def test_rmse_empty_refuses():
    with pytest.raises(ValueError):
        rmse([])


@pytest.mark.synthetic
def test_percentile_golden_1_to_10():
    s = [float(x) for x in range(1, 11)]
    assert percentile(s, 50) == pytest.approx(5.5)
    assert percentile(s, 90) == pytest.approx(9.1)
    assert percentile(s, 95) == pytest.approx(9.55)


@pytest.mark.synthetic
def test_summarize_latency_warmup_exclusion():
    samples = [100.0, 200.0] + [float(x) for x in range(1, 11)]
    out = summarize_latency(samples, warmup=2)
    assert out["n_total"] == 12
    assert out["n_warmup_excluded"] == 2
    assert out["n_steady"] == 10
    assert out["median_ms"] == pytest.approx(5.5)
    assert out["p90_ms"] == pytest.approx(9.1)
    assert out["p95_ms"] == pytest.approx(9.55)
    assert out["qps_from_median"] == pytest.approx(1000.0 / 5.5)


@pytest.mark.synthetic
def test_summarize_latency_empty_refuses():
    with pytest.raises(ValueError):
        summarize_latency([1.0], warmup=1)
