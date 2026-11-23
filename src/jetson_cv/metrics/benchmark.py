"""Benchmark statistics: warmup exclusion + percentile summary.

Method (pinned, see docs/research/benchmark_protocols.md):
- monotonic high-resolution timer at collection time (perf_counter_ns);
- fixed warmup count excluded BEFORE aggregation;
- percentiles via linear interpolation on sorted samples;
- raw per-iteration samples persisted alongside aggregates (no cherry-picked best).
"""

from __future__ import annotations


def percentile(sorted_samples, q):
    """q in [0,100]; linear interpolation. Golden: 1..10 -> p50=5.5 p90=9.1 p95=9.55."""
    if not sorted_samples:
        raise ValueError("no samples: benchmark NOT MEASURED")
    if not (0 <= q <= 100):
        raise ValueError("q out of range")
    s = sorted(sorted_samples)
    if len(s) == 1:
        return float(s[0])
    rank = (q / 100) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def summarize_latency(samples_ms, warmup=0):
    samples = list(samples_ms)  # materialize once: generators are single-pass
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    steady = samples[warmup:]
    if not steady:
        raise ValueError("no steady-state samples after warmup: NOT MEASURED")
    s = sorted(steady)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    p50 = percentile(s, 50)
    return {
        "n_total": len(samples),
        "n_warmup_excluded": min(warmup, len(samples)),
        "n_steady": n,
        "mean_ms": mean,
        "std_ms": var ** 0.5,
        "min_ms": s[0],
        "max_ms": s[-1],
        "p50_ms": p50,
        "median_ms": p50,
        "p90_ms": percentile(s, 90),
        "p95_ms": percentile(s, 95),
        "qps_from_median": 1000.0 / p50 if p50 > 0 else 0.0,
    }
