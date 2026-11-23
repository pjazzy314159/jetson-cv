"""Summarize Nano component benchmarks; writes jetson_benchmark_report.md data."""
import json
import sys
sys.path.insert(0, r"E:\LAB\jetson-cv\src")
from jetson_cv.metrics.benchmark import summarize_latency

d = json.load(open(r"E:\LAB\jetson-cv\experiments\benchmarks\jetson\bench_components.json"))
s = summarize_latency(d["signal_diff_ms"], warmup=50)
c = summarize_latency(d["classifier_infer_ms"], warmup=20)
print("signal", {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
print("infer ", {k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()})
print("prov:", json.dumps(d["provenance"], indent=1))
