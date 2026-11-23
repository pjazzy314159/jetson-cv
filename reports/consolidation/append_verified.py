"""Append verified Nano rerun rows."""
import csv
P = r"E:\LAB\jetson-cv\docs\research\baseline_comparison.csv"
rows = list(csv.DictReader(open(P, encoding="utf-8")))
f = open(P, "a", encoding="utf-8", newline="")
w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
CIT = "Nano rerun 2026-11-23 (frozen_full cfg, cls_full 427ddc08); metrics_full_test.v3.json"
NEW = [
 dict(challenge="occupancy", model="SmallCNN cls_full (torch CUDA)",
      dataset_or_target="CNRPark-EXT full test (18,982 obs, 960 spaces)",
      metric="MACRO-F1 (true binary)", unit="fraction", value="0.9862",
      uncertainty="B2-B0 diff +0.00006, 95% CI [-0.00086, +0.00104] (10k paired cluster bootstrap, 960 spaces)",
      input_resolution="128x128 crops", model_size="cls_full.pt 364693 B",
      hardware_train="laptop RTX 2060 (weights)", hardware_eval="jetson-nano-A02 MAXN",
      runtime_scope="full replay (signal+classify+state); per-obs dump kept",
      protocol_split="day-separated 2015-11-20/2015-12-22/2016-01-18; frozen thr/audit",
      citation=CIT, comparability="DIRECT (internal)",
      notes="VERIFIED recompute. B2 avoided 48.7% (9732/18982); P1 macro 0.9844; B1 macro 0.8592"),
 dict(challenge="runtime", model="SmallCNN cls_full classifier-only",
      dataset_or_target="CNRPark-EXT crops (500 iters)",
      metric="latency_p50", unit="ms", value="5.5741",
      uncertainty="p90 10.70 p95 10.86 mean 6.42+-1.92; warmup 20",
      input_resolution="128x128", model_size="cls_full.pt",
      hardware_train="N/A", hardware_eval="jetson-nano-A02 MAXN torch1.10 CUDA batch=1",
      runtime_scope="component: inference only (excl. pre/post)",
      protocol_split="500 sequential crops, monotonic timer",
      citation=CIT + "; bench_components.json",
      comparability="DIRECT (internal)",
      notes="MEASURED component. QPS~179 is classifier-only, NOT system FPS"),
 dict(challenge="runtime", model="32x32 grayscale abs-diff trigger",
      dataset_or_target="CNRPark-EXT crops (1999 diffs)",
      metric="latency_p50", unit="ms", value="0.0739",
      uncertainty="p95 0.0768; warmup 50",
      input_resolution="32x32 gray", model_size="N/A (numpy/cv2)",
      hardware_train="N/A", hardware_eval="jetson-nano-A02 MAXN (CPU)",
      runtime_scope="component: change-signal only",
      protocol_split="1999 sequential diffs",
      citation=CIT + "; bench_components.json",
      comparability="DIRECT (internal)",
      notes="MEASURED. Detector overhead ~75x smaller than inference; energy still NOT claimed"),
]
w.writerows(NEW)
print("rows now:", len(rows) + len(NEW))
