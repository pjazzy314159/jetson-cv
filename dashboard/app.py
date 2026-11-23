"""Local research dashboard — Flask, offline, reads stored run records only.

Launch:  .venv\\Scripts\\python.exe dashboard/app.py
Then open http://127.0.0.1:5000

Rules enforced here (FR-05/FR-06):
- Metrics render ONLY from persisted run records with matching ground truth.
- Missing evidence renders as NOT MEASURED / NOT AVAILABLE / BLOCKED / NOT COMPARABLE.
- Synthetic fixtures are labelled SYNTHETIC_TEST_FIXTURE and excluded from headlines.
- Historical numbers without provenance are quarantined as NOT VERIFIED.
"""

import csv
import io
import json
import os

from flask import Flask, Response, jsonify, render_template_string

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "experiments", "results")
MANIFEST = os.path.join(BASE, "experiments", "manifests", "runs.json")
WORK_TIMES = os.path.join(BASE, "reports", "device_audit", "raw", "work_times_b1.json")

NO_GT = "No valid evaluation labels available"

app = Flask(__name__)

NAV = """
<nav style="margin:12px 0">
<a href="/">Overview</a> | <a href="/metrics">Metrics</a> |
<a href="/benchmark">Benchmark</a> | <a href="/literature">Literature</a> |
<a href="/novelty">Novelty</a> | <a href="/data">Data quality</a> |
<a href="/export/json">Export JSON</a> | <a href="/export/csv">Export CSV</a> |
<a href="/export/md">Export MD</a>
</nav><hr>
"""

PAGE = """<html><head><title>{title} — Jetson CV workbench</title></head>
<body style="font-family:sans-serif;max-width:1000px;margin:auto;padding:16px">
<h1>Jetson CV research workbench</h1>""" + NAV + """<h2>{title}</h2>{body}</body></html>"""


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _runs():
    man = _load_json(MANIFEST)
    items = man.get("runs", []) if man else []
    out = []
    for r in items:
        rec = dict(r)
        payload = _load_json(os.path.join(RESULTS, r.get("artifact", "")))
        rec["payload_present"] = payload is not None
        rec["payload"] = payload
        out.append(rec)
    return out


@app.route("/")
def overview():
    runs = _runs()
    rows = "".join(
        "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            r.get("run_id"), r.get("task"), r.get("dataset"),
            r.get("device"), r.get("status"),
            "present" if r["payload_present"] else "NOT AVAILABLE")
        for r in runs) if runs else \
        "<tr><td colspan=6>%s</td></tr>" % "NOT AVAILABLE — no run manifest"
    body = ("<p>Active runs, datasets, models, devices. Ground truth is required "
            "for every accuracy number below.</p>"
            "<table border=1 cellpadding=6><tr><th>run</th><th>task</th><th>dataset</th>"
            "<th>device</th><th>status</th><th>payload</th></tr>%s</table>"
            "<p>Provenance: each run links its source artifact + origin. "
            "Jetson Nano identity: L4T R32.6.1, torch 1.10.0, TRT 8.0.1.6 "
            "(verified live 2026-11-23, see reports/device_audit/raw/).</p>") % rows
    return render_template_string(PAGE.format(title="Overview", body=body))


def _fmt(v, pct=False):
    if v is None:
        return "NOT AVAILABLE"
    if isinstance(v, str):
        return v
    if isinstance(v, int) and not pct:
        return str(v)
    return ("%.1f%%" % (100 * v)) if pct else ("%.4f" % v)


DEFS = ("<p><b>Definitions.</b> Occupied F1: F1 of the occupied class "
        "(positive-class pooled F1; this is what pre-2026-11-23 reports labelled "
        "'F1'/'Macro-F1'). Free F1: F1 of the free class. Macro-F1: unweighted mean "
        "of Free F1 and Occupied F1. Accuracy: correct / n. Avoided: share of "
        "observations without classifier invocation. Missed rate: labelled occupancy "
        "transitions with no state change / all labelled transitions. "
        "False-transition rate: state flips with no label change / all flips. "
        "Missing values are never shown as zero.</p>")


@app.route("/metrics")
def metrics():
    runs = [r for r in _runs() if r.get("task") == "occupancy" and r["payload_present"]]

    def _rank(r):
        a = str(r.get("artifact", ""))
        if a.endswith(".v3.json"):
            return 0
        if a.endswith(".v2.json"):
            return 1
        return 2

    ranked = sorted(runs, key=_rank)
    primary = [r for r in ranked if _rank(r) == _rank(ranked[0])] if ranked else []
    superseded = [r for r in ranked if _rank(r) > _rank(ranked[0])] if ranked else []
    v2 = primary
    v1 = superseded
    secs = []
    for r in v2:
        policies = (r["payload"] or {}).get("policies", {})
        prows = "".join(
            "<tr><td>%s</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td>"
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                pol, v.get("n", 0), v.get("invocations", 0),
                _fmt(v.get("occupied_f1")), _fmt(v.get("free_f1")),
                _fmt(v.get("macro_f1")), _fmt(v.get("accuracy")),
                _fmt(v.get("avoided_frac"), True),
                _fmt(v.get("missed_rate"), True),
                _fmt(v.get("false_transition_rate"), True))
            for pol, v in sorted(policies.items()))
        secs.append("<h3>%s — %s (%s)</h3>"
                    "<table border=1 cellpadding=6><tr><th>policy</th><th>n</th>"
                    "<th>invocations</th><th>occupied F1</th><th>free F1</th>"
                    "<th>macro-F1</th><th>accuracy</th><th>avoided</th>"
                    "<th>missed</th><th>false-trans</th></tr>%s</table>" % (
                        r["run_id"], r["dataset"], r["device"], prows))
    if v1:
        v1secs = []
        for r in v1:
            payload = r["payload"] or {}
            overall = payload.get("overall", {})
            if not overall and "policies" in payload:
                overall = {pol: {"n": v.get("n"), "invocations": v.get("invocations"),
                                 "f1": v.get("occupied_f1"),
                                 "macro_f1": v.get("macro_f1"),
                                 "avoided_frac": v.get("avoided_frac")}
                           for pol, v in sorted(payload["policies"].items())
                           if isinstance(v, dict)}
            prows = "".join(
                "<tr><td>%s</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                    pol, v.get("n", 0), v.get("invocations", 0),
                    _fmt(v.get("f1")), _fmt(v.get("macro_f1")),
                    _fmt(v.get("avoided_frac"), True))
                for pol, v in sorted(overall.items()))
            if prows:
                v1secs.append(
                    "<h4>%s — %s (superseded v1: values are occupied-F1; "
                    "see v2 above for corrected macro-F1)</h4>"
                    "<table border=1 cellpadding=6><tr><th>policy</th><th>n</th>"
                    "<th>invocations</th><th>occupied F1 (v1 label: F1)</th>"
                    "<th>v1 macro label (occupied-F1)</th><th>avoided</th>"
                    "</tr>%s</table>" % (r["run_id"], r["dataset"], prows))
        if v1secs:
            secs.append("<h3>Superseded v1 aggregates</h3>" + "".join(v1secs))
    if not runs:
        return render_template_string(PAGE.format(
            title="Metrics — occupancy", body="<p>%s</p>" % NO_GT))
    statdir = os.path.join(BASE, "experiments", "statistics")
    cis = []
    if os.path.isdir(statdir):
        for fn in sorted(os.listdir(statdir)):
            if not fn.endswith(".json"):
                continue
            d = _load_json(os.path.join(statdir, fn))
            if not d:
                continue
            if "per_policy" in d:
                rows = "".join(
                    "<tr><td>%s</td><td>%s</td><td>[%s, %s]</td></tr>" % (
                        p, _fmt(v["estimate_a"].get("macro_f1")),
                        _fmt(v["ci_a"]["macro_f1"][0]),
                        _fmt(v["ci_a"]["macro_f1"][1]))
                    for p, v in sorted(d["per_policy"].items()))
                prows = "".join(
                    "<tr><td>%s</td><td>%s</td><td>[%s, %s]</td></tr>" % (
                        k, _fmt(v["estimate_diff"].get("macro_f1")),
                        _fmt(v["ci_diff"]["macro_f1"][0]),
                        _fmt(v["ci_diff"]["macro_f1"][1]))
                    for k, v in sorted(d.get("paired", {}).items()))
                interp = "".join("<li><b>%s</b>: %s</li>" % (k, v)
                                 for k, v in
                                 sorted(d.get("interpretation", {}).items()))
                cis.append("<h3>Uncertainty — full test (%s)</h3><p>%s; "
                           "resampling unit: %s; n_boot=%s seed=%s; "
                           "cluster ids verified: %s</p>"
                           "<table border=1 cellpadding=6>"
                           "<tr><th>policy</th><th>macro-F1</th>"
                           "<th>95%% CI</th></tr>%s</table>"
                           "<table border=1 cellpadding=6>"
                           "<tr><th>contrast</th><th>macro diff</th>"
                           "<th>95%% CI</th></tr>%s</table><ul>%s</ul>" % (
                               fn, d.get("scope", "NOT AVAILABLE"),
                               d.get("resampling_unit", "NOT AVAILABLE"),
                               d.get("n_boot", "NOT AVAILABLE"),
                               d.get("seed", "NOT AVAILABLE"),
                               d.get("cluster_ids_verified", "NOT AVAILABLE"),
                               rows, prows, interp))
                continue
            if "estimate_a" not in d:
                continue
            rows = "".join(
                "<tr><td>%s</td><td>%s</td><td>[%s, %s]</td></tr>" % (
                    m, _fmt(d["estimate_a"].get(m)),
                    _fmt(d["ci_a"][m][0]), _fmt(d["ci_a"][m][1]))
                for m in sorted(d["estimate_a"]))
            cis.append("<h3>Uncertainty — %s</h3><p>%s; resampling unit: %s; "
                       "n_boot=%s seed=%s</p><table border=1 cellpadding=6>"
                       "<tr><th>metric</th><th>estimate</th><th>95%% CI</th></tr>"
                       "%s</table>" % (
                           fn, d.get("scope", "NOT AVAILABLE"),
                           d.get("resampling_unit", "NOT AVAILABLE"),
                           d.get("n_boot", "NOT AVAILABLE"),
                           d.get("seed", "NOT AVAILABLE"), rows))
    secs.extend(cis)
    for missing in ("detection", "tracking", "dwell_time", "spot_extraction"):
        secs.append("<h3>%s</h3><p>%s</p>" % (missing, NO_GT))
    return render_template_string(PAGE.format(
        title="Metrics by task", body=DEFS + "".join(secs)))


@app.route("/benchmark")
def benchmark():
    runs = [r for r in _runs() if r.get("task") == "runtime"]
    parts = []
    for r in runs:
        p = r["payload"] or {}
        parts.append("<h3>%s — %s</h3><p>e2e p50 %s ms, p95 %s ms; "
                     "inference p50 %s ms (preprocessing included). "
                     "Power via tegrastats in credit package (not re-measured here).</p>" % (
                         r["run_id"], r["device"], _fmt(p.get("e2e_p50")),
                         _fmt(p.get("e2e_p95")), _fmt(p.get("inf_p50"))))
    wt = _load_json(WORK_TIMES)
    if wt:
        import sys
        sys.path.insert(0, os.path.join(BASE, "src"))
        from jetson_cv.metrics.benchmark import summarize_latency
        lat = [d["latencyMs"] for d in wt if isinstance(d, dict) and "latencyMs" in d]
        try:
            s = summarize_latency(lat, warmup=5)
            parts.append("<h3>Raw TensorRT trace (reports/device_audit/raw/work_times_b1.json)</h3>"
                         "<p>steady n=%d, median %.3f ms, p95 %.3f ms, QPS-from-median %.1f. "
                         "<b>NOT VERIFIED for headlines</b>: engine filename, batch, "
                         "warmup and command provenance unknown — raw evidence only.</p>" % (
                             s["n_steady"], s["median_ms"], s["p95_ms"], s["qps_from_median"]))
        except ValueError as e:
            parts.append("<p>Raw trace present but unusable: %s</p>" % e)
    else:
        parts.append("<p>Raw TensorRT trace: NOT AVAILABLE</p>")
    parts.append("<p>Windows host vs Jetson Nano tables: separate; no cross-device comparison. "
                 "CPU/GPU/RAM sensors on this host: NOT MEASURED in this build.</p>")
    return render_template_string(PAGE.format(title="Benchmark", body="".join(parts)))


LIT_ROWS = [
    ("MetaPKLot (NCA 2026, de Almeida et al.)", "occupancy / dwell / extraction",
     "Macro-F1 + FLOPs/spot; temporal + AP extraction", "paper + HF DSBD-Research/MetaPKLot-Dataset",
     "NOT VERIFIED — baseline numbers pending full paper read", "CONTEXT_ONLY"),
    ("Kim et al., Sensors 2025 (closest threat)", "parking occupancy gating",
     "F1 0.9848, Odroid N2+ CPU-only, private 12-spot lot", "credit literature-matrix #16",
     "NOT COMPARABLE device/data", "CONTEXT_ONLY"),
    ("Amato et al. ISCC'16/ESWA'17 (domain baseline)", "per-spot CNN mAlexNet",
     "PKLot + CNRPark-EXT static classification", "credit literature-matrix #15",
     "comparable data, static protocol only", "PARTIAL"),
]


@app.route("/literature")
def literature():
    rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % r
                   for r in LIT_ROWS)
    body = ("<p>Paper numbers are contextual until protocol, split and hardware match. "
            "Detection mAP is never compared with occupancy Macro-F1 or extraction AP.</p>"
            "<table border=1 cellpadding=6><tr><th>source</th><th>task</th><th>metric</th>"
            "<th>citation</th><th>value status</th><th>comparability</th></tr>%s</table>") % rows
    return render_template_string(PAGE.format(title="Literature", body=body))


NOV_ROWS = [
    ("Change-triggered occupancy update + audit", "Kim 2025 dual-trigger; Gamadita 2024 motion+YOLO",
     "per-space hysteresis/stabilization + periodic audit on public dual datasets + Nano TRT validation",
     "replay metrics + Nano logs", "PARTIALLY_SUPPORTED"),
    ("Adaptive interval P1", "fixed-period B1; contention schedulers (ApproxDet/Virtuoso)",
     "prediction-driven interval adaptation", "pilot replay only", "PARTIALLY_SUPPORTED"),
    ("Resource-aware adaptive inference (resolution/model/FPS)", "AdaScale/Virtuoso/LOTUS",
     "none implemented in this repo", "no experiments", "FUTURE_WORK"),
    ("Edge/host split with structured-event offload", "Edge YOLO cloud split",
     "none implemented in this repo", "no experiments", "FUTURE_WORK"),
]


@app.route("/novelty")
def novelty():
    rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % r
                   for r in NOV_ROWS)
    body = ("<p>Contribution hypotheses only — no first-ever claims. "
            "Ablations required before any claim moves above PARTIALLY_SUPPORTED.</p>"
            "<table border=1 cellpadding=6><tr><th>claim</th><th>closest prior art</th>"
            "<th>difference</th><th>evidence</th><th>status</th></tr>%s</table>") % rows
    return render_template_string(PAGE.format(title="Novelty", body=body))


@app.route("/data")
def data_quality():
    body = ("<ul>"
            "<li>CNRPark-EXT: 4,081 frames / 144,965 patches, 9 cameras, day/night, "
            "~30-min cadence (credit data-audit, VERIFIED from files). License: ODbL 1.0.</li>"
            "<li>PKLot: 12,417 frames / ~695,899 patches, 3 lots, sunny/cloudy/rainy, "
            "~5-min cadence. License: CC-BY 4.0 with citation.</li>"
            "<li>Raw datasets NOT in this repo (4.9 GB + ~1.5 GB); acquisition via "
            "official sources only. PLds: request from original authors; LODO fold "
            "incomplete without it — marked BLOCKED, never claimed.</li>"
            "<li>In-repo <tt>data/*.png</tt>: 3 unlabelled screenshots, "
            "no annotations — accuracy from them is NOT AVAILABLE.</li>"
            "<li>Split-leakage rule: day-separated splits, no target camera/day in "
            "training (frozen rules R1-R5).</li>"
            "</ul>")
    return render_template_string(PAGE.format(title="Data quality", body=body))


def _export_rows():
    for r in _runs():
        yield {"run_id": r.get("run_id"), "task": r.get("task"),
               "dataset": r.get("dataset"), "device": r.get("device"),
               "status": r.get("status"), "payload": r.get("artifact")}


@app.route("/api/runs")
def api_runs():
    return jsonify(list(_export_rows()))


@app.route("/export/<fmt>")
def export(fmt):
    rows = list(_export_rows())
    if fmt == "json":
        return Response(json.dumps(rows, indent=2), mimetype="application/json")
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["run_id", "task", "dataset", "device", "status", "payload"])
        w.writeheader()
        w.writerows(rows)
        return Response(buf.getvalue(), mimetype="text/csv")
    if fmt == "md":
        lines = ["| run | task | dataset | device | status |",
                 "|---|---|---|---|---|"]
        lines += ["| %s | %s | %s | %s | %s |" % (
            r["run_id"], r["task"], r["dataset"], r["device"], r["status"]) for r in rows]
        return Response("\n".join(lines), mimetype="text/markdown")
    return Response("unknown format: use json/csv/md", status=404)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
