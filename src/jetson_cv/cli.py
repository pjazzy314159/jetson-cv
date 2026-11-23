"""Local research CLI. Offline; works without Jetson or licensed datasets.

Commands:
  validate-data  check a manifest JSON (subset format) for schema integrity.
  evaluate       run policies over an observation source (synthetic demo or
                 manifest+crops dir); refuses accuracy claims without labels.
  ablate         run the config sweep from replay.ablate over synthetic or
                 manifest-driven observations; saves decisions + metrics.
  compare        paired cluster-bootstrap diff between two result records that
                 carry per-cluster counts (see statistics JSON format).
  report         render a Markdown summary from result/statistics JSONs.

Real image crops are NOT in this repo; manifest-driven runs need a local crops
directory and print BLOCKED otherwise. Synthetic runs are labelled SYNTHETIC
and refused as benchmark evidence.
"""

import argparse
import glob
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from jetson_cv.metrics.statistics import paired_cluster_bootstrap  # noqa: E402
from jetson_cv.replay import run_policy, summarize  # noqa: E402
from jetson_cv.replay.ablate import default_configs, run_ablation  # noqa: E402


def _synthetic_observations(n_spaces=6, n_obs=24):
    from PIL import Image
    black = Image.new("RGB", (64, 64), (0, 0, 0))
    white = Image.new("RGB", (64, 64), (255, 255, 255))
    out = []
    for s in range(n_spaces):
        seq = []
        for i in range(n_obs):
            occ = 1 if (i // 6 + s) % 2 else 0
            seq.append((i, white if occ else black, occ))
        out.append(seq)
    return out


def _synthetic_clf(_img):
    return 0


def cmd_validate_data(args):
    man = json.load(open(args.manifest, encoding="utf-8"))
    problems = []
    for split in ("val", "test"):
        if split not in man:
            problems.append("missing split %r" % split)
            continue
        for cam, spaces in man[split].items():
            for slot, obs in spaces.items():
                seen = set()
                for row in obs:
                    if len(row) != 3:
                        problems.append("bad row %s/%s" % (cam, slot))
                        continue
                    ts, lab, _rel = row
                    if lab not in (0, 1, "0", "1"):
                        problems.append("bad label %r %s/%s" % (lab, cam, slot))
                    if ts in seen:
                        problems.append("dup ts %s %s/%s" % (ts, cam, slot))
                    seen.add(ts)
    ok = not problems
    print(json.dumps({"manifest": args.manifest, "valid": ok,
                      "problems": problems[:20],
                      "n_problems": len(problems)}, indent=1))
    return 0 if ok else 2


def cmd_evaluate(args):
    if args.synthetic:
        obs = _synthetic_observations()
        tag = "SYNTHETIC"
    else:
        print("BLOCKED: manifest-driven evaluation needs a local crops "
              "directory and licensed data (see docs/research/dataset_licenses.md)")
        return 3
    cfgs = [c for c in default_configs()
            if c["name"] in (args.configs.split(",") if args.configs else ["B2_audit8"])]
    if args.policy:
        cfgs = [{"name": args.policy, "policy": args.policy, "cfg": {}}]
    rec_path = run_ablation(obs, cfgs, _synthetic_clf, args.outdir,
                            dataset_manifest=tag + "_FIXTURE",
                            model_id=tag + "_CONSTANT_CLF")
    print("wrote %s (SYNTHETIC — not benchmark evidence)" % rec_path)
    return 0


def cmd_ablate(args):
    if args.synthetic:
        obs = _synthetic_observations()
        tag = "SYNTHETIC"
    else:
        print("BLOCKED: ablation needs a local crops directory "
              "and licensed data")
        return 3
    rec_path = run_ablation(obs, default_configs(), _synthetic_clf,
                            args.outdir, dataset_manifest=tag + "_FIXTURE",
                            model_id=tag + "_CONSTANT_CLF")
    print("wrote %s (SYNTHETIC — not benchmark evidence)" % rec_path)
    return 0


def cmd_compare(args):
    a = json.load(open(args.a, encoding="utf-8"))
    b = json.load(open(args.b, encoding="utf-8"))

    def clusters(rec, key):
        return rec["clusters"][key]
    res = paired_cluster_bootstrap(
        clusters(a, args.cluster_key), clusters(b, args.cluster_key),
        metrics=tuple(args.metrics.split(",")), n_boot=args.n_boot,
        seed=args.seed, resampling_unit=a.get("resampling_unit", "unspecified"))
    out = {"a": args.a, "b": args.b, "comparison": res}
    print(json.dumps(out, indent=1)[:2000])
    if args.out:
        json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
        print("wrote %s" % args.out)
    return 0


def cmd_recompute(args):
    """Reaggregate persisted per-observation evidence; verify against v3."""
    from jetson_cv.metrics.statistics import paired_cluster_bootstrap

    try:
        return _cmd_recompute_inner(args)
    except Exception as e:
        print("FAIL validation: %s: %s" % (type(e).__name__, e))
        try:
            os.makedirs(args.outdir, exist_ok=True)
            json.dump({"checks": [],
                       "summary": {"n_pass": 0, "n_fail": 1},
                       "error": "%s: %s" % (type(e).__name__, e)},
                      open(os.path.join(args.outdir, "recomputed.json"),
                           "w", encoding="utf-8"), indent=1)
        except Exception:
            pass
        return 1


def _sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_json(path, label, check):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        check(label + "_loadable", False, "%s: %s" % (path, e))
        return None


def _cmd_recompute_inner(args):
    from jetson_cv.metrics.statistics import paired_cluster_bootstrap

    checks, ok_all = [], []

    def check(name, ok, detail=""):
        ok_all.append(bool(ok))
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (": " + str(detail) if detail else ""))

    def finish(note):
        os.makedirs(args.outdir, exist_ok=True)
        json.dump({"checks": checks,
                   "summary": {"n_pass": sum(1 for c in checks if c["pass"]),
                               "n_fail": sum(1 for c in checks if not c["pass"]),
                               "note": note}},
                  open(os.path.join(args.outdir, "recomputed.json"),
                       "w", encoding="utf-8"), indent=1)
        return 0 if all(ok_all) and ok_all else 1

    dump = _load_json(args.raw_dump, "raw_dump", check)
    keys = _load_json(args.sequence_keys, "sequence_keys", check)
    if dump is None or keys is None:
        return finish("unreadable input")
    seqkeys = keys.get("sequence_keys") if isinstance(keys, dict) else keys
    if not isinstance(seqkeys, list) or len(seqkeys) != 960 or \
            any(not isinstance(k, str) for k in seqkeys):
        check("sequence_keys_wellformed", False, type(seqkeys))
        return finish("bad keys")
    check("sequence_keys_wellformed", True, "960 string keys")

    pols = dump.get("policies") if isinstance(dump, dict) else None
    if not isinstance(pols, dict) or sorted(pols) != ["B0", "B1", "B2", "P1"]:
        check("four_policies", False,
              sorted(pols) if isinstance(pols, dict) else type(pols))
        return finish("bad policies")
    check("four_policies", True, "B0/B1/B2/P1")
    try:
        for p in pols:
            if len(pols[p]) != 960:
                raise ValueError("policy %s has %d seqs" % (p, len(pols[p])))
            for s in pols[p]:
                for row in s:
                    if len(row) != 3:
                        raise ValueError("bad row in %s" % p)
    except (ValueError, TypeError) as e:
        check("dump_shape_valid", False, str(e))
        return finish("bad dump shape")
    check("dump_shape_valid", True, "960 seqs/policy, (lab,state,inv) rows")

    man = None
    if args.manifest:
        man = _load_json(args.manifest, "manifest", check)
        if man is None:
            return finish("unreadable manifest")
        try:
            man_seqs = []
            for k in seqkeys:
                for seg in man[k]:
                    man_seqs.append([lab for _rel, lab in seg])
        except (KeyError, TypeError, ValueError) as e:
            check("manifest_joinable", False, str(e))
            return finish("manifest join failed")
        dump_seqs = [[lab for lab, _st, _inv in s] for s in pols["B0"]]
        check("sequence_identity_binding_labels",
              man_seqs == dump_seqs,
              "per-observation label equality, manifest order vs dump order")
        check("n_obs_total", sum(len(s) for s in dump_seqs) == 18982,
              sum(len(s) for s in dump_seqs))
        order_h = __import__("hashlib").sha256(
            "\n".join(seqkeys).encode()).hexdigest()
        check("sequence_order_hash",
              order_h == "b5c4087d3b820978989f8c6032f147d1967ebf5d1e989a0ea68a5590aadc2128",
              order_h[:16])
    else:
        check("sequence_binding_skipped", True, "no --manifest given")
    metrics, clusters = {}, {}
    for pol, seqs in sorted(pols.items()):
        all_recs = [[{"i": i, "label": lab, "state": st, "invoked": bool(inv)}
                     for i, (lab, st, inv) in enumerate(seq)] for seq in seqs]
        m = summarize(all_recs)
        metrics[pol] = m
        cc = []
        for seq in seqs:
            c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for lab, st, _ in seq:
                if st == 1 and lab == 1:
                    c["tp"] += 1
                elif st == 1:
                    c["fp"] += 1
                elif lab == 1:
                    c["fn"] += 1
                else:
                    c["tn"] += 1
            cc.append(c)
        clusters[pol] = cc
    check("n_obs_18982", all(m["n"] == 18982 for m in metrics.values()),
          {p: m["n"] for p, m in metrics.items()})
    INT_FIELDS = ("n", "invocations", "state_flips", "false_transitions",
                  "retained", "retained_wrong", "labelled_transitions",
                  "missed_transitions")
    FLOAT_FIELDS = ("avoided_frac", "precision", "recall", "f1",
                    "free_precision", "free_recall", "free_f1", "macro_f1",
                    "accuracy", "false_transition_rate",
                    "retained_wrong_rate", "missed_rate")
    paired = {}
    for cand in ("B2", "P1", "B1"):
        paired[cand + "_vs_B0"] = paired_cluster_bootstrap(
            clusters[cand], clusters["B0"],
            metrics=("macro_f1", "occupied_f1", "accuracy"),
            n_boot=args.n_boot, seed=args.seed,
            resampling_unit="parking-space sequence",
            ids_a=seqkeys, ids_b=list(seqkeys))
    single = {}
    if args.stats:
        for pol in ("B0", "B1", "B2", "P1"):
            single[pol] = paired_cluster_bootstrap(
                clusters[pol], metrics=("macro_f1", "occupied_f1", "accuracy",
                                        "free_f1"),
                n_boot=10000, seed=20261123,
                resampling_unit="parking-space sequence",
                ids_a=seqkeys, ids_b=None)
    if args.expected:
        exp = _load_json(args.expected, "expected", check)
        if exp is not None:
            for pol, m in sorted(metrics.items()):
                em = exp["policies"][pol]
                for k in INT_FIELDS:
                    check("v3_%s_%s_exact" % (pol, k), m[k] == em[k],
                          "%r vs %r" % (m[k], em[k]))
                for k in FLOAT_FIELDS:
                    check("v3_%s_%s_tol" % (pol, k),
                          abs(m[k] - em[k]) <= args.tolerance,
                          "%r vs %r" % (m[k], em[k]))
                check("v3_%s_confusion_exact" % pol,
                      m["confusion_matrix"] == em["confusion_matrix"],
                      json.dumps(m["confusion_matrix"])[:120])
                check("v3_%s_support_exact" % pol,
                      m["support"] == em["support"], json.dumps(m["support"]))
            eprov = exp.get("provenance", {})
            dprov = dump.get("provenance", {}) if isinstance(dump, dict) else {}
            for k in ("weights_sha256", "run_utc_start", "manifest_n_spaces"):
                check("prov_%s" % k, eprov.get(k) == dprov.get(k),
                      "%r vs %r" % (eprov.get(k), dprov.get(k)))
            check("prov_config", eprov.get("config") == dprov.get("config"), "equal?")
            for ck, ev in sorted(exp.get("paired_cluster_bootstrap", {}).items()):
                got = paired.get(ck)
                if got is None or args.n_boot != 10000 or args.seed != 20261123:
                    check("paired_%s_skipped" % ck, True,
                          "n_boot/seed differ from v3 record")
                    continue
                for mk in ("macro_f1", "occupied_f1", "accuracy"):
                    a = got["estimate_diff_a_minus_b"][mk]
                    b = ev["estimate_diff_a_minus_b"][mk]
                    check("paired_%s_%s_diff" % (ck, mk), abs(a - b) <= 1e-9,
                          "%r vs %r" % (a, b))
                    ca = got["ci_diff_a_minus_b"][mk]
                    cb = ev["ci_diff_a_minus_b"][mk]
                    check("paired_%s_%s_ci" % (ck, mk),
                          all(abs(x - y) <= 1e-9 for x, y in zip(ca, cb)),
                          "%r vs %r" % (ca, cb))
    if args.provenance:
        prov = _load_json(args.provenance, "provenance", check)
        if prov is not None:
            pins, pe = prov.get("inputs", {}), prov.get("execution", {})
            check("prov_model_sha",
                  str(pins.get("model", {}).get("sha256", "")).lower() ==
                  str(dump["provenance"].get("weights_sha256", "")).lower(),
                  pins.get("model", {}).get("sha256", "")[:16])
            check("prov_config_values",
                  pins.get("config", {}).get("values") ==
                  dump["provenance"].get("config"), "equal?")
            check("prov_timestamp",
                  pe.get("start_utc") ==
                  dump["provenance"].get("run_utc_start"),
                  dump["provenance"].get("run_utc_start"))
            check("prov_n_spaces",
                  pins.get("manifest", {}).get("n_spaces") == 960, "960")
            if args.manifest:
                try:
                    mh = _sha_file(args.manifest)
                except OSError as e:
                    mh = None
                    check("manifest_bytes_hashable", False, str(e))
                if mh is not None:
                    check("prov_manifest_sha",
                          mh.lower() == str(pins.get("manifest", {}).get("sha256", "")).lower(), mh[:16])
            oh = __import__("hashlib").sha256(
                "\n".join(seqkeys).encode()).hexdigest()
            if oh != pins.get("manifest", {}).get("sequence_order_sha256"):
                check("prov_order_sha", False, oh[:16])
            else:
                check("prov_order_sha", True, oh[:16])
            for field in ("model", "config", "manifest", "pipeline_code"):
                check("prov_has_%s" % field,
                      isinstance(pins.get(field), dict),
                      type(pins.get(field)).__name__)
            check("prov_has_execution",
                  isinstance(pe, dict) and "start_utc" in pe and
                  "runner_sha256" in pe,
                  ",".join(sorted(pe)) if isinstance(pe, dict) else type(pe).__name__)
            crop = prov.get("crop_inventory", {}) if isinstance(prov, dict) else {}
            check("prov_crop_inventory_recorded",
                  crop.get("n_jpg") == 18982 and "bytes" in crop,
                  "read-only Jetson inventory; bytes not re-measured offline")
            if args.pipeline_code:
                try:
                    ph = _sha_file(args.pipeline_code)
                except OSError as e:
                    ph = None
                    check("pipeline_bytes_hashable", False, str(e))
                if ph is not None:
                    check("prov_pipeline_sha",
                          ph.lower() == str(pins.get("pipeline_code", {}).get("sha256", "")).lower(),
                          ph[:16])
            if args.runner_code:
                try:
                    rh = _sha_file(args.runner_code)
                except OSError as e:
                    rh = None
                    check("runner_bytes_hashable", False, str(e))
                if rh is not None:
                    check("prov_runner_sha",
                          rh.lower() == str(pe.get("runner_sha256", "")).lower(), rh[:16])
    if args.stats:
        st = _load_json(args.stats, "stats", check)
        if st is not None:
            for pol, pent in sorted(st.get("per_policy", {}).items()):
                for mk in ("macro_f1", "occupied_f1", "accuracy", "free_f1"):
                    a = single[pol]["estimate_a"][mk]
                    b = pent["estimate_a"][mk]
                    check("stats_%s_%s_point" % (pol, mk), abs(a - b) <= 1e-9,
                          "%r vs %r" % (a, b))
                    ca = single[pol]["ci_a"][mk]
                    cb = pent["ci_a"][mk]
                    check("stats_%s_%s_ci" % (pol, mk),
                          all(abs(x - y) <= 1e-9 for x, y in zip(ca, cb)),
                          "%r vs %r" % (ca, cb))
            for ck, pent in sorted(st.get("paired", {}).items()):
                base = ck.replace("_vs_B0", "") + "_vs_B0"
                got = paired.get(base)
                if got is None or args.n_boot != 10000 or args.seed != 20261123:
                    check("stats_%s_skipped" % ck, True,
                          "n_boot/seed differ from stats record")
                    continue
                for mk in ("macro_f1", "occupied_f1", "accuracy"):
                    a = got["estimate_diff_a_minus_b"][mk]
                    b = pent["estimate_diff"][mk]
                    check("stats_%s_%s_diff" % (ck, mk), abs(a - b) <= 1e-9,
                          "%r vs %r" % (a, b))
                    ca = got["ci_diff_a_minus_b"][mk]
                    cb = pent["ci_diff"][mk]
                    check("stats_%s_%s_ci" % (ck, mk),
                          all(abs(x - y) <= 1e-9 for x, y in zip(ca, cb)),
                          "%r vs %r" % (ca, cb))
    out = {"checks": checks,
           "metrics": metrics,
           "tolerance": {"float_abs": args.tolerance, "int": "exact",
                         "note": "deterministic recompute with fixed seed; "
                                 "tolerance guards float summation order only"},
           "paired": {k: {"estimate_diff": v["estimate_diff_a_minus_b"],
                           "ci_diff": v["ci_diff_a_minus_b"]}
                      for k, v in paired.items()},
           "single": {p: {"estimate": v["estimate_a"], "ci": v["ci_a"]}
                      for p, v in single.items()},
           "summary": {"n_pass": sum(1 for c in checks if c["pass"]),
                       "n_fail": sum(1 for c in checks if not c["pass"])}}
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(out, open(os.path.join(args.outdir, "recomputed.json"),
                        "w", encoding="utf-8"), indent=1)
    print("wrote %s/recomputed.json %s" % (args.outdir, out["summary"]))
    return 0 if all(ok_all) and ok_all else 1


def cmd_report(args):
    lines = ["# Experiment report", ""]
    for pat in args.inputs:
        for path in sorted(glob.glob(pat)):
            try:
                d = json.load(open(path, encoding="utf-8"))
            except Exception as e:
                lines.append("## %s\n\nNOT AVAILABLE (%s)\n" % (path, e))
                continue
            lines.append("## %s\n" % path)
            if "results" in d:
                for name, r in sorted(d["results"].items()):
                    m = r.get("metrics", {})
                    lines.append(
                        "- %s (%s): n=%s inv=%s macro=%s occF1=%s acc=%s avoided=%s" % (
                            name, r.get("policy"), m.get("n"), m.get("invocations"),
                            _s(m.get("macro_f1")), _s(m.get("f1")),
                            _s(m.get("accuracy")), _s(m.get("avoided_frac"))))
            elif "comparison" in d:
                c = d["comparison"]
                lines.append("- diff: %s" % json.dumps(
                    c.get("estimate_diff_a_minus_b")))
            else:
                lines.append("- keys: %s" % sorted(d.keys()))
            lines.append("")
    text = "\n".join(lines)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print("wrote %s" % args.out)
    else:
        print(text)
    return 0


def _s(v):
    if v is None:
        return "NOT AVAILABLE"
    if isinstance(v, str):
        return v
    return "%.4f" % v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m jetson_cv.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate-data")
    p.add_argument("--manifest", required=True)
    p.set_defaults(fn=cmd_validate_data)
    p = sub.add_parser("evaluate")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--policy", default=None)
    p.add_argument("--configs", default=None)
    p.add_argument("--outdir", default="experiments/cli_eval")
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("ablate")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--outdir", default="experiments/cli_ablation")
    p.set_defaults(fn=cmd_ablate)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--cluster-key", default="clusters")
    p.add_argument("--metrics", default="macro_f1,occupied_f1,accuracy")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("recompute")
    p.add_argument("--raw-dump", required=True)
    p.add_argument("--sequence-keys", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--expected", default=None)
    p.add_argument("--stats", default=None)
    p.add_argument("--provenance", default=None)
    p.add_argument("--pipeline-code", default=None)
    p.add_argument("--runner-code", default=None)
    p.add_argument("--tolerance", type=float, default=1e-9)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--outdir", default="experiments/recomputed")
    p.set_defaults(fn=cmd_recompute)
    p = sub.add_parser("report")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
