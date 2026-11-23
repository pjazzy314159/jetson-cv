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
    p = sub.add_parser("report")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
