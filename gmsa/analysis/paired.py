"""Paired comparison of two runs of the same model on a metric (default: LPIPS to the model's own output), with a
bootstrap 95% CI over prompts (cluster bootstrap over prompts when runs have several seeds).
  python -m gmsa.analysis.paired anyflow reuse_013 grid_drop2 [--metric base_lpips] [--kind h]"""
import argparse, os

import numpy as np

from gmsa.analysis.summarize import fmt_diff, load


def compare(model, a, b, metric="base_lpips", kind="q", raw=False):
    _, Ma = load(os.path.join("runs", "p2", model, kind, a))
    _, Mb = load(os.path.join("runs", "p2", model, kind, b))
    keys = sorted(k for k in Ma if k in Mb and metric in Ma[k] and metric in Mb[k])
    pids = [k[0] for k in keys]
    res = fmt_diff([Ma[k][metric] for k in keys], [Mb[k][metric] for k in keys],
                   groups=pids if len(set(pids)) < len(pids) else None)     # one seed: plain (Phase 2) bootstrap
    if raw:
        return res + (len(keys),)
    return f"{model}: {a} − {b} ({metric}, {kind}, n={len(keys)}): {res[0]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--metric", default="base_lpips")
    ap.add_argument("--kind", default="q")
    args = ap.parse_args()
    print(compare(args.model, args.a, args.b, args.metric, args.kind))


if __name__ == "__main__":
    main()
