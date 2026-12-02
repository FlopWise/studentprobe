"""Mechanism statistics from probe runs (method=probe logs in samples.jsonl).

  python -m gmsa.analysis.mechanism --runs runs/p2/wan/q/base runs/p2/anyflow/q/base runs/p2/rcm/q/base \
      --out runs/summaries/d1_mechanism.md

For each run and each (segment, step) of branch 0 we average over prompts:
  res_rel_l1  = ||R_s - R_{s-1}||_1 / ||R_{s-1}||_1 of the block-stack residual R (what step caches reuse),
  res_cos     = cosine(R_s, R_{s-1}) per token, averaged,
  mag_ratio   = ||R_s|| / ||R_{s-1}|| per token (MagCache's statistic),
  temb_rel_l1 = rel. L1 change of the timestep embedding (TeaCache's indicator, before rescaling),
  in_rel_l1   = rel. L1 change of the stack input (noisy latent tokens).
"""
import argparse, json, os
from collections import defaultdict

import numpy as np

KEYS = ("res_rel_l1", "res_cos", "mag_ratio", "temb_rel_l1", "in_rel_l1")


def collect(run):
    agg = defaultdict(lambda: defaultdict(list))
    for line in open(os.path.join(run, "samples.jsonl")):
        r = json.loads(line)
        for row in (r.get("method") or {}).get("log") or []:
            if row["branch"] != 0:
                continue
            k = (row["seg"], row["step"])
            agg[k]["t"].append(row["t"])
            for key in KEYS:
                if row.get(key) is not None:
                    agg[k][key].append(row[key])
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--max-seg", type=int, default=0, help="segments to show (AR models have one per chunk)")
    args = ap.parse_args()
    out = []
    for run in args.runs:
        agg = collect(run)
        out.append(f"\n### {run}\n")
        out.append("| seg | step | t | " + " | ".join(KEYS) + " |")
        out.append("|" + "---|" * (3 + len(KEYS)))
        for (seg, step) in sorted(agg):
            if seg > args.max_seg:
                continue
            d = agg[(seg, step)]
            cells = [f"{np.mean(d[k]):.4f}" if d.get(k) else "–" for k in KEYS]
            out.append(f"| {seg} | {step} | {np.mean(d['t']):.1f} | " + " | ".join(cells) + " |")
    txt = "\n".join(out)
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
