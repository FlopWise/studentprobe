"""Seed diversity (D3): for each prompt, mean pairwise cosine distance between the DINOv2 clip embeddings of its seeds
(runs/p2/<model>/div/base: 8 held-out prompts x 4 seeds, scored by gmsa.eval.run_eval). Reported as mean over prompts
with a bootstrap 95% CI over prompts; differences vs a reference model are paired by prompt.

  python -m gmsa.analysis.diversity --runs runs/p2/wan/div/base runs/p2/anyflow/div/base --ref runs/p2/wan/div/base
"""
import argparse, itertools, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.summarize import boot


def per_prompt(run):
    emb = defaultdict(list)
    for l in open(os.path.join(run, "metrics.jsonl")):
        r = json.loads(l)
        if "dino" in r:
            e = np.asarray(r["dino"], float)
            emb[r["pid"]].append(e / np.linalg.norm(e))
    return {p: float(np.mean([1 - a @ b for a, b in itertools.combinations(v, 2)])) for p, v in emb.items() if len(v) > 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--out")
    args = ap.parse_args()
    ref = per_prompt(args.ref) if args.ref else {}
    lines = ["| run | prompts | DINO diversity (1−cos) | Δ vs ref [95% CI] |", "|---|---|---|---|"]
    for run in args.runs:
        d = per_prompt(run)
        v = list(d.values())
        lo, hi = boot(v)
        cell = "–"
        common = sorted(set(d) & set(ref))
        if ref and run != args.ref and len(common) > 1:
            diff = [d[p] - ref[p] for p in common]
            dlo, dhi = boot(diff)
            cell = f"{np.mean(diff):+.4f} [{dlo:+.4f},{dhi:+.4f}]" + ("°" if dlo <= 0 <= dhi else "")
        lines.append(f"| {run} | {len(v)} | {np.mean(v):.4f} [{lo:.4f},{hi:.4f}] | {cell} |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
