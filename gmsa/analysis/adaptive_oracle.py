"""Headroom of per-prompt adaptive step counts (oracle): for each prompt choose the fewest steps whose output is
within a tolerance of the model's default-step output, and compare the average NFE with the best fixed step count
that meets the same tolerance on average. Large headroom = prompts differ in how many steps they need.

  python -m gmsa.analysis.adaptive_oracle --model anyflow --runs steps1 steps2 steps3 --nfe 1 2 3 --default-nfe 4

Tolerance criteria (per prompt, vs the default-step run "base"): LPIPS to base ≤ tau (fidelity), and optionally the
reference-free aesthetic / DINO-consistency not lower than base by more than a margin.
"""
import argparse, json, os

import numpy as np


def rows(run):
    p = os.path.join(run, "metrics.jsonl")
    return {r["pid"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run names under runs/p2/<model>/q, fewest steps first")
    ap.add_argument("--nfe", nargs="+", type=float, required=True)
    ap.add_argument("--default-nfe", type=float, required=True)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.15, 0.2, 0.3])
    ap.add_argument("--aes-margin", type=float, default=0.1)
    args = ap.parse_args()
    root = os.path.join("runs", "p2", args.model, "q")
    base = rows(os.path.join(root, "base"))
    R = [rows(os.path.join(root, r)) for r in args.runs]
    pids = sorted(set(base).intersection(*[set(r) for r in R]))
    print(f"{args.model}: {len(pids)} prompts; runs {args.runs} (NFE {args.nfe}) vs default NFE {args.default_nfe}")
    for tau in args.taus:
        def ok(r, p):
            m = r[p]
            good = m.get("base_lpips", 1.0) <= tau
            if "aesthetic" in m and "aesthetic" in base[p]:
                good &= m["aesthetic"] >= base[p]["aesthetic"] - args.aes_margin
            return good
        choice = []
        for p in pids:
            n = next((nfe for r, nfe in zip(R, args.nfe) if ok(r, p)), args.default_nfe)
            choice.append(n)
        fixed = next((nfe for r, nfe in zip(R, args.nfe) if np.mean([ok(r, p) for p in pids]) >= 0.9),
                     args.default_nfe)
        hist = {n: choice.count(n) for n in sorted(set(choice))}
        print(f"  tau={tau}: oracle mean NFE {np.mean(choice):.2f} (choices {hist}); "
              f"fixed NFE meeting it for >=90% prompts: {fixed}; saving vs fixed {1 - np.mean(choice) / fixed:.1%}")


if __name__ == "__main__":
    main()
