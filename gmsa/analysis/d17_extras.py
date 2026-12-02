"""D17 and D18, the values reported without a threshold, and the comparisons chosen after seeing the scored results (marked exploratory).
No verdict comes from this file; the registered scorer is gmsa/analysis/d17_gap.py.
  python -m gmsa.analysis.d17_extras [--out runs/summaries/d17_extras.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, os

import numpy as np

from gmsa.analysis.d17_gap import MODELS, N_HELD, QUAL, VB, f3, f4, paired, run, speed

KEYS = ("base_lpips",) + QUAL + VB
GRID = {"wan22_4s": "grid2_05", "anyflow": "grid2", "rcm": "grid2"}


def x(m, a, b):
    s = speed(m, "base")
    return f"{s['e2e'] / speed(m, a)['e2e']:.3f}× vs {s['e2e'] / speed(m, b)['e2e']:.3f}×"


def versus(L, m, a, b, label):
    A, B = run(m, "d17", a, N_HELD), run(m, "d17", b, N_HELD)
    if not A or not B or not speed(m, a) or not speed(m, b):
        L.append(f"- {label}: pending")
        return
    L.append(f"- {label}, {x(m, a, b)}:")
    for k in KEYS:
        L.append(f"  - {k}: {(f4 if k in VB else f3)(paired(A, B, k))}")


def level(L, m):
    B = run(m, "d17", "base", N_HELD)
    L.append(f"- base levels on {m}: " + ", ".join(f"{k} {np.mean([v[k] for v in B.values()]):.3f}" for k in QUAL + VB))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d17_extras.md"))
    args = ap.parse_args()
    L = ["# D17 and D18: values without a threshold; exploratory comparisons", "", "## Registered as reported without a threshold", ""]
    versus(L, "wan22_4s", "p_5551", "grid2_05", "fis n=5 − grid2, wan22_4s")
    for m in ("wan22_4s", "anyflow"):
        c = speed(m, "compiled_int8" if m == "wan22_4s" else "compiled")
        b, sk, st, ta = speed(m, "base"), speed(m, "skip2"), speed(m, "stack"), speed(m, "tae")
        L.append(f"- {m}, stack vs its parts, e2e speedup: skip2 {b['e2e'] / sk['e2e']:.3f}×, tae {b['e2e'] / ta['e2e']:.3f}×, compiled{'+INT8' if m == 'wan22_4s' else ''} {b['e2e'] / c['e2e']:.3f}×, stack {b['e2e'] / st['e2e']:.3f}×; peak {st['peak']} GB, base {b['peak']} GB")
    for m in MODELS:
        s = speed(m, "skip2")
        if s:
            L.append(f"- {m}, tae vs skip k=2, e2e speedup on one H100: tae {speed(m, 'base')['e2e'] / speed(m, 'tae')['e2e']:.3f}×, skip {speed(m, 'base')['e2e'] / s['e2e']:.3f}×")
    L += ["", "## Exploratory, chosen after seeing the scored results", ""]
    for m in MODELS:
        level(L, m)
    for m in MODELS:
        versus(L, m, "p_1001", GRID[m], f"same two full calls: reuse at calls 2 and 3 (p_1001) − the student's own two-call grid, {m}")
    for m in ("anyflow", "rcm"):
        versus(L, m, "tae", GRID[m], f"tiny decoder − two-call grid, {m}")
    versus(L, "anyflow", "stack", GRID["anyflow"], "stack − two-call grid, anyflow")
    versus(L, "wan22_4s", "plan20_stack", "stack", "planner 2.0× stack − skip stack, wan22_4s")
    versus(L, "anyflow", "plan20_stack", "stack", "planner stack − skip stack, anyflow")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
