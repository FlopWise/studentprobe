"""Score the registered D4 check (reports/phase4_prereg.md, section D4): does a skip-cost sweep on the 8 tuning
prompts order the skip positions as the dev set does?

  python -m gmsa.analysis.d4_sweep [--out runs/summaries/d4_sweep.md]

Thresholds are copied from the registration and must not be edited. Missing inputs are reported as "pending".
"""
import argparse, itertools, json, os

import numpy as np

from gmsa.analysis.d3_diag import MODELS, P, lp

NEAR_TIE = 0.01


def lp_t(model, run, n=8):
    p = os.path.join(P, model, "t", run, "metrics.jsonl")
    if not os.path.exists(p):
        return None
    v = [r["base_lpips"] for r in map(json.loads, open(p)) if "base_lpips" in r]
    return float(np.mean(v)) if len(v) >= n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["# D4 — skip-cost sweep on 8 tuning prompts vs dev ranking (registered)", ""]
    conc = tot = arg_ok = 0
    pending = False
    for m, (ks, runs, _, n) in MODELS.items():
        dev = {k: lp(m, runs[k], n) for k in ks}
        tun = {k: lp_t(m, f"reuse_s{k}") for k in ks}
        f = lambda x: "–" if x is None else f"{x:.3f}"
        L.append(f"**{m}** dev: " + ", ".join(f"k{k} {f(dev[k])}" for k in ks) + " | tuning: "
                 + ", ".join(f"k{k} {f(tun[k])}" for k in ks))
        if None in dev.values() or None in tun.values():
            pending = True
            L.append("pending\n")
            continue
        c = t = 0
        for i, j in itertools.combinations(ks, 2):
            if abs(dev[i] - dev[j]) < NEAR_TIE:
                continue
            t += 1
            c += (dev[i] - dev[j]) * (tun[i] - tun[j]) > 0
        a = min(ks, key=dev.get) == min(ks, key=tun.get)
        conc, tot, arg_ok = conc + c, tot + t, arg_ok + a
        L.append(f"concordant {c}/{t} (near-ties excluded); cheapest position dev k{min(ks, key=dev.get)} / tuning "
                 f"k{min(ks, key=tun.get)} → {'same' if a else 'DIFFERENT'}\n")
    if pending:
        L.append("**pending**")
    else:
        ok = conc >= 21 and arg_ok == len(MODELS)
        L.append(f"total concordant {conc}/{tot}; cheapest position same on {arg_ok}/{len(MODELS)} models → "
                 f"**sweep {'transfers' if ok else 'does not transfer'}** (criterion ≥ 21/23 and 4/4)")
    txt = "\n".join(L)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
