"""Summarise mechanism probes written by gmsa.probes.run_probe.

  python -m gmsa.analysis.probe_report runs/p2/probes/wan.json runs/p2/probes/anyflow.json --out runs/summaries/d4.md

Attention (per model, per step; mean over sampled layers, heads, prompts; ± = std over prompts):
  cov@p = attention mass captured by the top-p fraction of keys (oracle upper bound for sparse attention at density p),
  blk@p = per-query block oracle: mass of the best p fraction of 128-token key blocks (granularity limit),
  sel@p = mass captured by the key blocks the pooled-score block top-k rule (gmsa.methods.sparse) selects at density p,
  Hn    = entropy / log(#keys) (1 = uniform).
Blocks (per model, per step; mean over the 30 blocks and prompts):
  rel   = ||block residual|| / ||block input||,
  cos   = cosine(block residual, same block's residual at the previous step) (what block caches assume is ~1),
  dchg  = ||r_s - r_{s-1}|| / ||r_{s-1}||.
AR models: one segment per chunk; rows are averaged over segments unless --per-seg.
"""
import argparse, json, math, os
from collections import defaultdict

import numpy as np

COV = ("cov@0.05", "cov@0.1", "cov@0.2")


def _by_prompt(rows, key_fn, val_fn):
    """mean over everything except prompt, then mean ± std over prompts."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = val_fn(r)
        if v is None:
            continue
        acc[key_fn(r)][r.get("pid")].append(v)
    out = {}
    for k, per in acc.items():
        m = [np.mean(v) for v in per.values()]
        out[k] = (float(np.mean(m)), float(np.std(m)) if len(m) > 1 else float("nan"), len(m))
    return out


def fmt(x):
    m, s, _ = x
    return f"{m:.3f}" if math.isnan(s) else f"{m:.3f}±{s:.3f}"


def report(path, per_seg=False):
    d = json.load(open(path))
    name = d.get("model", os.path.basename(path))
    seg = (lambda r: r["seg"]) if per_seg else (lambda r: 0)
    key = lambda r: (seg(r), r["step"])
    out = [f"\n### {name} ({path})\n"]
    A = d.get("attn", [])
    if A:
        t = _by_prompt(A, key, lambda r: r["t"])
        cov_cols = list(COV) + [c for c in ("blk@0.1", "blk@0.2", "sel@0.1", "sel@0.2", "sel@0.3") if c in A[0]]
        cols = {c: _by_prompt(A, key, lambda r, c=c: float(np.mean(r[c])) if c in r else None) for c in cov_cols}
        hn = _by_prompt(A, key, lambda r: float(np.mean(r["entropy"])) / math.log(r["L"]))
        L = _by_prompt(A, key, lambda r: r["L"])
        errs = sum("mask_error" in r for r in A)
        out.append(f"Attention ({len(A)} layer-calls{'; mask_mod errors: %d' % errs if errs else ''})\n")
        out.append("| seg | step | t | keys | " + " | ".join(cov_cols) + " | Hn |")
        out.append("|" + "---|" * (5 + len(cov_cols)))
        for k in sorted(t):
            out.append(f"| {k[0]} | {k[1]} | {t[k][0]:.1f} | {L[k][0]:.0f} | " +
                       " | ".join(fmt(cols[c][k]) if k in cols[c] else "–" for c in cov_cols) + f" | {fmt(hn[k])} |")
        lay = _by_prompt(A, lambda r: r["layer"], lambda r: float(np.mean(r["cov@0.1"])))
        out.append("\ncov@0.1 by layer (all steps): " + ", ".join(f"L{k}={v[0]:.3f}" for k, v in sorted(lay.items())))
    B = d.get("blocks", [])
    if B:
        t = _by_prompt(B, key, lambda r: r["t"])
        rel = _by_prompt(B, key, lambda r: r["rel"])
        cos = _by_prompt(B, key, lambda r: r.get("cos_prev"))
        chg = _by_prompt(B, key, lambda r: r.get("rel_change"))
        out.append(f"\nBlocks ({len(B)} block-calls)\n")
        out.append("| seg | step | t | rel | cos | dchg |")
        out.append("|---|---|---|---|---|---|")
        for k in sorted(t):
            out.append(f"| {k[0]} | {k[1]} | {t[k][0]:.1f} | {fmt(rel[k])} | " +
                       (fmt(cos[k]) if k in cos else "–") + " | " + (fmt(chg[k]) if k in chg else "–") + " |")
        # per-token heterogeneity of the change (selected blocks): fraction of tokens whose residual changed < 20%
        TB = [r for r in B if "tok_frac" in r]
        if TB:
            f2 = _by_prompt(TB, lambda r: (seg(r), r["step"], r["block"]), lambda r: r["tok_frac"]["0.2"])
            med = _by_prompt(TB, lambda r: (seg(r), r["step"], r["block"]), lambda r: r["tok_q"][2])
            blks = sorted({k[2] for k in f2})
            out.append("\nPer-token change (blocks %s): fraction of tokens with relative change < 0.2 | median change\n" % blks)
            for st in sorted({(a, b) for a, b, _ in f2}):
                out.append(f"seg {st[0]} step {st[1]:>2}: " + "  ".join(
                    f"b{b}:{f2[(st[0], st[1], b)][0]:.2f}|{med[(st[0], st[1], b)][0]:.2f}" for b in blks if (st[0], st[1], b) in f2))
        # per block: cosine to the previous probed step, per step (rows) x block (cols)
        cb = _by_prompt(B, lambda r: (seg(r), r["step"], r["block"]), lambda r: r.get("cos_prev"))
        steps = sorted({(a, b) for a, b, _ in cb})
        nblk = 1 + max(r["block"] for r in B)
        out.append("\nPer-block cosine to previous probed step (blocks 0..%d):\n" % (nblk - 1))
        for st in steps:
            vals = [cb.get((st[0], st[1], i), (float("nan"),))[0] for i in range(nblk)]
            out.append(f"seg {st[0]} step {st[1]:>2}: " + " ".join(f"{v:.2f}" for v in vals))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--per-seg", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    txt = "\n".join(report(p, args.per_seg) for p in args.probes)
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
