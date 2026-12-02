"""Score the registered D3 diagnostic (reports/phase4_prereg.md, section D3): which cheap signal ranks the cost of
skipping step k on a student?

  python -m gmsa.analysis.d3_diag [--out runs/summaries/d3_diag.md]

Thresholds are copied from the registration and must not be edited. Missing inputs are reported as "pending".
"""
import argparse, itertools, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.p4_predictions import block_cos, jload

P = "runs/p2"
MODELS = {   # model: (positions, {k: reuse run}, probe with output stats, min samples)
    "anyflow": ((1, 2, 3), {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"}, "anyflow_d3", 33),
    "rcm": ((1, 2, 3), {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"}, "rcm_d3", 33),
    "klein": ((1, 2, 3), {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"}, "klein_d3", 64),
    "ltx": (tuple(range(1, 7)), {k: f"reuse_s{k}" for k in range(1, 7)}, "ltx_d2", 33),
}
SIGNALS = ("S1 1−block cos", "S2 first-block change", "S3 1−v_cos", "S4 h_k")


def lp(model, run, n):
    p = os.path.join(P, model, "q", run, "metrics.jsonl")
    if not os.path.exists(p):
        return None
    v = [r["base_lpips"] for r in map(json.loads, open(p)) if "base_lpips" in r]
    return float(np.mean(v)) if len(v) >= n else None


def first_block_change(probe):
    acc = defaultdict(list)
    for r in probe["blocks"]:
        if r.get("block") == 0 and r.get("seg", 0) == 0 and r.get("rel_change") is not None:
            acc[r["step"]].append(r["rel_change"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def v_cos(probe):
    acc = defaultdict(list)
    for r in probe.get("out", []):
        if r.get("seg", 0) == 0 and "v_cos" in r:
            acc[r["step"]].append(r["v_cos"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def concordance(sig, cost, ks):
    c = n = 0
    for i, j in itertools.combinations(ks, 2):
        n += 1
        c += (sig[i] - sig[j]) * (cost[i] - cost[j]) > 0
    return c, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["# D3 — which cheap signal ranks the skip cost on a student? (registered diagnostic)", ""]
    tot = {s: {"d3": [0, 0], "ltx": [0, 0]} for s in SIGNALS}
    pending = False
    for m, (ks, runs, pname, n) in MODELS.items():
        cost = {k: lp(m, runs[k], n) for k in ks}
        old, new = jload(f"{P}/probes/{m}.json"), jload(f"{P}/probes/{pname}.json")
        bc = block_cos(old) if old else {}
        fb = first_block_change(old) if old else {}
        vc = v_cos(new) if new else {}
        h = {k: lp(m, f"perturbout_k{k}_r0.1", n) for k in ks}
        sig = {SIGNALS[0]: {k: 1 - bc[k] for k in ks if k in bc}, SIGNALS[1]: {k: fb[k] for k in ks if k in fb},
               SIGNALS[2]: {k: 1 - vc[k] for k in ks if k in vc}, SIGNALS[3]: {k: h[k] for k in ks if h[k] is not None}}
        f = lambda x: "–" if x is None else f"{x:.3f}"
        L += [f"## {m}", "| k | skip cost | " + " | ".join(SIGNALS) + " |", "|---" * (2 + len(SIGNALS)) + "|"]
        for k in ks:
            L.append(f"| {k} | {f(cost[k])} | " + " | ".join(f(sig[s].get(k)) for s in SIGNALS) + " |")
        cells = []
        for s in SIGNALS:
            if any(cost[k] is None for k in ks) or len(sig[s]) < len(ks):
                cells.append(f"{s}: pending")
                pending = True
                continue
            c, nn = concordance(sig[s], cost, ks)
            grp = "ltx" if m == "ltx" else "d3"
            tot[s][grp][0] += c
            tot[s][grp][1] += nn
            cells.append(f"{s}: {c}/{nn}")
        L += ["", "concordant pairs — " + "; ".join(cells), ""]
    L += ["## Verdicts (ranks: ≥ 8/9 on the 4-step students, ≥ 13/15 on LTX; student-general = both)",
          "| signal | 4-step students | LTX | verdict |", "|---|---|---|---|"]
    for s in SIGNALS:
        d, l = tot[s]["d3"], tot[s]["ltx"]
        if pending and (d[1] < 9 or l[1] < 15):
            L.append(f"| {s} | {d[0]}/{d[1]} | {l[0]}/{l[1]} | pending |")
            continue
        rd, rl = d[0] >= 8, l[0] >= 13
        L.append(f"| {s} | {d[0]}/{d[1]} ({'ranks' if rd else 'no'}) | {l[0]}/{l[1]} ({'ranks' if rl else 'no'}) | "
                 f"{'**student-general**' if rd and rl else 'not general'} |")
    txt = "\n".join(L)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
