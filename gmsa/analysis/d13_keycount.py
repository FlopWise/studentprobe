"""D13 scorer (registered in reports/phase4_prereg.md): attention concentration controlled for the number of keys.

Inputs: runs/p2/probes/d13/<model>.json (B200, 4 tuning prompts, seed 0) for wan, anyflow, anyflow_far, self_forcing,
ltx, ltx_dev. Per (chunk, call): mean over prompts of the mean over sampled queries, probed layers and heads of
cov@0.1 (fraction of keys), covk@256 / covk@1024 (fixed number of keys) and 1 - H / ln L. Thresholds are copied from
the registration and must not be edited. Missing inputs are "pending".
  python -m gmsa.analysis.d13_keycount [--dir runs/p2/probes/d13] [--out runs/summaries/d13_keycount.md]"""
import argparse, json, math, os
from collections import defaultdict

import numpy as np

MODELS = ["wan", "anyflow", "anyflow_far", "self_forcing", "ltx", "ltx_dev"]
KEYS = ["cov@0.1", "covk@256", "covk@1024", "nconc"]
TH = 0.02                                   # D13a, D13b: both Δcov@0.1 and Δcovk@256 ≥ +0.02
A800 = {"FAR first chunk, t=1000": 0.73, "FAR last chunk, t=1000": 0.89}   # paper §5 (A800)
A800_RANGE = {"self_forcing": (0.83, 0.89), "anyflow": (0.83, 0.91), "ltx": (0.71, 0.76)}


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def table(probe, model):
    """{(seg, step): {metric: mean over prompts}, plus 't' and 'L'}; AR prefill / Self-Forcing t=0 rows excluded."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    meta = defaultdict(lambda: defaultdict(list))
    for r in probe["attn"]:
        if "covk@256" not in r or r.get("t", 1) == 0 or (model == "self_forcing" and r["step"] > 3):
            continue
        k = (r.get("seg", 0), r["step"])
        h = np.asarray(r["entropy"], dtype=float)
        vals = {"cov@0.1": np.mean(r["cov@0.1"]), "covk@256": np.mean(r["covk@256"]),
                "covk@1024": np.mean(r["covk@1024"]), "nconc": float(np.mean(1 - h / math.log(r["L"])))}
        for m, v in vals.items():
            acc[k][m][r["pid"]].append(v)
        meta[k]["t"].append(r["t"])
        meta[k]["L"].append(r["L"])
    out = {}
    for k, per in acc.items():
        out[k] = {m: float(np.mean([np.mean(v) for v in d.values()])) for m, d in per.items()}
        out[k]["t"] = float(np.mean(meta[k]["t"]))
        out[k]["L"] = int(np.mean(meta[k]["L"]))
        out[k]["n_prompts"] = len(per["cov@0.1"])
    return out


def fmt(d):
    return " | ".join(f"{d[m]:.3f}" for m in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("runs", "p2", "probes", "d13"))
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d13_keycount.md"))
    args = ap.parse_args()
    T = {}
    for m in MODELS:
        p = jload(os.path.join(args.dir, f"{m}.json"))
        if p:
            T[m] = table(p, m)
    L = [f"# D13: attention concentration controlled for the number of keys ({args.dir})", ""]

    L += ["## Per chunk and call", "| model | chunk | call | t | keys L | prompts | cov@0.1 | covk@256 | covk@1024 | "
          "1 − H/ln L |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, tab in T.items():
        for (seg, step), d in sorted(tab.items()):
            L.append(f"| {m} | {seg} | {step} | {d['t']:.1f} | {d['L']} | {d['n_prompts']} | {fmt(d)} |")

    L += ["", "## Validity: cov@0.1 on this GPU vs the A800 values in the paper"]
    far = T.get("anyflow_far")
    if far:
        segs = sorted({s for s, _ in far})
        for name, seg in (("FAR first chunk, t=1000", segs[0]), ("FAR last chunk, t=1000", segs[-1])):
            v = far.get((seg, 0), {}).get("cov@0.1")
            if v is not None:
                L.append(f"- {name}: {v:.3f} (A800 {A800[name]:.2f}; diff {v - A800[name]:+.3f})")
    for m, (lo, hi) in A800_RANGE.items():
        if m in T:
            rows = [d["cov@0.1"] for (s, k), d in T[m].items() if m != "self_forcing" or s >= 1]
            L.append(f"- {m}{' (context chunks)' if m == 'self_forcing' else ''}: {min(rows):.3f}–{max(rows):.3f} "
                     f"(A800 {lo:.2f}–{hi:.2f})")

    L += ["", "## D13a context, length-controlled: last chunk − first chunk at the first call (t = 1000)"]
    for m in ("anyflow_far", "self_forcing"):
        tab = T.get(m)
        if not tab:
            L.append(f"- {m}: pending")
            continue
        segs = sorted({s for s, _ in tab})
        a, b = tab.get((segs[0], 0)), tab.get((segs[-1], 0))
        if not a or not b:
            L.append(f"- {m}: pending (first call missing)")
            continue
        d = {k: b[k] - a[k] for k in KEYS}
        ok = d["cov@0.1"] >= TH and d["covk@256"] >= TH
        L.append(f"- {m} (chunks {segs[0]} → {segs[-1]}, keys {a['L']} → {b['L']}): Δcov@0.1 {d['cov@0.1']:+.3f}, "
                 f"Δcovk@256 {d['covk@256']:+.3f}, Δcovk@1024 {d['covk@1024']:+.3f}, Δ(1 − H/ln L) {d['nconc']:+.3f} "
                 f"→ **{'holds' if ok else 'fails'}** (both of the first two ≥ +{TH})")

    L += ["", "## D13b family, length-controlled: AnyFlow − LTX distilled, means over all calls"]
    if "anyflow" in T and "ltx" in T:
        mean = {m: {k: float(np.mean([d[k] for d in T[m].values()])) for k in KEYS + ["L"]} for m in ("anyflow", "ltx")}
        d = {k: mean["anyflow"][k] - mean["ltx"][k] for k in KEYS}
        ok = d["cov@0.1"] >= TH and d["covk@256"] >= TH
        L.append(f"- AnyFlow (keys {mean['anyflow']['L']:.0f}): {fmt(mean['anyflow'])}; LTX distilled (keys "
                 f"{mean['ltx']['L']:.0f}): {fmt(mean['ltx'])}")
        L.append(f"- Δcov@0.1 {d['cov@0.1']:+.3f}, Δcovk@256 {d['covk@256']:+.3f}, Δcovk@1024 {d['covk@1024']:+.3f}, "
                 f"Δ(1 − H/ln L) {d['nconc']:+.3f} → **{'holds' if ok else 'fails'}** (both of the first two ≥ +{TH})")
    else:
        L.append("- D13b: pending")

    L += ["", "Descriptive (no threshold): Self-Forcing context chunks vs the Wan teacher, and LTX dev, are in the "
          "per-call table above."]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
