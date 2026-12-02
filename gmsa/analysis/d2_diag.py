"""Score the registered D2 diagnostic of the P3 result (reports/phase4_prereg.md, section D2) on the LTX student.

  python -m gmsa.analysis.d2_diag [--out runs/summaries/d2_diag.md]

Thresholds are copied from the registration and must not be edited. Missing inputs are reported as "pending".
Skip cost of step k = mean LPIPS→own of reuse_s{k} and drop_s{k} (E1 runs).
"""
import argparse, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.p4_predictions import block_cos, jload

P = "runs/p2"
K = range(1, 7)
EPS = ("0.03", "0.003")


def lp(model, run, key="base_lpips"):
    p = os.path.join(P, model, "q", run, "metrics.jsonl")
    if not os.path.exists(p):
        return None
    v = [r[key] for r in map(json.loads, open(p)) if key in r]
    return float(np.mean(v)) if len(v) >= 33 else None


def out_stats(probe):
    """per step: mean over prompts of v_cos, dv_rel and the local reuse error e_k = |Δσ_k|·||v_k − v_{k−1}|| / ||x_k||."""
    sig = probe["sigmas"]
    acc = defaultdict(lambda: defaultdict(list))
    for r in probe["out"]:
        k = r["step"]
        if r.get("seg", 0) != 0 or "dv_norm" not in r:
            continue
        acc[k]["v_cos"].append(r["v_cos"])
        acc[k]["dv_rel"].append(r["dv_rel"])
        acc[k]["e"].append(abs(sig[k] - sig[k + 1]) * r["dv_norm"] / r["x_norm"])
    return {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in acc.items()}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["# D2 — why are late skips cheap on the LTX student? (registered diagnostic)", ""]
    cost = {k: (lp("ltx", f"reuse_s{k}"), lp("ltx", f"drop_s{k}")) for k in K}
    cost = {k: None if None in v else float(np.mean(v)) for k, v in cost.items()}
    bc = block_cos(jload(f"{P}/probes/ltx.json"))
    pr = jload(f"{P}/probes/ltx_d2.json")
    os_ = out_stats(pr) if pr else {}
    g = {e: {k: lp("ltx", f"perturb_k{k}_e{e}") for k in K} for e in EPS}
    L += ["| k | Δσ_k | skip cost | block cos | v_cos | dv_rel | e_k | g_k(0.03) | g_k(0.003) |",
          "|---|---|---|---|---|---|---|---|---|"]
    sig = pr["sigmas"] if pr else None
    f = lambda x, d=3: "–" if x is None else f"{x:.{d}f}"
    for k in K:
        o = os_.get(k, {})
        L.append(f"| {k} | {f(None if sig is None else sig[k] - sig[k + 1], 4)} | {f(cost[k])} | {f(bc.get(k))} | "
                 f"{f(o.get('v_cos'))} | {f(o.get('dv_rel'))} | {f(o.get('e'), 4)} | {f(g['0.03'][k])} | "
                 f"{f(g['0.003'][k])} |")
    L.append("")
    # ---- H-dec
    nd = {r: lp("ltx_nd", r) for r in ("drop_s1", "drop_s3", "drop_s5", "drop_s6", "compiled")}
    L.append("## H-dec (plain decode): LPIPS→own " + ", ".join(f"{r} {f(v)}" for r, v in nd.items()))
    if nd["drop_s1"] and nd["drop_s6"] is not None:
        ratio = nd["drop_s6"] / nd["drop_s1"]
        verdict = "supported" if ratio >= 0.10 else ("rejected" if ratio <= 0.05 else "inconclusive")
        L.append(f"drop_s6 / drop_s1 = {ratio:.3f} (as released {cost[6] / cost[1]:.3f}) → **H-dec {verdict}**")
    else:
        L.append("pending")
    # ---- H-amp
    L.append("")
    if all(g[e][1] and g[e][6] for e in EPS):
        r = {e: g[e][1] / g[e][6] for e in EPS}
        L.append("## H-amp: g_1 / g_6 = " + ", ".join(f"{r[e]:.1f} (eps {e})" for e in EPS)
                 + f" → **H-amp {'supported' if all(v >= 5 for v in r.values()) else 'not supported'}**")
    else:
        L.append("## H-amp: pending")
    # ---- H-local
    if os_.get(1) and os_.get(6):
        r = os_[1]["e"] / os_[6]["e"]
        L.append(f"## H-local: e_1 / e_6 = {r:.3f} → **H-local {'supported' if r >= 5 else 'not supported'}**")
    else:
        L.append("## H-local: pending")
    # ---- predictors
    L += ["", "## Predictor (Spearman ρ with skip cost over k = 1–6; predicts if ρ ≥ 0.9)", "| candidate | ρ | verdict |",
          "|---|---|---|"]
    if all(cost[k] is not None for k in K):
        c = [cost[k] for k in K]
        cands = {"1 − block cos": [1 - bc[k] for k in K] if all(k in bc for k in K) else None,
                 "1 − v_cos": [1 - os_[k]["v_cos"] for k in K] if all(k in os_ for k in K) else None,
                 "e_k": [os_[k]["e"] for k in K] if all(k in os_ for k in K) else None,
                 "g_k(0.03)": [g["0.03"][k] for k in K] if all(g["0.03"][k] is not None for k in K) else None}
        cands["e_k · g_k(0.03) / 0.03"] = (None if cands["e_k"] is None or cands["g_k(0.03)"] is None else
                                           [e * gg / 0.03 for e, gg in zip(cands["e_k"], cands["g_k(0.03)"])])
        for n, v in cands.items():
            if v is None:
                L.append(f"| {n} | pending | |")
                continue
            rho = spearman(v, c)
            L.append(f"| {n} | {rho:+.3f} | {'predicts' if rho >= 0.9 else 'no'} |")
    else:
        L.append("| – | pending | |")
    txt = "\n".join(L)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
