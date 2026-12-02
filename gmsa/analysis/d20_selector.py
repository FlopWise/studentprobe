"""D20 scorer (registered in reports/phase4_prereg.md). Thresholds are copied from the registration and must not be edited.
Kind d20, generated on 4090s, paired by (prompt, seed), cluster bootstrap over prompts as gmsa/analysis/d17_gap.py. Missing inputs are "pending".
Speeds are not timed: the oracles cannot run in practice and our SAP port has no fast kernel, so each gets the speed of an ideal kernel on the H100 NVL's
latency probe (attention time proportional to density, selection and k-means free), which favours them. One call fewer gets its measured share.
  python -m gmsa.analysis.d20_selector [--choose] [--out runs/summaries/d20_selector.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, P, QUAL, VB, f3, f4, lat, own, paired, run, verdict

MODELS = ("anyflow", "rcm")
TP = (0.5, 0.6, 0.7, 0.8, 0.9)
ROWS = ("grid_drop", "pooled", "oracle_block", "oracle_token", "sap", "sap_tuned")
COLS = QUAL + VB


def rows_of(path):
    p = os.path.join(path, "samples.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def pair_frac(path):
    fr = [r["method"]["sparse_pair_frac"] for r in rows_of(path) if r.get("method", {}).get("sparse_pair_frac") is not None]
    return float(np.mean(fr)) if fr else None


def choose(m):
    v = {p: pair_frac(os.path.join(P, m, "d20t", f"sap_p{p}")) for p in TP}
    return None if any(x is None for x in v.values()) else (min(TP, key=lambda p: (abs(v[p] - 0.2), p)), v)


def ideal(m, d):
    s = lat(m)["share"]
    a = s["attn_self"] / s["dit"]
    return 1 / (1 - s["dit"] + s["dit"] * (1 + 3 * (1 - a * (1 - d))) / 4)


def one_fewer(m):
    return 1 / (1 - lat(m)["share"]["dit"] / 4)


def score(m, L):
    L += [f"## {m}", ""]
    ch = choose(m)
    if ch:
        L.append(f"- tuning, realised pair density by p: " + ", ".join(f"{p}: {v:.3f}" for p, v in ch[1].items()) + f"; chosen p = {ch[0]}")
    R = {r: run(m, "d20", r, _need(r)) for r in ROWS}
    B = run(m, "d20", "base", N_HELD)
    L += ["", "| run | n | density | speed× | LPIPS→own | " + " | ".join(f"Δ{k}" for k in COLS) + " |", "|---|---|---|---|---|" + "---|" * len(COLS)]
    dens = {"pooled": 0.2, "oracle_block": 0.2, "oracle_token": 0.2}
    for r in ("sap", "sap_tuned"):
        dens[r] = pair_frac(os.path.join(P, m, "d20", r))
    for r in ROWS:
        if not R[r] or not B:
            L.append(f"| {r} | pending |")
            continue
        sp = one_fewer(m) if r == "grid_drop" else (ideal(m, dens[r]) if dens.get(r) is not None else None)
        L.append(f"| {r} | {len(R[r])} | {'' if dens.get(r) is None else format(dens[r], '.3f')} | {'' if sp is None else format(sp, '.3f')} | {f3(own(R[r]))} | " +
                 " | ".join((f4 if k in VB else f3)(paired(R[r], B, k)) for k in COLS) + " |")
    G, Pl, Ob, Ot, S, St = (R[r] for r in ROWS)
    d = paired(Ob, G, "base_lpips") if Ob and G else None
    L.append(f"- D20a (oracle block − one call fewer, CI > 0): {f3(d)} → " + (verdict(d[1] > 0) if d else "pending"))
    d = paired(Ot, G, "base_lpips") if Ot and G else None
    L.append(f"- D20b (oracle token − one call fewer, CI < 0): {f3(d)} → " + (verdict(d[2] < 0) if d else "pending"))
    d = paired(Pl, Ob, "base_lpips") if Pl and Ob else None
    L.append(f"- D20c (pooled − oracle block, CI > 0): {f3(d)} → " + (verdict(d[1] > 0) if d else "pending"))
    for tag, X in (("sap, p = 0.9", S), ("sap, tuned", St)):
        d1 = paired(X, G, "base_lpips") if X and G else None
        d2 = paired(X, Pl, "base_lpips") if X and Pl else None
        L.append(f"- D20d ({tag} − one call fewer, CI > 0): {f3(d1)} → " + (verdict(d1[1] > 0) if d1 else "pending") + f"; reported, − pooled: {f3(d2)}")
    L.append("")


def _need(r):
    return N_ORACLE if r == "oracle_token" else N_HELD


N_ORACLE = N_HELD


def main():
    global N_ORACLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--oracle-n", type=int, default=N_HELD, help="videos of the token oracle, fixed in stage V by the registered rule")
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d20_selector.md"))
    args = ap.parse_args()
    N_ORACLE = args.oracle_n
    if args.choose:
        for m in MODELS:
            c = choose(m)
            if c:
                print(m, c[0])
        return
    L = ["# D20: what a better selector could reach", "", "Generation on 4090s, density 0.2 and first call dense unless stated. Speed: ideal kernel on the H100 NVL probe, selection free.", ""]
    for m in MODELS:
        score(m, L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
