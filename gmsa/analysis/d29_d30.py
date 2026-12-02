"""D29 and D30 scorer (registered in reports/phase4_prereg.md; committed before stage H was scored). Thresholds are
copied from the registration and must not be edited. Paired by (prompt, seed), cluster bootstrap over prompts, 2000
resamples, seed 0. Missing inputs are "pending". All runs on B200.
D29: released decoders on the same latents (runs/p2/<m>/d29h/<decoder>, timing runs/p2/<m>/speed29/).
D30: Rectified SpaAttn port vs one call fewer (runs/p2/<m>/d30h/<run>); speed of an ideal kernel on the B200 probe.
  python -m gmsa.analysis.d29_d30     (cwd: the dir that holds runs/p2)
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, P, QUAL, VB, f3, f4, jload, own, paired, verdict
from gmsa.analysis.summarize import load

D29_MODELS = ("anyflow", "rcm", "rcm14", "wan22_4s")
DECODERS = ("seq", "tae", "tae_v2", "taew", "lightvae")
D30_MODELS = ("anyflow", "rcm")
D30_RUNS = ("base", "grid_drop", "pooled", "R", "R1", "R1eq")
COLS = QUAL + VB


def rows(path, n=N_HELD):
    _, R = load(path)
    p = os.path.join(path, "vbench.jsonl")
    if os.path.exists(p):
        for line in open(p):
            x = json.loads(line)
            if (x["pid"], x["seed"]) in R:
                R[(x["pid"], x["seed"])].update({k: x[k] for k in VB if k in x})
    return R if len(R) >= n else None


def spd(path, key):
    d = jload(os.path.join(path, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    return s[key]["mean"] if isinstance(s.get(key), dict) else None


def med(R, key):
    v = [x[key] for x in R.values() if key in x]
    return float(np.median(v)) if v else None


def d29(L):
    L += ["## D29: released decoders on the same latents (B200)", ""]
    a_ok, b_ok, c_ok, d_ok = 0, [], [], []
    for m in D29_MODELS:
        H = {d: rows(os.path.join(P, m, "d29h", d)) for d in DECODERS}
        T = os.path.join(P, m, "speed29")
        dec = {d: spd(os.path.join(T, f"dec_{d}"), "vae") for d in DECODERS}
        base, rec = spd(os.path.join(T, "base"), "e2e"), spd(os.path.join(T, "recipe"), "e2e")
        L += [f"### {m}", "", "| decoder | median LPIPS to seq | decode s | pred. recipe × | " + " | ".join(f"Δ{k} vs tae" for k in COLS) + " |",
              "|---|---|---|---|" + "---|" * len(COLS)]
        for d in DECODERS:
            if not H[d]:
                L.append(f"| {d} | pending |")
                continue
            pred = base / (rec - dec["tae"] + dec[d]) if base and rec and dec["tae"] and dec[d] else None
            L.append(f"| {d} | {'–' if d == 'seq' else format(med(H[d], 'seq_lpips'), '.4f')} | "
                     f"{'–' if dec[d] is None else format(dec[d], '.3f')} | {'–' if pred is None else format(pred, '.2f')} | "
                     + " | ".join((f4 if k in VB else f3)(paired(H[d], H["tae"], k)) if d != "tae" and H["tae"] else "–" for k in COLS) + " |")
        if H["lightvae"] and H["tae"]:
            n = sum(1 for k in ("aesthetic", "dino_consistency", "clip_t")
                    if (lambda x: x is not None and x[1] > 0)(paired(H["lightvae"], H["tae"], k)))
            a_ok += n >= 2
            b_ok.append(med(H["lightvae"], "seq_lpips") < med(H["tae"], "seq_lpips"))
            L.append(f"- lightvae − tae: {n} of aesthetic/DINO/CLIP with CI above 0")
        if m in ("anyflow", "rcm"):
            c_ok.append(bool(dec["lightvae"] and dec["seq"] and dec["lightvae"] <= 0.5 * dec["seq"]))
            pl = base / (rec - dec["tae"] + dec["lightvae"]) if base and rec and dec["tae"] and dec["lightvae"] else None
            d_ok.append(bool(pl and pl >= 2.5))
            L.append(f"- base {base}, recipe {rec}; predicted recipe with lightvae {pl}")
        L.append("")
    if len(b_ok) == len(D29_MODELS):
        L += [f"- D29a (lightvae − tae: ≥ 2 of aesthetic/DINO/CLIP above 0 on ≥ 2 of 4): {a_ok}/4 → {verdict(a_ok >= 2)}",
              f"- D29b (median LPIPS to seq: lightvae < tae on all four): {verdict(all(b_ok))}"]
    if len(c_ok) == 2:
        L += [f"- D29c (lightvae decode ≤ 0.5 × seq on AnyFlow and rCM): {verdict(all(c_ok))}",
              f"- D29d (predicted recipe with lightvae ≥ 2.5× on AnyFlow and rCM): {verdict(all(d_ok))}"]
    L.append("")


def lat(m):
    return jload(os.path.join(P, "latency_b200", f"{m}.json"))


def ideal(m, rho):
    s = lat(m)["share"]
    a = s["attn_self"] / s["dit"]
    return 1 / (1 - s["dit"] + s["dit"] * (1 - a * (1 - rho)))


def one_fewer(m):
    return 1 / (1 - lat(m)["share"]["dit"] / 4)


def frac(path):
    p = os.path.join(path, "samples.jsonl")
    v = [json.loads(l)["method"]["key_block_frac"] for l in open(p)] if os.path.exists(p) else []
    return float(np.mean(v)) if v else None


def d30(L):
    L += ["## D30: Rectified SpaAttn (our port) vs one call fewer (B200, ideal kernel)", ""]
    a_ok, b_res = [], []
    for m in D30_MODELS:
        H = {r: rows(os.path.join(P, m, "d30h", r)) for r in D30_RUNS}
        if not all(H.values()):
            L.append(f"- {m}: pending ({', '.join(r for r, v in H.items() if not v)})")
            continue
        fr = {r: frac(os.path.join(P, m, "d30h", r)) for r in ("pooled", "R", "R1", "R1eq")}
        sp = {r: ideal(m, fr[r]) for r in fr if fr[r] is not None}
        sp["grid_drop"] = one_fewer(m)
        L += [f"### {m}", "", "| run | key-block fraction | speed (ideal) | LPIPS→own | " + " | ".join(f"Δ{k}" for k in COLS) + " |",
              "|---|---|---|---|" + "---|" * len(COLS)]
        for r in D30_RUNS[1:]:
            L.append(f"| {r} | {'–' if fr.get(r) is None else format(fr[r], '.3f')} | {sp.get(r, 0):.3f}× | {f3(own(H[r]))} | "
                     + " | ".join((f4 if k in VB else f3)(paired(H[r], H["base"], k)) for k in COLS) + " |")
        da = paired(H["R1"], H["pooled"], "base_lpips")
        eq_r = "R1eq" if sp.get("R1eq", 0) >= 0.98 * sp["grid_drop"] else "R1"      # amendment: R1-eq where at equal latency
        db = paired(H[eq_r], H["grid_drop"], "base_lpips")
        a_ok.append(bool(da and da[2] < 0))
        eq = sp.get(eq_r, 0) >= 0.98 * sp["grid_drop"]
        b_res.append((eq, bool(db and db[1] > 0)))
        L += ["", f"- R1 − pooled LPIPS→own {f3(da)}; {eq_r} − grid_drop {f3(db)}; R1 − grid_drop {f3(paired(H['R1'], H['grid_drop'], 'base_lpips'))}; "
              f"R1eq − pooled {f3(paired(H['R1eq'], H['pooled'], 'base_lpips'))}",
              f"- {eq_r} at equal latency (ideal speed ≥ 0.98 × one call fewer's): {'yes' if eq else 'no'}", ""]
    if len(a_ok) == 2:
        L.append(f"- D30a (R1 − pooled LPIPS→own CI below 0 on both): {verdict(all(a_ok))}")
        if all(e for e, _ in b_res):
            L.append(f"- D30b (R1-eq, or R1, − grid_drop LPIPS→own CI above 0 on both): {verdict(all(b for _, b in b_res))}")
        else:
            L.append("- D30b: not at equal latency on " + ", ".join(m for m, (e, _) in zip(D30_MODELS, b_res) if not e) + " (reported, not scored)")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d29_d30.md"))
    args = ap.parse_args()
    L = ["# D29, D30", ""]
    d29(L)
    d30(L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
