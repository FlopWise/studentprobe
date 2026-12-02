"""D19 scorer (registered in reports/phase4_prereg.md). Thresholds are copied from the registration and must not be edited.
Statistics as gmsa/analysis/d17_gap.py: paired by (prompt, seed), cluster bootstrap over prompts. Kind d19, generated and timed on one PRO6000 BW type. Missing inputs are "pending".
  python -m gmsa.analysis.d19_recipe [--out runs/summaries/d19_recipe.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, os

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, P, QUAL, VB, f3, f4, jload, own, paired, run, verdict

MODELS = ("wan22_4s", "anyflow", "rcm", "rcm14")
KIND = "d19"
FLOOR = {"wan22_4s": 2.5, "anyflow": 2.5, "rcm": 2.5, "rcm14": 2.0}
FIVE = ("aesthetic", "dino_consistency") + VB
COLS = QUAL + VB


def speed(m, r):
    d = jload(os.path.join(P, m, "speed19", r, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    out = {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}
    out.update(e2e_std=s["e2e"]["std"], peak=s.get("peak_mem_gb"))
    return out


def rows(m):
    if m == "wan22_4s":
        return ["recipe", "recipe_int8", "fis3_stack", "grid2", "tae"]
    return ["recipe", "grid2"] + ([] if m == "rcm14" else ["tae"])


def x(b, s):
    return b["e2e"] / s["e2e"] if b and s else None


def score(m, L):
    L += [f"## {m}", ""]
    B, b = run(m, KIND, "base", N_HELD), speed(m, "base")
    L += ["| held-out run | n | speed× | peak GB | LPIPS→own | " + " | ".join(f"Δ{k}" for k in COLS) + " |", "|---|---|---|---|---|" + "---|" * len(COLS)]
    for r in rows(m):
        R, s = run(m, KIND, r, N_HELD), speed(m, r)
        sp = f"{x(b, s):.3f}" if x(b, s) else ""
        pk = f"{s['peak']:.1f}" if s and s.get("peak") else ""
        if R and B:
            L.append(f"| {r} | {len(R)} | {sp} | {pk} | {f3(own(R))} | " + " | ".join((f4 if k in VB else f3)(paired(R, B, k)) for k in COLS) + " |")
        else:
            L.append(f"| {r} | pending | {sp} | {pk} |")
    if b:
        L.append(f"- base: e2e {b['e2e']:.3f} s, DiT {b['dit']:.3f} s, VAE {b['vae']:.3f} s, peak {b['peak']:.1f} GB")
    if B:
        L.append("- base levels: " + ", ".join(f"{k} {np.mean([v[k] for v in B.values()]):.3f}" for k in COLS if k in next(iter(B.values()))))
    chk = speed(m, "base_recheck")
    if b and chk:
        L.append(f"- base re-timing: {chk['e2e']:.3f} s vs {b['e2e']:.3f} s, {abs(chk['e2e'] / b['e2e'] - 1):.1%} apart")
    c, t, r = speed(m, "compiled"), speed(m, "tae"), speed(m, "recipe")
    if b and c and t and r:
        pr = b["e2e"] / (b["text"] + b["other"] + t["vae"] + b["dit"] * 2 / 4 / (b["dit"] / c["dit"]))
        me = x(b, r)
        L.append(f"- D19a (recipe within 15%): predicted {pr:.3f}×, measured {me:.3f}×, error {abs(pr - me) / me:.1%} → {verdict(abs(pr - me) / me <= 0.15)}; within 5%: {abs(pr - me) / me <= 0.05}")
    else:
        L.append("- D19a: pending")
    if b and r:
        L.append(f"- D19b (recipe ≥ {FLOOR[m]}× e2e): {x(b, r):.3f}× → {verdict(x(b, r) >= FLOOR[m])}")
    else:
        L.append("- D19b: pending")
    A, G = run(m, KIND, "recipe", N_HELD), run(m, KIND, "grid2", N_HELD)
    if A and G:
        oa, og = own(A)[0], own(G)[0]
        L.append(f"- D19c (recipe's LPIPS→own within 15% of the two-call grid's): {oa:.3f} vs {og:.3f}, {abs(oa - og) / og:.1%} → {verdict(abs(oa - og) / og <= 0.15)}")
        d = {k: paired(A, G, k) for k in FIVE}
        if all(d.values()):
            bad = [k for k in FIVE if d[k][2] < 0]
            tail = "reported without a threshold" if m == "rcm" else verdict(len(bad) <= 1)
            L.append(f"- D19d (recipe − two-call grid: at most one of five below 0): {bad} → {tail}")
            for k in FIVE:
                L.append(f"  - {k}: {(f4 if k in VB else f3)(d[k])}")
        else:
            L.append("- D19d: pending VBench")
    else:
        L += ["- D19c: pending", "- D19d: pending"]
    if m == "wan22_4s":
        F = run(m, KIND, "fis3_stack", N_HELD)
        sf = speed(m, "fis3_stack")
        e = paired(F, A, "base_lpips") if F and A else None
        spd = f"; speeds fis3_stack {x(b, sf):.3f}×, recipe {x(b, r):.3f}×, differ {abs(sf['e2e'] / r['e2e'] - 1):.1%}" if b and sf and r else "; speeds pending"
        L.append(f"- D19e (fis3_stack − recipe, LPIPS→own CI > 0): {f3(e)}{spd} → " + (verdict(e[1] > 0) if e else "pending"))
    O = run(m, KIND, "recipe_int8", N_HELD) if m == "wan22_4s" else None
    if O and A:
        L.append(f"- recipe − recipe_int8 (reported): LPIPS→own {f3(paired(A, O, 'base_lpips'))}; aesthetic {f3(paired(A, O, 'aesthetic'))}; DINO {f3(paired(A, O, 'dino_consistency'))}; motion {f3(paired(A, O, 'motion'))}")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d19_recipe.md"))
    args = ap.parse_args()
    L = ["# D19: two calls on the grid, the tiny decoder, compile", "", "Generation and timing on one PRO6000 BW type. fis = our reimplementation of FIS-DiT, residual reading. rcm14 is the only model on which nothing of this kind was seen.", ""]
    for m in MODELS:
        score(m, L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
