"""D27 scorer (registered in reports/phase4_prereg.md, committed before stage T). Thresholds and margins are copied from
the registration and must not be edited. Paired by (prompt, seed), cluster bootstrap over prompts, 2000 resamples,
seed 0. Missing inputs are "pending".
Stage T: per model, among par settings with median LPIPS(par, seq) <= 0.005 over the 8 tuning prompts, the one with the
shortest decode-only time; written to runs/summaries/d27_choice.json.
Stage H: D27a exactness and non-inferiority to seq; D27b decode speed and Amdahl; D27c par vs tae; D27c-2 end to end vs
the release; D27d decode speed on a B200.
  python -m gmsa.analysis.d27_pardecode [--stage t|h]     (cwd: the dir that holds runs/p2)
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, N_TUNE, P, QUAL, VB, f3, f4, jload, paired, verdict
from gmsa.analysis.d24_d26 import MARGIN, NI_KEYS
from gmsa.analysis.summarize import load

STUDENTS = ("anyflow", "rcm", "rcm14", "wan22_4s")
GRID = [(s, w) for s in (2, 4, 8) for w in (1, 2, 4)]
T_LPIPS, H_LPIPS, DEC_X, AMDAHL, E2E_X = 0.005, 0.01, 1.5, 0.05, 2.0
COLS = QUAL + VB


def rows(path, n):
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


def med_lpips(R):
    v = [x["seq_lpips"] for x in R.values() if "seq_lpips" in x]
    return float(np.median(v)) if v else None


def stage_t(L):
    L += ["## Stage T: choice of (segments, warm-up)", "", f"Qualifies: median LPIPS(par, seq) ≤ {T_LPIPS} over 8 tuning prompts.", ""]
    choice = {}
    for m in STUDENTS:
        cand = []
        L += [f"### {m}", "", "| setting | median LPIPS | decode s | qualifies |", "|---|---|---|---|"]
        for s, w in GRID:
            R = rows(os.path.join(P, m, "d27t", f"par{s}w{w}"), N_TUNE)
            t = spd(os.path.join(P, m, "d27t", f"speed_par{s}w{w}"), "vae")
            lp = med_lpips(R) if R else None
            ok = lp is not None and t is not None and lp <= T_LPIPS
            L.append(f"| S={s} w={w} | {'pending' if lp is None else format(lp, '.4f')} | {'pending' if t is None else format(t, '.2f')} | {'yes' if ok else 'no'} |")
            if ok:
                cand.append((t, s, w, lp))
        ts = spd(os.path.join(P, m, "d27t", "speed_seq"), "vae")
        L.append(f"| seq | – | {'pending' if ts is None else format(ts, '.2f')} | |")
        if cand:
            t, s, w, lp = min(cand)
            choice[m] = {"segments": s, "warmup": w, "median_lpips": lp, "decode_s": t, "seq_decode_s": ts}
            L.append(f"- chosen: S={s}, w={w}")
        else:
            L.append("- no qualifying setting (D27 stops for this model)")
        L.append("")
    os.makedirs(os.path.join("runs", "summaries"), exist_ok=True)
    json.dump(choice, open(os.path.join("runs", "summaries", "d27_choice.json"), "w"), indent=1)


def stage_h(L):
    L += ["## Stage H", ""]
    res = {}
    for m in STUDENTS:
        H = {d: rows(os.path.join(P, m, "d27h", d), N_HELD) for d in ("seq", "par", "tae")}
        if not all(H.values()):
            L.append(f"- {m}: pending ({', '.join(d for d, v in H.items() if not v)})")
            continue
        r = res[m] = {}
        r["lp_par"], r["lp_tae"] = med_lpips(H["par"]), med_lpips(H["tae"])
        L += [f"### {m}", "", f"- median LPIPS to seq: par {r['lp_par']:.4f}, tae {r['lp_tae']:.4f}", "",
              "| score | par − seq [95% CI] | margin | NI | tae − seq | par − tae |", "|---|---|---|---|---|---|"]
        r["ni"] = {}
        for k in COLS:
            d = paired(H["par"], H["seq"], k)
            ni = None
            if k in NI_KEYS:
                ni = r["ni"][k] = d is not None and d[1] > -MARGIN[m][k]
            L.append(f"| {k} | {(f4 if k in VB else f3)(d)} | {MARGIN[m].get(k, '')} | {'' if ni is None else ('yes' if ni else 'no')} | "
                     f"{(f4 if k in VB else f3)(paired(H['tae'], H['seq'], k))} | {(f4 if k in VB else f3)(paired(H['par'], H['tae'], k))} |")
        r["c"] = sum(1 for k in ("aesthetic", "dino_consistency", "clip_t")
                     if (lambda d: d is not None and d[1] > 0)(paired(H["par"], H["tae"], k)))
        L.append("")
    if len(res) == len(STUDENTS):
        a = all(res[m]["lp_par"] <= H_LPIPS and all(res[m]["ni"].values()) for m in STUDENTS)
        c = sum(res[m]["c"] >= 2 for m in STUDENTS) >= 2
        L += [f"- D27a (median LPIPS(par, seq) ≤ {H_LPIPS} and par NI to seq on {', '.join(NI_KEYS)}, all four): {verdict(a)}",
              f"- D27c (par − tae: ≥ 2 of aesthetic/DINO/CLIP with CI above 0 on ≥ 2 of 4): {verdict(c)} "
              "(" + ", ".join(m + " " + str(res[m]["c"]) for m in STUDENTS) + ")"]
    L.append("")


def timing(L):
    L += ["## Timing", "", "| model | GPU | dec seq | dec par | dec tae | par/seq | base e2e | recipe | recipe-full | recipe-par | pred | err | par speedup vs base |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    b_ok, a_ok, e_ok, d_ok = [], [], [], []
    for m in STUDENTS:
        for gpu, kind in (("PRO6000 BW", "speed27"), ("B200", "speed27b")):
            g = lambda r, key="e2e": spd(os.path.join(P, m, kind, r), key)
            ds, dp, dt = g("dec_seq", "vae"), g("dec_par", "vae"), g("dec_tae", "vae")
            x = ds / dp if ds and dp else None
            row = [m, gpu] + [f"{v:.2f}" if v else "–" for v in (ds, dp, dt)] + [f"{x:.2f}×" if x else "–"]
            if kind == "speed27":
                base, rec, full, par = g("base"), g("recipe"), g("recipe_full"), g("recipe_par")
                fv = g("recipe_full", "vae")
                pred = full - fv + dp if full and fv and dp else None
                err = abs(par - pred) / par if par and pred else None
                sp = base / par if base and par else None
                row += [f"{v:.2f}" if v else "–" for v in (base, rec, full, par, pred)] + \
                       [f"{100 * err:.1f}%" if err is not None else "–", f"{sp:.2f}×" if sp else "–"]
                if m in ("anyflow", "rcm"):
                    b_ok.append(x is not None and x >= DEC_X)
                    e_ok.append(sp is not None and sp >= E2E_X)
                a_ok.append(err is not None and err <= AMDAHL)
            else:
                row += ["–"] * 7
                if m in ("anyflow", "rcm"):
                    d_ok.append(x is not None and x >= DEC_X)
            L.append("| " + " | ".join(row) + " |")
    L += ["", f"- D27b (decode par/seq ≥ {DEC_X}× on AnyFlow and rCM; recipe-par within {int(AMDAHL * 100)}% of its prediction on all four): "
          f"{verdict(len(b_ok) == 2 and all(b_ok) and len(a_ok) == 4 and all(a_ok))}",
          f"- D27c-2 (recipe-par ≥ {E2E_X}× vs base on AnyFlow and rCM): {verdict(len(e_ok) == 2 and all(e_ok))}",
          f"- D27d (B200 decode par/seq ≥ {DEC_X}× on AnyFlow and rCM): {verdict(len(d_ok) == 2 and all(d_ok))}", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["t", "h"], default="h")
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["# D27: context-primed parallel decoding", ""]
    if args.stage == "t":
        stage_t(L)
    else:
        stage_h(L)
        timing(L)
    txt = "\n".join(L)
    print(txt)
    out = args.out or os.path.join("runs", "summaries", f"d27_{args.stage}.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
