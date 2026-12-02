"""D24–D26 scorer (registered in reports/phase4_prereg.md). Thresholds and margins are copied from the registration and
must not be edited. Paired by (prompt, seed), cluster bootstrap over prompts, 2000 resamples, seed 0. Missing inputs
are "pending".
D24: AnyFlow's block-residual cosine between consecutive calls on a fine grid (probe JSON, tuning prompts).
D25: the baseline (two calls + tiny decoder + compile) against each student as released, on untouched prompts, read
     as non-inferiority against fixed margins.
D26: Self-Forcing at equal budget, two extra steps on the first chunk vs on the last chunk.
  python -m gmsa.analysis.d24_d26 [--out runs/summaries/d24_d26.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, P, QUAL, VB, f3, f4, jload, own, paired, run, verdict

INTERVALS = ((940, 1000), (833, 940), (620, 833))           # Table 2's intervals; a call belongs to the one its t is in
ANYFLOW_4STEP = (0.48, 0.75, 0.80)                         # Table 2, AnyFlow at 4 steps, same intervals
STUDENTS = ("wan22_4s", "anyflow", "rcm", "rcm14")
# 0.2 x SD of the released model's per-video score on the D19 held-out base runs; motion: 10% of that run's mean
MARGIN = {"wan22_4s": {"aesthetic": 0.1613, "dino_consistency": 0.0123, "imaging_quality": 0.0142,
                       "motion_smoothness": 0.0012, "temporal_flickering": 0.0028, "motion": 0.4256},
          "anyflow": {"aesthetic": 0.1707, "dino_consistency": 0.0081, "imaging_quality": 0.0144,
                      "motion_smoothness": 0.0012, "temporal_flickering": 0.0027, "motion": 0.2864},
          "rcm": {"aesthetic": 0.1656, "dino_consistency": 0.0129, "imaging_quality": 0.0150,
                  "motion_smoothness": 0.0015, "temporal_flickering": 0.0030, "motion": 0.4267},
          "rcm14": {"aesthetic": 0.1478, "dino_consistency": 0.0088, "imaging_quality": 0.0137,
                    "motion_smoothness": 0.0013, "temporal_flickering": 0.0027, "motion": 0.3274}}
NI_KEYS = ("aesthetic", "dino_consistency", "motion", "imaging_quality", "motion_smoothness", "temporal_flickering")
COLS = QUAL + VB


def redundancy(probe):
    """mean over prompts of (mean over blocks of cos_prev) per call, then averaged per interval"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in probe["blocks"]:
        if r.get("cos_prev") is not None and r.get("seg", 0) == 0:
            acc[(r["step"], r["t"])][r["pid"]].append(r["cos_prev"])
    per_call = {k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in acc.items()}
    out = []
    for lo, hi in INTERVALS:
        v = [c for (s, t), c in per_call.items() if lo <= t < hi]
        out.append((float(np.mean(v)) if v else None, len(v)))
    return out, per_call


def d24(L):
    L += ["## D24: AnyFlow on a fine grid", ""]
    res = {}
    for n in (50, 16):
        p = jload(os.path.join(P, "probes", "d24", f"anyflow_n{n}.json"))
        if not p:
            L.append(f"- {n} steps: pending")
            continue
        res[n], per_call = redundancy(p)
        L.append(f"- {n} steps, per interval (mean cos, calls): " +
                 "; ".join(f"{lo}–{hi}: {'–' if m is None else format(m, '.3f')} ({k})" for (lo, hi), (m, k) in zip(INTERVALS, res[n])))
        L.append("  - per call (step, t: cos): " + ", ".join(f"{s},{t:.0f}: {c:.3f}" for (s, t), c in sorted(per_call.items())))
    if 50 in res:
        ok = all(m is not None and m >= 0.95 for m, _ in res[50])
        L.append(f"- D24a (50 steps, every interval ≥ 0.95): {verdict(ok)}")
    if 16 in res:
        ok = all(m is not None and m >= a for (m, _), a in zip(res[16], ANYFLOW_4STEP))
        L.append(f"- D24b (16 steps, every interval ≥ the 4-step value {ANYFLOW_4STEP}): {verdict(ok)}")
    L.append("")


def d25(L):
    L += ["## D25: the baseline on untouched prompts, non-inferiority", "",
          "NI: the CI lower bound of baseline − released is above −margin.", ""]
    ni = {}
    for m in STUDENTS:
        B, R = run(m, "d25", "base", N_HELD), run(m, "d25", "recipe", N_HELD)
        if not (B and R):
            L.append(f"- {m}: pending")
            continue
        L += [f"### {m}", "", f"- LPIPS→own {f3(own(R))}", "", "| score | Δ baseline − released [95% CI] | margin | NI |", "|---|---|---|---|"]
        ni[m] = {}
        for k in NI_KEYS:
            d = paired(R, B, k)
            ni[m][k] = d is not None and d[1] > -MARGIN[m][k]
            L.append(f"| {k} | {(f4 if k in VB else f3)(d)} | {MARGIN[m][k]} | {'yes' if ni[m][k] else 'no'} |")
        L.append(f"| clip_t (reported) | {f3(paired(R, B, 'clip_t'))} | | |")
        L.append("")
    if len(ni) == len(STUDENTS):
        a = all(ni[m]["aesthetic"] for m in STUDENTS)
        b = all(ni[m][k] for m in STUDENTS for k in ("motion_smoothness", "temporal_flickering"))
        c = all(sum(ni[m][k] for m in STUDENTS) >= 3 for k in ("dino_consistency", "imaging_quality"))
        d = not any(ni[m]["motion"] for m in STUDENTS)
        L += [f"- D25a (aesthetics NI on all four): {verdict(a)}",
              f"- D25b (motion smoothness and flickering NI on all four): {verdict(b)}",
              f"- D25c (DINO and imaging quality each NI on at least three of four): {verdict(c)}",
              f"- D25d (motion not NI on any of the four): {verdict(d)}"]
    L.append("")


def d26(L):
    L += ["## D26: Self-Forcing at equal budget", ""]
    arms = ("base", "uniform2", "anchored", "last")
    R = {a: run("self_forcing", "d26", a, N_HELD) for a in arms}
    if not all(R.values()):
        L.append("- pending: " + ", ".join(a for a in arms if not R[a]))
        L.append("")
        return
    L += ["| run − base | LPIPS→own | " + " | ".join(f"Δ{k}" for k in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for a in arms[1:]:
        L.append(f"| {a} | {f3(own(R[a]))} | " + " | ".join((f4 if k in VB else f3)(paired(R[a], R['base'], k)) for k in COLS) + " |")
    L.append("| anchored − last | " + f3(paired(R["anchored"], R["last"], "base_lpips")) + " | " +
             " | ".join((f4 if k in VB else f3)(paired(R["anchored"], R["last"], k)) for k in COLS) + " |")
    a = paired(R["anchored"], R["last"], "dino_consistency")
    b = paired(R["uniform2"], R["base"], "dino_consistency")
    c = paired(R["anchored"], R["base"], "dino_consistency")
    L += ["", f"- D26a (anchored − last, DINO CI above 0): {f3(a)} → {verdict(a[1] > 0)}",
          f"- D26b (uniform2 − base, DINO CI below 0): {f3(b)} → {verdict(b[2] < 0)}",
          f"- D26c (anchored − base, DINO CI not entirely below 0): {f3(c)} → {verdict(c[2] >= 0)}", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d24_d26.md"))
    args = ap.parse_args()
    L = ["# D24–D26", ""]
    d24(L)
    d25(L)
    d26(L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
