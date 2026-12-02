"""D22 and D23 scorer (registered in reports/phase4_prereg.md). Thresholds are copied from the registration and must not be edited.
D22: rCM's last call; kind d22, paired by (prompt, seed), cluster bootstrap over prompts. D23: same-state probe on held-out prompts, merged from shards.
Missing inputs are "pending".
  python -m gmsa.analysis.d22_d23 [--out runs/summaries/d22_d23.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.d17_gap import N_HELD, P, QUAL, VB, ci, f3, f4, own, paired, run, verdict

COLS = QUAL + VB
PAIRS = ("anyflow", "rcm", "rcm14", "ltx")


def d22(L):
    L += ["## D22: rCM's last call", ""]
    for m in ("rcm", "rcm14"):
        R = {r: run(m, "d22", r, N_HELD) for r in ("base", "skip3", "stop3")}
        L += [f"### {m}", "", "| run | n | LPIPS→own | " + " | ".join(f"Δ{k}" for k in COLS) + " |", "|---|---|---|" + "---|" * len(COLS)]
        for r in ("skip3", "stop3"):
            if R[r] and R["base"]:
                L.append(f"| {r} | {len(R[r])} | {f3(own(R[r]))} | " + " | ".join((f4 if k in VB else f3)(paired(R[r], R["base"], k)) for k in COLS) + " |")
            else:
                L.append(f"| {r} | pending |")
        if R["stop3"] and R["base"] and R["skip3"]:
            a = paired(R["stop3"], R["base"], "aesthetic")
            b = paired(R["skip3"], R["stop3"], "aesthetic")
            c = paired(R["skip3"], R["stop3"], "base_lpips")
            L.append(f"- D22a (stop3 − base, aesthetic CI above −0.5): {f3(a)} → {verdict(a[1] > -0.5)}")
            L.append(f"- D22b (skip3 − stop3, aesthetic CI below 0): {f3(b)} → {verdict(b[2] < 0)}")
            L.append(f"- D22c (skip3 − stop3, LPIPS→own CI above 0): {f3(c)} → {verdict(c[1] > 0)}")
            for k in ("dino_consistency", "imaging_quality"):
                d = paired(R["skip3"], R["stop3"], k)
                L.append(f"  - reported, skip3 − stop3 {k}: {(f4 if k in VB else f3)(d)}")
        else:
            L.append("- D22a–c: pending")
        L.append("")


def d23(L):
    L += ["## D23: same states, held-out prompts", ""]
    for m in PAIRS:
        rows, teacher = [], None
        for p in sorted(glob.glob(os.path.join(P, "probes", "d23", f"same_{m}_o*.json"))):
            d = json.load(open(p))
            rows += d["rows"]
            teacher = d["teacher"]
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by[r["pid"]][r["call"]].append(r)
        if len(by) < 33:
            L.append(f"- {m}: pending ({len(by)} of 33 prompts)")
            continue
        share, gap, per = [], [], defaultdict(list)
        for pid, calls in by.items():
            st, ss, g = 0.0, 0.0, []
            for c, rs in sorted(calls.items()):
                ts = np.mean([r["cos_ts"] for r in rs])
                if c >= 1:
                    cs, ct = np.mean([r["cos_s"] for r in rs]), np.mean([r["cos_t"] for r in rs])
                    st, ss = st + 1 - ct, ss + 1 - cs
                    g.append(ts - cs)
                    per[c].append((ts, cs, ct))
                else:
                    per[c].append((ts, np.nan, np.nan))
            share.append(st / ss)
            gap.append(float(np.mean(g)))
        pids = list(by)
        sh, ga = ci(share, pids), ci(gap, pids)
        L.append(f"- {m} (teacher {teacher}, {len(pids)} prompts); per call, cos teacher-student / student step / teacher step: " +
                 "; ".join(f"{c}: {np.nanmean([x[0] for x in v]):.3f} / {np.nanmean([x[1] for x in v]) if c else float('nan'):.3f} / {np.nanmean([x[2] for x in v]) if c else float('nan'):.3f}" for c, v in sorted(per.items())))
        L.append(f"  - D23-1 (share ≥ 0.5): {f3(sh)} → {verdict(sh[0] >= 0.5)}")
        L.append(f"  - D23-2 (cos teacher-student − cos student step, CI > 0): {f3(ga)} → {verdict(ga[1] > 0)}")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d22_d23.md"))
    args = ap.parse_args()
    L = ["# D22 and D23", ""]
    d22(L)
    d23(L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
