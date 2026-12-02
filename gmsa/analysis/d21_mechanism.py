"""D21 scorer (registered in reports/phase4_prereg.md). Thresholds are copied from the registration and must not be edited.
Same-state probe, state-error gain, coverage across query seeds. Bootstrap over prompts as gmsa/analysis/d17_gap.py. Missing inputs are "pending".
  python -m gmsa.analysis.d21_mechanism [--out runs/summaries/d21_mechanism.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.d17_gap import P, ci, f3, jload, own, paired, run, verdict

PAIRS = ("anyflow", "rcm", "rcm14", "ltx")
MATCHED = {"anyflow": 0.84, "rcm": 0.59, "rcm14": 0.55, "ltx": None}          # the interval share at matched noise, from the paper
CALLS = {"anyflow": 4, "rcm": 4, "rcm14": 4, "wan22_4s": 4, "ltx": 7}
EPS = (0.03, 0.1, 0.3)
N = 33


def same(L):
    L += ["## D21a: teacher and student on the same states", ""]
    for m in PAIRS:
        d = jload(os.path.join(P, "probes", "d21", f"same_{m}.json"))
        if not d:
            L.append(f"- {m}: pending")
            continue
        by = defaultdict(lambda: defaultdict(list))
        for r in d["rows"]:
            by[r["pid"]][r["call"]].append(r)
        share, gap, per = [], [], defaultdict(list)
        for pid, calls in by.items():
            st, ss, g = 0.0, 0.0, []
            for c, rows in sorted(calls.items()):
                ts = np.mean([r["cos_ts"] for r in rows])
                per[c].append((ts, np.mean([r.get("cos_s", np.nan) for r in rows]), np.mean([r.get("cos_t", np.nan) for r in rows])))
                if c >= 1:
                    cs, ct = np.mean([r["cos_s"] for r in rows]), np.mean([r["cos_t"] for r in rows])
                    st, ss = st + 1 - ct, ss + 1 - cs
                    g.append(ts - cs)
            share.append(st / ss)
            gap.append(float(np.mean(g)))
        pids = list(by)
        sh, ga = ci(share, pids), ci(gap, pids)
        L.append(f"- {m} (teacher {d['teacher']}, {len(pids)} prompts); per call, cos teacher-student / cos student step / cos teacher step: " +
                 "; ".join(f"{c}: {np.nanmean([x[0] for x in v]):.3f} / {np.nanmean([x[1] for x in v]):.3f} / {np.nanmean([x[2] for x in v]):.3f}" for c, v in sorted(per.items())))
        L.append(f"  - D21a-1 (the teacher's change over the same states is ≥ 50% of the student's): {f3(sh)} (matched noise: {MATCHED[m]}) → {verdict(sh[0] >= 0.5)}")
        L.append(f"  - D21a-2 (cos teacher-student − cos student step, CI > 0): {f3(ga)} → {verdict(ga[1] > 0)}")
    L.append("")


def gain(L):
    L += ["## D21b: state-error gain, LPIPS→own", ""]
    for m, n in CALLS.items():
        R = {(k, e): run(m, "d21", f"k{k}_e{e}", N) for k in range(n) for e in EPS}
        C = run(m, "d21", "compiled", N)
        L.append(f"- {m}: compile floor {'pending' if not C else format(own(C)[0], '.3f')}")
        if not any(R.values()):
            continue
        L.append("  - by call: " + "; ".join(f"e{e}: " + ", ".join(("–" if not R[(k, e)] else format(own(R[(k, e)])[0], ".4f")) for k in range(n)) for e in EPS))
        a, b = (1, 6) if m == "ltx" else (0, n - 1)
        for e in EPS:
            if not (R[(a, e)] and R[(b, e)]):
                L.append(f"  - k{a} vs k{b}, eps {e}: pending")
                continue
            d = paired(R[(a, e)], R[(b, e)], "base_lpips")
            ga, gb = own(R[(a, e)])[0], own(R[(b, e)])[0]
            tail = ""
            if m == "ltx" and e in (0.1, 0.3) and C:
                tail = f" → D21b-1 (g1 ≥ floor, CI > 0, ratio ≥ 5): {verdict(ga >= own(C)[0] and d[1] > 0 and ga / gb >= 5)}"
            if m != "ltx" and e == 0.1:
                tail = f" → D21b-2 (CI > 0): {verdict(d[1] > 0)}"
            L.append(f"  - k{a} − k{b}, eps {e}: {f3(d)}, ratio {ga / gb:.1f}{tail}")
    L.append("")


def coverage(L):
    L += ["## D21c: coverage across query seeds", ""]
    for m in ("anyflow", "rcm", "ltx"):
        by = defaultdict(dict)
        ok = True
        for q in (0, 1, 2):
            d = jload(os.path.join(P, "probes", "d21", f"cov_{m}_q{q}.json"))
            if not d:
                ok = False
                break
            tmp = defaultdict(list)
            for r in d["attn"]:
                tmp[(r["pid"], r["step"])].append(np.mean(r["cov@0.1"]))
            for k, v in tmp.items():
                by[k][q] = float(np.mean(v))
        if not ok:
            L.append(f"- {m}: pending")
            continue
        rng = [max(v.values()) - min(v.values()) for v in by.values()]
        steps = defaultdict(list)
        for (pid, s), v in by.items():
            steps[s].append(v[0])
        L.append(f"- {m}: largest range of cov@0.1 across three query seeds {max(rng):.4f} → D21c (≤ 0.02): {verdict(max(rng) <= 0.02)}; SD across prompts by call: " +
                 ", ".join(f"{s}: {np.std(v):.3f}" for s, v in sorted(steps.items())))
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d21_mechanism.md"))
    args = ap.parse_args()
    L = ["# D21: the central finding where it is weakest", ""]
    same(L)
    gain(L)
    coverage(L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
