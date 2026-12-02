"""D10 scorer (registered in reports/phase4_prereg.md): the 14B pair, rCM-14B student vs Wan2.1-T2V-14B teacher at
matched noise level (both probed on B200, 4 tuning prompts, seed 0).

Inputs: runs/p2/probes/rcm14.json (student, all 4 calls), runs/p2/probes/wan14_matched.json (teacher, steps MATCH:
cos_prev = same-interval cosine), runs/p2/probes/wan14_onestep.json (teacher, steps MATCH and MATCH+1: cos_prev at
MATCH+1 = one-step cosine). Student call k (t ≈ 988, 934, 853, 609) is matched to teacher step MATCH[k] (t 987, 934,
854, 613; UniPC, 50 steps, shift 5), the nearest in t. Thresholds are copied from the registration and must not be
edited. Missing inputs are "pending".
  python -m gmsa.analysis.d10_teacher14 [--out runs/summaries/d10_teacher14.md]"""
import argparse, json, os

from gmsa.analysis.p4_predictions import attn_cov, block_cos

P = os.path.join("runs", "p2", "probes")
MATCH = [3, 13, 23, 38]
REF13 = {1: (0.51, 0.42), 2: (0.81, 0.57), 3: (0.86, 0.63)}   # paper Tab. 3: Wan-1.3B teacher same-interval, rCM-1.3B


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d10_teacher14.md"))
    args = ap.parse_args()
    st, tm, to = (jload(os.path.join(P, f)) for f in ("rcm14.json", "wan14_matched.json", "wan14_onestep.json"))
    L = ["# D10: the 14B pair at matched noise level (rCM-14B vs Wan2.1-T2V-14B, B200)", ""]

    # ---- D10a attention concentration
    L.append("## D10a oracle coverage, student − teacher at the matched call")
    if st and tm:
        ok = True
        L += ["| call k | t student / teacher | cov@0.1 student / teacher / Δ | cov@0.2 student / teacher / Δ |",
              "|---|---|---|---|"]
        ts = {r["step"]: r["t"] for r in st["attn"] if r.get("seg", 0) == 0}
        tt = {r["step"]: r["t"] for r in tm["attn"] if r.get("seg", 0) == 0}
        for k in range(4):
            cells = []
            for key in ("cov@0.1", "cov@0.2"):
                a, b = attn_cov(st, key).get(k), attn_cov(tm, key).get(MATCH[k])
                if a is None or b is None:
                    cells.append("–")
                    ok = False
                    continue
                if key == "cov@0.1":
                    ok &= (abs(a - b) <= 0.03) if k >= 1 else (a - b >= -0.03)
                cells.append(f"{a:.3f} / {b:.3f} / {a - b:+.3f}")
            L.append(f"| {k} | {ts.get(k)} / {tt.get(MATCH[k])} | " + " | ".join(cells) + " |")
        L.append(f"\n- D10a (cov@0.1: |Δ| ≤ 0.03 at calls 1–3, Δ ≥ −0.03 at call 0): "
                 f"**{'holds' if ok else 'fails'}**")
    else:
        L.append("- D10a: pending (probes)")

    # ---- D10b interval vs student-specific extra
    L += ["", "## D10b block-residual cosine: interval effect vs student-specific extra"]
    if st and tm and to:
        cs, ct, co = block_cos(st), block_cos(tm), block_cos(to)
        L += ["| call k | student cos | teacher same-interval | teacher one-step | interval effect | extra | "
              "1.3B: teacher same / rCM |", "|---|---|---|---|---|---|---|"]
        I = E = 0.0
        full = True
        for k in (1, 2, 3):
            s, same, one = cs.get(k), ct.get(MATCH[k]), co.get(MATCH[k] + 1)
            if None in (s, same, one):
                L.append(f"| {k} | pending | | | | | |")
                full = False
                continue
            inter, extra = one - same, same - s
            I += inter
            E += extra
            L.append(f"| {k} | {s:.3f} | {same:.3f} | {one:.3f} | {inter:+.3f} | {extra:+.3f} | "
                     f"{REF13[k][0]:.2f} / {REF13[k][1]:.2f} |")
        if full:
            L.append(f"\n- summed interval effect {I:.3f}, summed extra {E:.3f}; interval share {I / (I + E):.1%}")
            L.append(f"- D10b (interval effect > extra, summed over calls 1–3): **{'holds' if I > E else 'fails'}**")
    else:
        L.append("- D10b: pending (probes)")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
