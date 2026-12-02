"""D6 scorer (registered in reports/phase4_prereg.md): LTX skip positions on held-out prompts x seeds 0,1.
Paired differences vs h/base, cluster bootstrap over prompts, 2000 resamples, seed 0.
  python -m gmsa.analysis.d6_heldout [--out runs/summaries/d6_heldout.md]"""
import argparse, itertools, os

import numpy as np

from gmsa.analysis.summarize import FREE, boot, load

H = os.path.join("runs", "p2", "ltx", "h")
K = range(1, 7)
DEV = {1: 0.276, 2: 0.143, 3: 0.132, 4: 0.079, 5: 0.024, 6: 0.009}     # dev LPIPS->own (paper Tab. 3)
N_BOOT = 2000


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d6_heldout.md"))
    args = ap.parse_args()
    _, B = load(os.path.join(H, "base"))
    res = {}
    f = lambda v: "--" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# D6: LTX skip positions on held-out prompts (vbench_held33 x seeds 0,1)", "",
         "| skip k | n | LPIPS→own [95% CI] | Δaesthetic | ΔDINO cons. | ΔCLIP-T | Δmotion |", "|---|---|---|---|---|---|---|"]
    for k in K:
        _, R = load(os.path.join(H, f"d6_skip{k}"))
        keys = sorted(x for x in R if "base_lpips" in R[x])
        row = {"n": len(keys), "lpips": ci([R[x]["base_lpips"] for x in keys], [x[0] for x in keys])}
        for m in FREE:
            kk = sorted(x for x in R if x in B and m in R[x] and m in B[x])
            row[m] = ci([R[x][m] - B[x][m] for x in kk], [x[0] for x in kk]) if kk else None
        res[k] = row
        lp = row["lpips"]
        L.append(f"| {k} | {row['n']} | {lp[0]:.3f} [{lp[1]:.3f}, {lp[2]:.3f}] | {f(row['aesthetic'])} | "
                 f"{f(row['dino_consistency'])} | {f(row['clip_t'])} | {f(row['motion'])} |")
    lp = {k: res[k]["lpips"][0] for k in K}
    conc = sum((lp[a] - lp[b]) * (DEV[a] - DEV[b]) > 0 for a, b in itertools.combinations(K, 2))
    below = lambda v: v is not None and v[2] < 0
    d6a = conc >= 13 and max(lp, key=lp.get) == 1 and min(lp, key=lp.get) == 6
    d6b = not below(res[1]["aesthetic"]) and not below(res[1]["dino_consistency"])
    d6c = all(not below(res[k]["aesthetic"]) and not below(res[k]["dino_consistency"]) for k in K)
    d6d = all(res[k]["aesthetic"] is not None and res[k]["aesthetic"][1] > 0 for k in (5, 6))
    L += ["", f"- D6a (fidelity ranking ≥ 13/15 concordant with dev, call 1 max, call 6 min): "
              f"**{'holds' if d6a else 'fails'}** ({conc}/15)",
          f"- D6b (call 1: no aesthetic or DINO loss): **{'holds' if d6b else 'fails'}**",
          f"- D6c (no call lowers aesthetic or DINO): **{'holds' if d6c else 'fails'}**",
          f"- D6d (calls 5 and 6 raise aesthetic): **{'holds' if d6d else 'fails'}**",
          f"- complete runs: {all(res[k]['n'] == 66 for k in K)} (n = {[res[k]['n'] for k in K]})"]
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
