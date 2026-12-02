"""D5 scorer (registered in reports/phase4_prereg.md): AnyFlow skip positions on held-out prompts x seeds 0,1.
Paired differences vs h/base, cluster bootstrap over prompts, 2000 resamples, seed 0.
  python -m gmsa.analysis.d5_heldout [--out runs/summaries/d5_heldout.md]"""
import argparse, os

import numpy as np

from gmsa.analysis.summarize import FREE, boot, load

H = os.path.join("runs", "p2", "anyflow", "h")
RUNS = {1: "d5_skip1", 2: "d5_skip2", 3: "d5_skip3"}
N_BOOT = 2000


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d5_heldout.md"))
    args = ap.parse_args()
    _, B = load(os.path.join(H, "base"))
    res = {}
    L = ["# D5: AnyFlow skip positions on held-out prompts (vbench_held33 x seeds 0,1)", "",
         "| skip k | n | LPIPS→own [95% CI] | Δaesthetic | ΔDINO cons. | ΔCLIP-T | Δmotion |", "|---|---|---|---|---|---|---|"]
    for k, run in RUNS.items():
        _, R = load(os.path.join(H, run))
        keys = sorted(x for x in R if "base_lpips" in R[x])
        lp = ci([R[x]["base_lpips"] for x in keys], [x[0] for x in keys])
        row = {"n": len(keys), "lpips": lp}
        for m in FREE:
            kk = sorted(x for x in R if x in B and m in R[x] and m in B[x])
            row[m] = ci([R[x][m] - B[x][m] for x in kk], [x[0] for x in kk]) if kk else None
        res[k] = row
        f = lambda v: "--" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
        L.append(f"| {k} | {row['n']} | {lp[0]:.3f} [{lp[1]:.3f}, {lp[2]:.3f}] | {f(row['aesthetic'])} | "
                 f"{f(row['dino_consistency'])} | {f(row['clip_t'])} | {f(row['motion'])} |")
    a, b, c = res[3]["aesthetic"], res[3]["lpips"][0], res[2]["lpips"][0]
    d5a = a is not None and a[2] < 0
    d5b = b <= c + 0.01 and max(b, c) < res[1]["lpips"][0]
    a2 = res[2]["aesthetic"]
    d5c = a2 is not None and not a2[2] < 0
    L += ["", f"- D5a (skip 3 lowers aesthetic, CI upper < 0): **{'holds' if d5a else 'fails'}**",
          f"- D5b (LPIPS skip3 ≤ skip2 + 0.01, both < skip1): **{'holds' if d5b else 'fails'}**",
          f"- D5c (skip 2 does not lower aesthetic): **{'holds' if d5c else 'fails'}**",
          f"- complete runs: {all(res[k]['n'] == 66 for k in RUNS)} (n = {[res[k]['n'] for k in RUNS]})"]
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
