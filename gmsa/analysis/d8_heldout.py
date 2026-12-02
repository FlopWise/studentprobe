"""D8 scorer (registered in reports/phase4_prereg.md): rCM's last call skipped by plain reuse (h/d8_skip3) vs by FBCache
(h/d7_fb, which skipped call 3 in every video), same 66 held-out videos; cluster bootstrap, 2000 resamples, seed 0.
  python -m gmsa.analysis.d8_heldout [--out runs/summaries/d8_heldout.md]"""
import argparse, os

import numpy as np

from gmsa.analysis.summarize import boot, load

H = os.path.join("runs", "p2", "rcm", "h")
N_BOOT = 2000


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def paired(A, B, key):
    kk = sorted(x for x in A if x in B and key in A[x] and key in B[x])
    return ci([A[x][key] - B[x][key] for x in kk], [x[0] for x in kk]), len(kk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d8_heldout.md"))
    args = ap.parse_args()
    _, B = load(os.path.join(H, "base"))
    _, R = load(os.path.join(H, "d8_skip3"))
    _, F = load(os.path.join(H, "d7_fb"))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# D8: rCM last call skipped by plain reuse vs FBCache (vbench_held33 x seeds 0,1)", ""]
    for name, X in (("reuse (d8_skip3)", R), ("FBCache (d7_fb)", F)):
        lp = ci([X[x]["base_lpips"] for x in sorted(X)], [x[0] for x in sorted(X)])
        L.append(f"- {name}: n {len(X)}, LPIPS→own {lp[0]:.3f} [{lp[1]:.3f}, {lp[2]:.3f}], "
                 + ", ".join(f"Δ{k} vs base {f(paired(X, B, k)[0])}"
                             for k in ("aesthetic", "dino_consistency", "clip_t", "motion")))
    d, n = paired(R, F, "aesthetic")
    a, _ = paired(R, B, "aesthetic")
    _, P = load(os.path.join(H, "d7_skip2"))     # protocol run (D7), for the supplement table (descriptive)
    L += [f"- reuse − FBCache: aesthetic {f(d)} (n {n}), LPIPS→own {f(paired(R, F, 'base_lpips')[0])}, "
          f"DINO {f(paired(R, F, 'dino_consistency')[0])}",
          "- reuse − protocol (call 2): " + ", ".join(f"{k} {f(paired(R, P, k)[0])}"
                                                    for k in ("base_lpips", "aesthetic", "dino_consistency")),
          f"- D8 (reuse − FBCache aesthetic < 0 with CI excluding 0, and reuse vs base < −1.0): "
          f"**{'holds' if d[2] < 0 and a[0] < -1.0 else 'fails'}**"]
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
