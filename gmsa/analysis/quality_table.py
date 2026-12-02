"""Fidelity cost and quality effect of skipping one call (paper Tab. 3, supplement Tab. 2).
For each student and skipped call k: LPIPS to the student's own unaccelerated output (mean, 95% CI) and the paired
change of every reference-free score vs that output (mean, 95% CI; * = CI excludes 0). Bootstrap over prompts, 2000
resamples, as stated in the paper.
  python -m gmsa.analysis.quality_table [--out runs/summaries/quality_by_skip.md]"""
import argparse, os

import numpy as np

from gmsa.analysis.summarize import FREE, boot, load

P = os.path.join("runs", "p2")
# run name of "skip call k": the 4-step students name runs by the calls they compute
RUNS = {
    "anyflow": {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"},
    "rcm": {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"},
    "klein": {1: "reuse_023", 2: "reuse_013", 3: "reuse_012"},
    "ltx": {k: f"reuse_s{k}" for k in range(1, 7)},
}
N_BOOT = 2000


def paired(B, R, key):
    keys = sorted(k for k in R if k in B and key in R[k] and key in B[k])
    d = [R[k][key] - B[k][key] for k in keys]
    if not d:
        return None
    pids = [k[0] for k in keys]
    lo, hi = boot(d, n=N_BOOT, groups=pids if len(set(pids)) < len(pids) else None)
    return float(np.mean(d)), lo, hi, len(d)


def table():
    rows = []
    for model, runs in RUNS.items():
        _, B = load(os.path.join(P, model, "q", "base"))
        for k, run in runs.items():
            _, R = load(os.path.join(P, model, "q", run))
            lp = [R[x]["base_lpips"] for x in sorted(R) if "base_lpips" in R[x]]
            pids = [x[0] for x in sorted(R) if "base_lpips" in R[x]]
            lo, hi = boot(lp, n=N_BOOT, groups=pids if len(set(pids)) < len(pids) else None)
            row = {"model": model, "k": k, "run": run, "n": len(lp), "lpips": (float(np.mean(lp)), lo, hi)}
            for key in FREE:
                row[key] = paired(B, R, key)
            rows.append(row)
    return rows


def fmt(v, nd=3):
    if v is None:
        return "--"
    m, lo, hi = v[:3]
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.{nd}f}{star}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "quality_by_skip.md"))
    args = ap.parse_args()
    lines = ["# Fidelity cost and quality effect of skipping call k", "",
             f"Paired vs the student's own unaccelerated output; bootstrap over prompts, {N_BOOT} resamples; "
             "* = 95% CI excludes 0.", "",
             "| student | k | run | n | LPIPS [95% CI] | Δaesthetic | ΔCLIP-T | ΔDINO cons. | Δmotion |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in table():
        m, lo, hi = r["lpips"]
        lines.append(f"| {r['model']} | {r['k']} | {r['run']} | {r['n']} | {m:.3f} [{lo:.3f}, {hi:.3f}] | "
                     f"{fmt(r['aesthetic'])} | {fmt(r['clip_t'])} | {fmt(r['dino_consistency'])} | "
                     f"{fmt(r['motion'], 3 if r['model'] != 'rcm' else 2)} |")
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
