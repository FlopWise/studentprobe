"""P6 (reports/phase4_prereg.md): do the Phase 2 headline paired differences replicate on held-out prompts?

  python -m gmsa.analysis.p6_replication [--out runs/summaries/p6_replication.md]

For each pre-registered comparison (LPIPS to the model's own output, a − b): the development result (vbench_diag33,
seed 0, kind q) and the held-out result (vbench_held33, seeds 0 and 1, kind h, cluster bootstrap over prompts).
"kept" = same sign of the mean; "status kept" = also the same significance status (CI excludes 0 or not).
Deviation D1 (reports/phase4_prereg.md, 2026-10-08): the reuse-vs-grid-matched-drop comparisons are withdrawn (in-house
scope boundary), listed in WITHDRAWN and not scored; the thresholds are unchanged.
"""
import argparse

import numpy as np

from gmsa.analysis.paired import compare

COMPARISONS = [   # (model, a, b, what)
    ("anyflow", "sparse_d0.2_w1", "grid_drop2", "sparse (first step dense) vs grid-matched drop"),
    ("rcm", "sparse_d0.2_w1", "grid_drop2", "sparse (first step dense) vs grid-matched drop"),
    ("self_forcing", "first4_rest2", "ts_1000_750_250", "first4/rest2 (16 calls) vs uniform 3 (21)"),
    ("self_forcing", "first4_rest3", "ts_1000_750_250", "first4/rest3 (22 calls) vs uniform 3 (21)"),
]
WITHDRAWN = [   # deviation D1: not run on held-out prompts, not scored
    ("anyflow", "reuse vs grid-matched drop, skip 1 and skip 2"),
    ("rcm", "reuse vs grid-matched drop, skip 1 and skip 2"),
    ("self_forcing", "reuse vs grid-matched drop, skip 1 and skip 2"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    lines = ["| model | comparison | dev (diag33, s0) | held-out (held33, s0+s1) | n | sign kept | status kept |",
             "|---|---|---|---|---|---|---|"]
    kept = status = total = 0
    for m, a, b, what in COMPARISONS:
        try:
            dt, dm, dlo, dhi, _ = compare(m, a, b, raw=True)
            ht, hm, hlo, hhi, n = compare(m, a, b, kind="h", raw=True)
        except (FileNotFoundError, ValueError, ZeroDivisionError):
            lines.append(f"| {m} | {what} | – | – | – | – | – |")
            continue
        if n < 2 or np.isnan(hlo):
            lines.append(f"| {m} | {what} | {dt} | – | {n} | – | – |")
            continue
        sig_d, sig_h = not (dlo <= 0 <= dhi), not (hlo <= 0 <= hhi)
        k = np.sign(dm) == np.sign(hm)
        s = bool(k and sig_d == sig_h)
        kept += k; status += s; total += 1
        lines.append(f"| {m} | {what} | {dt} | {ht} | {n} | {'yes' if k else 'NO'} | {'yes' if s else 'NO'} |")
    lines.append("")
    lines.append(f"sign kept {kept}/{total}, sign and significance kept {status}/{total} "
                 f"(pre-registered: go ≥ 80% signs kept, abandon < 60%)")
    lines.append("withdrawn (deviation D1, not scored): " + "; ".join(f"{m} {w}" for m, w in WITHDRAWN))
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
