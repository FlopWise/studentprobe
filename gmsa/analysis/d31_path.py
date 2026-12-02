"""D31 scorer (registered in reports/phase4_prereg.md; committed before stage H was scored). Thresholds are copied from the
registration and must not be edited. Paired by prompt (seed 0), bootstrap over the 12 prompts, 2000 resamples, seed 0.
Missing inputs are "pending". All runs on RTX 3090 (registered amendment; runs/p2/<m>/d31h/<run>).
LPIPS→base: base_lpips; selection-only drift: full_lpips, the LPIPS of a selector to the run of its own path with every key kept.
  python -m gmsa.analysis.d31_path [--out runs/summaries/d31_path.md]     (cwd: the dir that holds runs/p2)
"""
import argparse, os

from gmsa.analysis.d17_gap import P, ci, f3, verdict
from gmsa.analysis.d20_selector import pair_frac
from gmsa.analysis.summarize import load

MODELS = ("anyflow", "rcm")
N = 12
FULL = {"oracle_token": "tok_full", "sap": "sap_full", "pooled": "flex_full"}
RUNS = ("grid_drop", "oracle_token", "tok_full", "sap", "sap_full", "pooled", "flex_full")


def rows(m, r):
    _, R = load(os.path.join(P, m, "d31h", r))
    return R if sum("base_lpips" in x for x in R.values()) >= N else None


def mean(R, k):
    kk = sorted(x for x in R if k in R[x])
    return ci([R[x][k] for x in kk], [x[0] for x in kk]) if len(kk) >= N else None


def diff(A, ka, B, kb):
    if not A or not B:
        return None
    kk = sorted(x for x in A if x in B and ka in A[x] and kb in B[x])
    return ci([A[x][ka] - B[x][kb] for x in kk], [x[0] for x in kk]) if len(kk) >= N else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d31_path.md"))
    args = ap.parse_args()
    L = ["# D31: numerical-path control", "", "RTX 3090, D20b's 12 prompts, seed 0, density 0.2 and first call dense unless stated.", ""]
    checks = {"a": [], "b": [], "c": []}
    for m in MODELS:
        R = {r: rows(m, r) for r in RUNS}
        g = R["grid_drop"]
        L += [f"## {m}", "", "| run | density | LPIPS→base | − grid_drop | selection only (to its full run) | − grid_drop |",
              "|---|---|---|---|---|---|"]
        for r in RUNS:
            A = R[r]
            own = mean(A, "base_lpips") if A else None
            d = diff(A, "base_lpips", g, "base_lpips") if r != "grid_drop" else None
            sel = mean(A, "full_lpips") if A and r in FULL else None
            ds = diff(A, "full_lpips", g, "base_lpips") if r in FULL else None
            fr = pair_frac(os.path.join(P, m, "d31h", r)) if A else None
            L.append(f"| {r} | {'-' if fr is None else f'{fr:.3f}'} | {f3(own)} | {f3(d) if r != 'grid_drop' else '-'} | "
                     f"{f3(sel) if r in FULL else '-'} | {f3(ds) if r in FULL else '-'} |")
            if r in ("tok_full", "sap_full", "flex_full"):
                checks["a"].append((f"{m} {r}", d, None if d is None else d[2] < 0))
            if r == "oracle_token":
                checks["b"].append((m, ds, None if ds is None else ds[1] > 0))
                checks["c"].append((m, d, None if d is None else d[1] > 0))
        L.append("")
    L += ["## Predictions", ""]
    names = {"a": "D31a (each path with every key kept drifts less than one call fewer; CI below 0, all six)",
             "b": "D31b (token oracle, selection only, drifts further than one call fewer; CI above 0, both)",
             "c": "D31c (token oracle drifts further than one call fewer; CI above 0, both)"}
    for k, items in checks.items():
        done = all(ok is not None for _, _, ok in items)
        head = f"- {names[k]}: " + (verdict(all(ok for _, _, ok in items)) if done else "pending")
        L.append(head)
        L += [f"  - {n}: {f3(v)}" for n, v, _ in items]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
