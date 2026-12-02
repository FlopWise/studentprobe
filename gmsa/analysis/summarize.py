"""Aggregate run directories into a markdown table (+ optional CSV).

  python -m gmsa.analysis.summarize --runs 'runs/p2/anyflow/q/*' --base runs/p2/anyflow/q/base --out runs/summaries/d1_anyflow.md

Per run: n samples, NFE-equivalent (block evaluations / blocks, or denoiser calls), mean DiT / e2e time from the quality
runs (indicative only: quality runs share the node; speed claims come from speed.json), fidelity to the model's own
unaccelerated output ("base": PSNR / LPIPS) and to the multi-step teacher ("teacher": LPIPS), reference-free metrics
(CLIP-T, LAION aesthetic, DINOv2 subject consistency, RAFT motion). Δ columns are paired differences vs --base over the
same (prompt, seed) with bootstrap 95% CIs (10k resamples); '°' marks CIs that cover 0 (not a claimable difference).
"""
import argparse, csv, glob, json, os

import numpy as np

FREE = ("clip_t", "aesthetic", "dino_consistency", "motion")
DELTA = ("clip_t", "aesthetic", "dino_consistency")


def load(run):
    def rows(name):
        p = os.path.join(run, name)
        return {(r["pid"], r["seed"]): r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    return rows("samples.jsonl"), rows("metrics.jsonl")


def boot(d, n=10000, seed=0, groups=None):
    """95% bootstrap CI of the mean of d. With `groups` (e.g. prompt ids when there are several seeds per prompt),
    whole groups are resampled (cluster bootstrap), so seeds of one prompt are not treated as independent."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    if groups is None:
        m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        _, gi = np.unique(np.asarray(groups), return_inverse=True)
        sums, cnts = np.bincount(gi, weights=d), np.bincount(gi).astype(float)
        idx = rng.integers(0, len(sums), (n, len(sums)))
        m = sums[idx].sum(1) / cnts[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt_diff(a, b, groups=None):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = boot(d, groups=groups)
    flag = "°" if lo <= 0 <= hi else ""
    return f"{np.mean(d):+.3f} [{lo:+.3f},{hi:+.3f}]{flag}", float(np.mean(d)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--csv")
    args = ap.parse_args()
    runs = sorted({r for pat in args.runs for r in glob.glob(pat) if os.path.isdir(r)})
    Sb, Mb = load(args.base) if args.base else ({}, {})
    head = ["run", "n", "NFE", "DiT s", "e2e s", "PSNR↑base", "LPIPS↓base", "LPIPS↓teacher"] + list(FREE) + \
        [f"Δ{c}" for c in DELTA] + ["pattern"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    table = []
    for run in runs:
        S, M = load(run)
        if not S or not all("time" in r and "e2e" in r for r in S.values()):
            continue                     # empty or pre-v2-harness records
        keys = sorted(S)
        nfe = np.mean([(S[k].get("method") or {}).get("nfe_equiv", S[k]["n_denoise_calls"]) for k in keys])
        dit = np.mean([S[k]["time"]["dit"] for k in keys])
        e2e = np.mean([S[k]["e2e"] for k in keys])
        mk = [k for k in keys if k in M]

        def mean(col):
            v = [M[k][col] for k in mk if col in M[k]]
            return (f"{np.mean(v):.3f}", float(np.mean(v))) if v else ("–", None)
        rec = {"run": os.path.basename(run), "n": len(keys), "nfe": float(nfe), "dit": float(dit), "e2e": float(e2e)}
        cells = [os.path.basename(run), f"{len(keys)}", f"{nfe:.1f}", f"{dit:.1f}", f"{e2e:.1f}"]
        for col in ("base_psnr", "base_lpips", "teacher_lpips") + FREE:
            txt, val = mean(col)
            cells.append(txt)
            rec[col] = val
        for c in DELTA:
            pk = [k for k in mk if c in M[k] and k in Mb and c in Mb[k]]
            if len(pk) > 1 and os.path.abspath(run) != os.path.abspath(args.base or ""):
                txt, m, lo, hi = fmt_diff([M[k][c] for k in pk], [Mb[k][c] for k in pk])
                rec.update({f"d_{c}": m, f"d_{c}_lo": lo, f"d_{c}_hi": hi})
            else:
                txt = "–"
            cells.append(txt)
        cells.append(((S[keys[0]].get("method") or {}).get("pattern", "") or "")[:40])
        lines.append("| " + " | ".join(cells) + " |")
        table.append(rec)
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w").write(txt + "\n")
    if args.csv and table:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in table for k in r}))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
