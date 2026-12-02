"""D15 scorer (registered in reports/phase4_prereg.md): VBench quality dimensions and a B200 replication of the
held-out quality verdicts. Held-out set (vbench_held33 x seeds 0,1; 66 videos per run), every run generated on the B200
and paired by (prompt, seed) with the same model's B200 base; cluster bootstrap over prompts, 2000 resamples, seed 0
(as D5-D9).
  python -m gmsa.analysis.d15_vbench [--out runs/summaries/d15_vbench.md]        (cwd: the dir that holds runs/p2)
  python -m gmsa.analysis.d15_vbench --check [--out runs/summaries/d15_check.md]  (validation: pipeline checks only)
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.summarize import boot, load

P = os.path.join("runs", "p2")
N_BOOT = 2000
N_FULL = 66
VB = ("imaging_quality", "motion_smoothness", "temporal_flickering")
OURS = ("aesthetic", "dino_consistency", "clip_t", "motion")
RUNS = {
    "anyflow": ["base", "skip1", "skip2", "skip3", "fbcache", "compiled"],
    "rcm": ["base", "skip1", "skip2", "skip3", "fbcache", "compiled"],
    "ltx": ["base"] + [f"skip{k}" for k in range(1, 7)] + ["fbcache", "int8dq", "compiled"],
    "self_forcing": ["base", "uniform3", "uniform2", "first4_rest2", "first4_rest3"],
    "rcm14": ["base", "skip2", "skip3", "grid_drop2", "sparse_d0.2_w1", "compiled"],
}
# D15a: registered held-out verdicts on the A800 (value = A800 paired mean), to replicate on the B200.
SIG = [  # (label, model, run, reference run, metric, sign)
    ("D5a AnyFlow skip 3 lowers aesthetics (A800 -0.148)", "anyflow", "skip3", "base", "aesthetic", -1),
    ("D6d LTX skip 5 raises aesthetics (A800 +0.081)", "ltx", "skip5", "base", "aesthetic", +1),
    ("D6d LTX skip 6 raises aesthetics (A800 +0.055)", "ltx", "skip6", "base", "aesthetic", +1),
    ("D8 rCM skip 3 lowers aesthetics by more than 1.0 (A800 -1.74)", "rcm", "skip3", "base", "aesthetic", -1),
    ("D7 rCM FBCache below the protocol's skip 2 (A800 -0.50)", "rcm", "fbcache", "skip2", "aesthetic", -1),
    ("D7 AnyFlow FBCache below the protocol's skip 2 (A800 -0.042)", "anyflow", "fbcache", "skip2", "aesthetic", -1),
    ("D9g rCM-14B skip 3 lowers aesthetics (A800 -1.417)", "rcm14", "skip3", "base", "aesthetic", -1),
]
LTX_A800 = {"aesthetic": [-0.002, -0.015, +0.028, +0.037, +0.081, +0.055],
            "dino_consistency": [-0.001, -0.001, +0.000, -0.001, +0.002, +0.001]}
NODROP = ([("D5c AnyFlow skip 2, aesthetic (A800 -0.015)", "anyflow", "skip2", "aesthetic")]
          + [(f"D6b/c LTX skip {k}, {m} (A800 {LTX_A800[m][k - 1]:+.3f})", "ltx", f"skip{k}", m)
             for k in range(1, 7) for m in ("aesthetic", "dino_consistency")]
          + [("D9g rCM-14B skip 2, aesthetic (A800 -0.006)", "rcm14", "skip2", "aesthetic")])
NODROP_TOL = 1
# D15b: the output-breaking skip lowers VBench imaging quality. D15c: quality-neutral configurations do not lower any
# VBench dimension (at most one of the 24 checks may). D15d: Self-Forcing anchoring (dev claim in §6) on held-out data.
BREAK = [("rcm", "skip3"), ("rcm14", "skip3")]
NEUTRAL = [("anyflow", "skip2")] + [("ltx", f"skip{k}") for k in range(1, 7)] + [("ltx", "int8dq")]
NEUTRAL_TOL = 1


def rows(run):
    S, M = load(run)
    p = os.path.join(run, "vbench.jsonl")
    V = {(r["pid"], r["seed"]): r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    out = {}
    for k in S:
        r = dict(M.get(k, {}))
        r.update({d: V[k][d] for d in VB if k in V})
        r["_sample"] = S[k]
        out[k] = r
    return out


def diff(A, B, m):
    """Paired mean and 95% CI of A[m] - B[m] over common (prompt, seed)."""
    kk = sorted(k for k in A if k in B and m in A[k] and m in B[k])
    if len(kk) < 2:
        return None
    d = [A[k][m] - B[k][m] for k in kk]
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=[k[0] for k in kk])
    return float(np.mean(d)), float(lo), float(hi), len(kk)


def f(v, nd=3):
    if v is None:
        return "--"
    flag = "°" if v[1] <= 0 <= v[2] else ""
    return f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]{flag}"


def skipped(sample):
    pat = (sample.get("method") or {}).get("pattern", "")
    return [i for i, c in enumerate(pat) if c == "."]


def check(D, L):
    """Validation: videos, evaluation fields and VBench values present and in range; per-run means (n = 4)."""
    L += ["## Validation (not scored): videos, fields and VBench ranges", "",
          "| model | run | videos | metrics | vbench | imaging q. | motion sm. | flicker | aesthetic | DINO cons. |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    ok = True
    pids = {k[0] for k in D["anyflow"].get("base", {})}    # the validation prompts (existing rCM-14B runs hold all 66)
    for m, runs in RUNS.items():
        for r in runs:
            R = {k: v for k, v in D[m].get(r, {}).items() if k[0] in pids}
            nm = sum(1 for x in R.values() if all(k in x for k in ("aesthetic", "dino_consistency", "motion")))
            nv = sum(1 for x in R.values() if all(k in x for k in VB))
            inr = all(0 <= x[k] <= 1 for x in R.values() for k in VB if k in x)
            mean = lambda k: (f"{np.mean([x[k] for x in R.values() if k in x]):.4f}"
                              if any(k in x for x in R.values()) else "--")
            ok &= bool(R) and nm == len(R) and nv == len(R) and inr
            L.append(f"| {m} | {r} | {len(R)} | {nm} | {nv}{'' if inr else ' (out of range)'} | {mean('imaging_quality')} "
                     f"| {mean('motion_smoothness')} | {mean('temporal_flickering')} | {mean('aesthetic')} "
                     f"| {mean('dino_consistency')} |")
    fb = {m: {} for m in ("anyflow", "rcm", "ltx")}
    for m in fb:
        for x in D[m].get("fbcache", {}).values():
            for c in skipped(x["_sample"]):
                fb[m][c] = fb[m].get(c, 0) + 1
    L += ["", f"- FBCache skipped calls (count over videos): {fb}",
          f"- all runs present with evaluation fields and VBench values in [0, 1]: **{'yes' if ok else 'no'}**"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d15_vbench.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    D = {m: {r: rows(os.path.join(P, m, "h", r)) for r in runs if os.path.isdir(os.path.join(P, m, "h", r))}
         for m, runs in RUNS.items()}
    L = ["# D15: VBench quality dimensions and a B200 replication of the held-out quality verdicts", ""]
    if args.check:
        check(D, L)
        return write(args.out, L)

    # Every run vs its base: VBench dimensions and our scores
    L += ["## Paired differences vs the model's B200 base (held-out, 66 videos; ° = CI covers 0)", "",
          "| model | run | n | LPIPS→own | Δimaging q. | Δmotion sm. | Δflicker | Δaesthetic | ΔDINO cons. | ΔCLIP-T | Δmotion |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, runs in RUNS.items():
        B = D[m].get("base", {})
        L.append(f"| {m} | base | {len(B)} | | " + " | ".join(
            f"{np.mean([x[k] for x in B.values() if k in x]):.4f}" if any(k in x for x in B.values()) else "--"
            for k in VB + OURS) + " |")
        for r in runs[1:]:
            R = D[m].get(r, {})
            lp = [x["base_lpips"] for x in R.values() if "base_lpips" in x]
            L.append(f"| {m} | {r} | {len(R)} | {np.mean(lp):.3f} | " if lp else f"| {m} | {r} | {len(R)} | -- | ")
            L[-1] += " | ".join(f(diff(R, B, k), 4 if k in VB[1:] else 3) for k in VB + OURS) + " |"
    L += ["", "Means of the base runs on the first line of each model (VBench dimensions on 0-1)."]

    # D15a
    L += ["", "## D15a: the registered held-out verdicts (aesthetic, DINO) replicate on the B200", ""]
    sig_ok = 0
    for lab, m, r, ref, k, s in SIG:
        v = diff(D[m].get(r, {}), D[m].get(ref, {}), k)
        good = v is not None and v[3] == N_FULL and ((s < 0 and v[2] < 0) or (s > 0 and v[1] > 0))
        if lab.startswith("D8"):
            good = good and v[0] < -1.0
        sig_ok += good
        L.append(f"- {lab}: {f(v)} (n = {v[3] if v else 0}) → {'replicates' if good else '**does not replicate**'}")
    flips = 0
    for lab, m, r, k in NODROP:
        v = diff(D[m].get(r, {}), D[m].get("base", {}), k)
        bad = v is None or v[3] != N_FULL or v[2] < 0
        flips += bad
        L.append(f"- {lab}: {f(v)} → {'**drop (CI below 0)**' if bad else 'no drop'}")
    a_ok = sig_ok == len(SIG) and flips <= NODROP_TOL
    L.append(f"- D15a: {sig_ok}/{len(SIG)} significant verdicts replicate; {flips}/{len(NODROP)} no-drop verdicts "
             f"flip (allowed {NODROP_TOL}) → **{'holds' if a_ok else 'fails'}**")

    # D15b
    L += ["", "## D15b: the output-breaking skip (rCM, last call) lowers VBench imaging quality", ""]
    b_ok = True
    for m, r in BREAK:
        v = diff(D[m].get(r, {}), D[m].get("base", {}), "imaging_quality")
        good = v is not None and v[3] == N_FULL and v[2] < 0
        b_ok &= good
        L.append(f"- {m} {r}: Δimaging quality {f(v, 4)} → {'lower' if good else '**not lower**'}")
    L.append(f"- D15b → **{'holds' if b_ok else 'fails'}**")

    # D15c
    L += ["", "## D15c: quality-neutral configurations lower no VBench dimension", ""]
    drops = []
    for m, r in NEUTRAL:
        cells = []
        for k in VB:
            v = diff(D[m].get(r, {}), D[m].get("base", {}), k)
            bad = v is None or v[3] != N_FULL or v[2] < 0
            if bad:
                drops.append(f"{m} {r} {k}")
            cells.append(f"{k} {f(v, 4)}{' **drop**' if bad else ''}")
        L.append(f"- {m} {r}: " + "; ".join(cells))
    c_ok = len(drops) <= NEUTRAL_TOL
    L.append(f"- D15c: {len(drops)}/{len(NEUTRAL) * len(VB)} checks with a CI below 0 (allowed {NEUTRAL_TOL})"
             f"{': ' + ', '.join(drops) if drops else ''} → **{'holds' if c_ok else 'fails'}**")

    # D15d
    L += ["", "## D15d: Self-Forcing anchoring on held-out data (dev: uniform 2 DINO -0.013*, first4/rest2 -0.003)", ""]
    S = D["self_forcing"]
    u2 = diff(S.get("uniform2", {}), S.get("base", {}), "dino_consistency")
    a2 = diff(S.get("first4_rest2", {}), S.get("base", {}), "dino_consistency")
    d_ok = (u2 is not None and u2[3] == N_FULL and u2[2] < 0) and (a2 is not None and a2[3] == N_FULL and a2[2] >= 0)
    L += [f"- uniform 2 (14 calls) ΔDINO {f(u2)}; first4/rest2 (16 calls) ΔDINO {f(a2)} → **{'holds' if d_ok else 'fails'}**",
          "- first4/rest2 − uniform 2, every score (reported): " + "; ".join(
              f"{k} {f(diff(S.get('first4_rest2', {}), S.get('uniform2', {}), k), 4 if k in VB[1:] else 3)}"
              for k in VB + OURS)]

    # Reported without a threshold
    fb = {}
    for m in ("anyflow", "rcm", "ltx"):
        h = {}
        for x in D[m].get("fbcache", {}).values():
            for c in skipped(x["_sample"]):
                h[c] = h.get(c, 0) + 1
        fb[m] = dict(sorted(h.items()))
    R14 = D["rcm14"]
    L += ["", "## Reported without a threshold", "",
          f"- FBCache skipped calls (count over videos; A800: AnyFlow call 2 in 57/66, rCM and LTX call 3 in 66/66): {fb}",
          "- rCM-14B sparse − one call fewer: " + "; ".join(
              f"{k} {f(diff(R14.get('sparse_d0.2_w1', {}), R14.get('grid_drop2', {}), k), 4 if k in VB[1:] else 3)}"
              for k in VB + OURS),
          "- compiled runs (rounding only) are the reference for how far a quality-neutral change moves each score."]
    write(args.out, L)


def write(path, L):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
