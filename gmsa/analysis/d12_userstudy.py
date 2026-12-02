"""D12 scorer (registered in reports/phase4_prereg.md): small two-alternative forced-choice user study.

Input: a JSON file with a list of trial records {rater, group, pid, a, b, left, choice, ms}, where `a` is the condition
whose preference is reported for the group (see GROUPS), `left` the condition shown on the left and `choice` the
condition the rater picked. Raters with fewer than MIN_TRIALS answered trials are dropped (registered).
Preference for `a` per group with a 95% CI from a two-way bootstrap that resamples raters and prompts independently
(2000 resamples, seed 0). Thresholds are copied from the registration and must not be edited.
  python -m gmsa.analysis.d12_userstudy responses.json [--out runs/summaries/d12_userstudy.md]"""
import argparse, json, os
from collections import Counter, defaultdict

import numpy as np

GROUPS = {   # group: (a, b, prediction id, rule on the preference for a)
    "rcm_last": ("rcm_skip2", "rcm_skip3", "D12a", "pos_control"),
    "ltx_early": ("ltx_base", "ltx_skip1", "D12b", "includes_half"),
    "anyflow_last": ("anyflow_skip2", "anyflow_skip3", "D12c", "includes_half"),
    "sf_anchor": ("sf_anchored", "sf_uniform2", "D12d", "above_half"),
    "rcm14_sparse": ("rcm14_drop", "rcm14_sparse", "D12e", "above_half"),
    "anyflow_recipe": ("anyflow_base", "anyflow_recipe", "D12f", "includes_half"),   # amendment 2, 2026-11-04
    "wan22_recipe": ("wan22_base", "wan22_recipe", "D12g", "includes_half"),
}
MIN_TRIALS = 30
N_BOOT = 2000


def boot(trials, rng):
    raters = sorted({t["rater"] for t in trials})
    pids = sorted({t["pid"] for t in trials})
    cell = defaultdict(list)
    for t in trials:
        cell[(t["rater"], t["pid"])].append(t["win"])
    out = []
    for _ in range(N_BOOT):
        rr = Counter(rng.choice(raters, len(raters)))
        pp = Counter(rng.choice(pids, len(pids)))
        num = den = 0.0
        for (r, p), w in cell.items():
            m = rr.get(r, 0) * pp.get(p, 0)
            if m:
                num += m * sum(w)
                den += m * len(w)
        if den:
            out.append(num / den)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("responses")
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d12_userstudy.md"))
    args = ap.parse_args()
    T = json.load(open(args.responses))
    per = Counter(t["rater"] for t in T)
    keep = {r for r, n in per.items() if n >= MIN_TRIALS}
    T = [t for t in T if t["rater"] in keep]
    L = ["# D12: user study (2AFC)", "",
         f"- raters kept: {len(keep)} (dropped {len(per) - len(keep)} with < {MIN_TRIALS} trials); trials: {len(T)}", "",
         "| group | a vs b | n | preference for a [95% CI] | prediction | verdict |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for g, (a, b, pid, rule) in GROUPS.items():
        tr = [dict(t, win=int(t["choice"] == a)) for t in T if t["group"] == g]
        if not tr:
            L.append(f"| {g} | {a} vs {b} | 0 | pending | {pid} | |")
            continue
        p = float(np.mean([t["win"] for t in tr]))
        lo, hi = boot(tr, rng)
        ok = {"pos_control": p >= 0.75 and lo > 0.5, "includes_half": lo <= 0.5 <= hi,
              "above_half": lo > 0.5}[rule]
        L.append(f"| {g} | {a} vs {b} | {len(tr)} | {p:.2f} [{lo:.2f}, {hi:.2f}] | {pid} ({rule}) | "
                 f"**{'holds' if ok else 'fails'}** |")
    left = np.mean([t["choice"] == t["left"] for t in T]) if T else float("nan")
    L.append(f"\n- side bias: left chosen in {left:.1%} of trials; median time per trial "
             f"{np.median([t['ms'] for t in T]) / 1000 if T else float('nan'):.1f} s")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
