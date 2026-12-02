"""D7 scorer (registered in reports/phase4_prereg.md): teacher-designed caches with student-tuned thresholds vs the
8-prompt protocol's skip, on held-out prompts x seeds 0,1 (66 videos per run), at about one skipped call per video.
Runs (runs/p2/<model>/h/): base; protocol = d5_skip2 (AnyFlow), d7_skip2 (rCM), d6_skip6 (LTX); FBCache at tau* = d7_fb;
TeaCache at tau* = the identical fixed-schedule run if one exists (its single skipped call k, from
runs/summaries/d7_tune.json), else d7_tea.
Paired differences (vs base, and cache vs protocol), cluster bootstrap over prompts, 2000 resamples, seed 0.
  python -m gmsa.analysis.d7_heldout [--out runs/summaries/d7_heldout.md]"""
import argparse, json, os

import numpy as np

from gmsa.analysis.summarize import boot, load

PROTO = {"anyflow": "d5_skip2", "rcm": "d7_skip2", "ltx": "d6_skip6"}
PROTO_CALL = {"anyflow": 2, "rcm": 2, "ltx": 6}
EXISTING = {"anyflow": {1: "d5_skip1", 2: "d5_skip2", 3: "d5_skip3"}, "rcm": {2: "d7_skip2"},
            "ltx": {k: f"d6_skip{k}" for k in range(1, 7)}}
N_BOOT = 2000
METRICS = ("aesthetic", "dino_consistency")


def h(m, run):
    return os.path.join("runs", "p2", m, "h", run)


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def tea_run(m, tune):
    pos = tune[f"teacache/{m}"]["sim_skip_positions"]
    assert len(pos) == 1, pos
    k = int(next(iter(pos)))
    return EXISTING[m].get(k, "d7_tea"), k


def skipped(sample):
    """Skipped calls of one video (branch 0), from the run's per-video pattern."""
    pat = (sample.get("method") or {}).get("pattern", "")
    return [i for i, c in enumerate(pat) if c == "."]


def describe(m, run, B):
    S, R = load(h(m, run))
    keys = sorted(x for x in R if "base_lpips" in R[x])
    row = {"run": run, "n": len(keys), "lpips": ci([R[x]["base_lpips"] for x in keys], [x[0] for x in keys])}
    for k in METRICS:
        kk = sorted(x for x in R if x in B and k in R[x] and k in B[x])
        row[k] = ci([R[x][k] - B[x][k] for x in kk], [x[0] for x in kk]) if kk else None
    sk = {x: skipped(S[x]) for x in S}
    row["calls"] = float(np.mean([S[x]["method"]["nfe_equiv"] for x in S])) if S else None
    hist = {}
    for v in sk.values():
        for c in v:
            hist[c] = hist.get(c, 0) + 1
    row["skip_hist"] = dict(sorted(hist.items()))
    row["mean_skips"] = float(np.mean([len(v) for v in sk.values()])) if sk else None
    row["_S"], row["_R"], row["_sk"] = S, R, sk
    return row


def vs(a, b, key):
    """Paired difference a - b of one per-video quantity (key 'base_lpips' or a metric), cluster bootstrap."""
    kk = sorted(x for x in a["_R"] if x in b["_R"] and key in a["_R"][x] and key in b["_R"][x])
    return ci([a["_R"][x][key] - b["_R"][x][key] for x in kk], [x[0] for x in kk]) if kk else None


def frac_skipping(row, calls):
    sk = row["_sk"]
    return sum(any(c in calls for c in v) for v in sk.values()) / max(1, len(sk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d7_heldout.md"))
    args = ap.parse_args()
    tune = json.load(open(os.path.join("runs", "summaries", "d7_tune.json")))
    f = lambda v: "--" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# D7: student-tuned FBCache / TeaCache vs the 8-prompt protocol (vbench_held33 x seeds 0,1)", "",
         "| model | method | run | n | DiT calls | skipped calls (count) | LPIPS→own [95% CI] | Δaesthetic vs base | "
         "ΔDINO vs base | ΔLPIPS vs protocol | Δaesthetic vs protocol |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for m in ("anyflow", "rcm", "ltx"):
        _, B = load(h(m, "base"))
        rows = {"protocol": describe(m, PROTO[m], B), "fbcache": describe(m, "d7_fb", B)}
        if f"teacache/{m}" in tune:
            rows["teacache"] = describe(m, tea_run(m, tune)[0], B)
        P = rows["protocol"]
        for name, r in rows.items():
            r["d_lpips"] = None if name == "protocol" else vs(r, P, "base_lpips")
            r["d_aes"] = None if name == "protocol" else vs(r, P, "aesthetic")
            lp = r["lpips"]
            L.append(f"| {m} | {name} | {r['run']} | {r['n']} | {r['calls']:.2f} | {r['skip_hist']} | "
                     f"{lp[0]:.3f} [{lp[1]:.3f}, {lp[2]:.3f}] | {f(r['aesthetic'])} | {f(r['dino_consistency'])} | "
                     f"{f(r['d_lpips'])} | {f(r['d_aes'])} |")
        res[m] = rows
    a, b, c = res["ltx"]["fbcache"], res["rcm"]["fbcache"], res["anyflow"]["fbcache"]
    pa = res["ltx"]["protocol"]["lpips"][0]
    d7a = (frac_skipping(a, {1, 2, 3}) >= 0.5 and a["lpips"][0] >= 5 * pa
           and a["d_lpips"] is not None and a["d_lpips"][1] > 0)
    d7b = frac_skipping(b, {3}) >= 0.5 and b["d_aes"] is not None and b["d_aes"][0] < -1.0 and b["d_aes"][2] < 0
    d7c = (frac_skipping(c, {2}) >= 0.5 and c["d_lpips"] is not None and abs(c["d_lpips"][0]) <= 0.03
           and c["d_aes"] is not None and c["d_aes"][1] <= 0 <= c["d_aes"][2])
    L += ["",
          f"- D7a (LTX: FBCache skips one of calls 1-3 in >= 50% of videos [{frac_skipping(a, {1, 2, 3}):.2f}], "
          f"LPIPS >= 5x protocol [{a['lpips'][0]:.3f} vs {pa:.3f}], paired CI excludes 0): **{'holds' if d7a else 'fails'}**",
          f"- D7b (rCM: FBCache skips call 3 in >= 50% [{frac_skipping(b, {3}):.2f}], aesthetic vs protocol < -1.0 with "
          f"CI excluding 0 [{f(b['d_aes'])}]): **{'holds' if d7b else 'fails'}**",
          f"- D7c (AnyFlow: FBCache skips call 2 in >= 50% [{frac_skipping(c, {2}):.2f}], |ΔLPIPS vs protocol| <= 0.03 "
          f"[{f(c['d_lpips'])}], aesthetic CI vs protocol includes 0 [{f(c['d_aes'])}]): **{'holds' if d7c else 'fails'}**",
          "- TeaCache: reported without a prediction.",
          "- complete runs: " + ", ".join(f"{m}/{n}={r['n']}" for m, rows in res.items() for n, r in rows.items())]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
