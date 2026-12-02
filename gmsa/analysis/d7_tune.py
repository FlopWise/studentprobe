"""D7 threshold tuning (registered in reports/phase4_prereg.md): pick each cache's threshold on the tuning prompts.
Input: always-compute keep_log runs runs/p2/{m}/d7tune/{fb_log,tea_log} (seed 0, 8 tuning prompts).
  FBCache: candidates = midpoints between consecutive sorted indicator values; per video, call k >= 1 is skipped if its
    indicator < tau and the previous call was computed (a call after a skip is assumed computed);
    tau* = the candidate whose mean number of skipped calls per video is closest to 1 (ties: smaller tau).
  TeaCache: the official accumulate-and-reset rule is replayed on the logged (rescaled) indicators;
    tau* = the smallest candidate (midpoints between consecutive sorted indicator values) at which every video skips
    exactly one call. The indicator depends only on the timestep, so all videos share one schedule.
  python -m gmsa.analysis.d7_tune [--out runs/summaries/d7_tune.md]"""
import argparse, json, os

import numpy as np

MODELS = {"fbcache": ("anyflow", "rcm", "ltx"), "teacache": ("anyflow", "rcm")}
RUN = {"fbcache": "fb_log", "teacache": "tea_log"}


def logs(model, method):
    """Per video: list of (step, indicator or None) for branch-0 calls of the first segment, in call order."""
    path = os.path.join("runs", "p2", model, "d7tune", RUN[method], "samples.jsonl")
    out = {}
    for line in open(path):
        r = json.loads(line)
        assert all(c["seg"] == 0 for c in r["method"]["log"]), "one trajectory per video expected"
        calls = [c for c in r["method"]["log"] if c["branch"] == 0]
        assert all(c["computed"] for c in calls), "stage-1 runs must compute every call"
        out[(r["pid"], r["seed"])] = [(c["step"], c.get("ind")) for c in calls]
    return out


def fb_skips(seq, tau):
    skipped, prev_computed = [], True
    for step, ind in seq:
        if step >= 1 and ind is not None and prev_computed and ind < tau:
            skipped.append(step)
            prev_computed = False
        else:
            prev_computed = True
    return skipped


def tea_skips(seq, tau):
    """Replay of TeaCache.decide: calls without an indicator (first ret_steps / last cutoff) compute and reset."""
    skipped, acc = [], 0.0
    for step, ind in seq:
        if ind is None:
            acc = 0.0
            continue
        acc += ind
        if acc < tau:
            skipped.append(step)
        else:
            acc = 0.0
    return skipped


def candidates(L):
    v = sorted({ind for seq in L.values() for _, ind in seq if ind is not None})
    return [(a + b) / 2 for a, b in zip(v, v[1:])] + [v[-1] + abs(v[-1]) + 1e-6], v


def tune_fb(L):
    cands, _ = candidates(L)
    best = None
    for tau in cands:
        m = np.mean([len(fb_skips(s, tau)) for s in L.values()])
        key = (abs(m - 1), tau)
        if best is None or key < best[0]:
            best = (key, tau, m)
    _, tau, m = best
    return tau, m


def tune_tea(L):
    cands, _ = candidates(L)
    for tau in cands:
        if all(len(tea_skips(s, tau)) == 1 for s in L.values()):
            return tau, 1.0
    raise RuntimeError("no TeaCache threshold skips exactly one call in every video")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d7_tune.md"))
    args = ap.parse_args()
    res, md = {}, ["# D7 threshold tuning (tuning prompts, seed 0; rule registered in reports/phase4_prereg.md)", ""]
    for method, models in MODELS.items():
        for m in models:
            L = logs(m, method)
            tau, mean = (tune_fb if method == "fbcache" else tune_tea)(L)
            sk = fb_skips if method == "fbcache" else tea_skips
            pos = {}
            for s in L.values():
                for k in sk(s, tau):
                    pos[k] = pos.get(k, 0) + 1
            per_step = {}
            for s in L.values():
                for step, ind in s:
                    if ind is not None:
                        per_step.setdefault(step, []).append(ind)
            res[f"{method}/{m}"] = {"tau": tau, "sim_mean_skips": float(mean), "sim_skip_positions": pos,
                                    "n_videos": len(L),
                                    "ind_mean_per_call": {k: float(np.mean(v)) for k, v in sorted(per_step.items())}}
            md.append(f"- {method} / {m}: tau* = {tau:.6g}; simulated mean skips per video {mean:.3f}; "
                      f"skipped calls {dict(sorted(pos.items()))} over {len(L)} videos; mean indicator per call "
                      + ", ".join(f"{k}: {np.mean(v):.4g}" for k, v in sorted(per_step.items())))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(args.out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
