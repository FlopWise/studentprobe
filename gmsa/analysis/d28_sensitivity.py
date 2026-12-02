"""D28 scorer (registered in reports/phase4_prereg.md, amendment of 11-06; committed before stage T was scored).
Thresholds are copied from the registration and must not be edited. Paired by (prompt, seed), cluster bootstrap over
prompts, 2000 resamples, seed 0. Missing inputs are "pending".
Stage T: fidelity cost per skip position, S4 gains and weights, ranking of the plain and weighted indicators (D28a),
tau* by gmsa/analysis/d7_tune.py's rules on the weighted logs (runs/summaries/d28_t.json).
Stage H: D28b-d.
  python -m gmsa.analysis.d28_sensitivity [--stage t|h]     (cwd: the dir that holds runs/p2)
"""
import argparse, itertools, json, os

import numpy as np

from gmsa.analysis.d7_tune import fb_skips, tea_skips, tune_fb, tune_tea
from gmsa.analysis.d17_gap import N_HELD, N_TUNE, P, f3, own, paired, verdict
from gmsa.analysis.summarize import load

STEPS = {"anyflow": 4, "rcm": 4, "klein": 4, "ltx": 7}
PROTOCOL = {"anyflow": "skip2", "rcm": "skip2", "ltx": "skip6"}
FB_STUDENTS = ("anyflow", "rcm", "ltx")


def mean_key(path, key, n):
    _, R = load(path)
    v = [r[key] for r in R.values() if key in r]
    return float(np.mean(v)) if len(v) >= n else None


def logs(m, run, n=N_TUNE):
    p = os.path.join(P, m, "d28t", run, "samples.jsonl")
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        calls = [c for c in r["method"]["log"] if c["branch"] == 0 and c["seg"] == 0]
        out[(r["pid"], r["seed"])] = [(c["step"], c.get("ind")) for c in calls]
    return out if len(out) >= n else None


def weighted(L, w):
    return {k: [(s, None if i is None else i * w[s]) for s, i in seq] for k, seq in L.items()}


def per_pos(L, positions):
    return {k: (float(np.mean([i for seq in L.values() for s, i in seq if s == k and i is not None]))
                if any(s == k and i is not None for seq in L.values() for s, i in seq) else None) for k in positions}


def concord(x, cost, positions):
    pairs = [(i, j) for i, j in itertools.combinations(positions, 2) if x[i] is not None and x[j] is not None]
    return sum(np.sign(x[i] - x[j]) == np.sign(cost[i] - cost[j]) for i, j in pairs), len(pairs)


def stage_t(L):
    L += ["## Stage T (8 tuning prompts, seed 0, B200)", ""]
    out, fbc, fbcw, tea = {}, {}, {}, {}
    for m, K in STEPS.items():
        pos = list(range(1, K))
        R = os.path.join(P, m, "d28t")
        cost = {k: mean_key(os.path.join(R, f"skip{k}"), "base_lpips", N_TUNE) for k in pos}
        gain = {k: mean_key(os.path.join(R, f"s4_k{k}"), "base_lpips", N_TUNE) for k in pos}
        if None in cost.values() or None in gain.values():
            L.append(f"- {m}: pending (costs {cost}, gains {gain})")
            continue
        gmax = max(gain.values())
        w = [1.0] + [gain[k] / gmax for k in pos]
        o = out[m] = {"cost": cost, "gain": gain, "w": w}
        L += [f"### {m}", "", "| call | fidelity cost | S4 gain | w | FBCache ind | FBCache-w | TeaCache ind | TeaCache-w |",
              "|---|---|---|---|---|---|---|---|"]
        fb, tl = logs(m, "fb_log"), logs(m, "tea_log") if m in ("anyflow", "rcm") else None
        fx = per_pos(fb, pos) if fb else {k: None for k in pos}
        fxw = per_pos(weighted(fb, w), pos) if fb else {k: None for k in pos}
        tx = per_pos(tl, pos) if tl else {k: None for k in pos}
        txw = per_pos(weighted(tl, w), pos) if tl else {k: None for k in pos}
        g = lambda v: "–" if v is None else f"{v:.4f}"
        for k in pos:
            L.append(f"| {k} | {cost[k]:.4f} | {gain[k]:.4f} | {w[k]:.3f} | {g(fx[k])} | {g(fxw[k])} | {g(tx[k])} | {g(txw[k])} |")
        if fb:
            fbc[m], fbcw[m] = concord(fx, cost, pos), concord(fxw, cost, pos)
            tau, mean = tune_fb(weighted(fb, w))
            o["fbw_tau"], o["fbw_tune_mean"] = tau, mean
            o["fbw_pick"] = {f"{p}_s{s}": fb_skips(seq, tau) for (p, s), seq in weighted(fb, w).items()}
            L.append(f"- FBCache pairs: plain {fbc[m][0]}/{fbc[m][1]}, weighted {fbcw[m][0]}/{fbcw[m][1]}; "
                     f"FBCache-w tau* {tau:.5g} (simulated mean skips {mean:.2f})")
        if tl:
            tea[m] = concord(txw, cost, [1, 2])
            tau, _ = tune_tea(weighted(tl, w))
            picks = sorted({tuple(tea_skips(seq, tau)) for seq in weighted(tl, w).values()})
            o["teaw_tau"], o["teaw_picks"] = tau, picks
            L.append(f"- TeaCache-w (calls 1, 2) pair: {tea[m][0]}/{tea[m][1]}; tau* {tau:.5g}; skips {picks}")
        L.append("")
    if all(m in fbcw for m in STEPS):
        four = sum(fbcw[m][0] for m in ("anyflow", "rcm", "klein"))
        plain4 = sum(fbc[m][0] for m in ("anyflow", "rcm", "klein"))
        ok = four >= 8 and fbcw["ltx"][0] >= 13
        L += [f"- D28a, FBCache-w (≥ 8/9 over AnyFlow, rCM, klein and ≥ 13/15 on LTX): {four}/9, {fbcw['ltx'][0]}/15 → {verdict(ok)}",
              f"  - plain FBCache, same criterion: {plain4}/9, {fbc['ltx'][0]}/15"]
    if all(m in tea for m in ("anyflow", "rcm")):
        ok = all(tea[m][0] == tea[m][1] == 1 for m in ("anyflow", "rcm"))
        L.append(f"- D28a, TeaCache-w (pair of calls 1, 2 ordered on AnyFlow and rCM): {verdict(ok)}")
    os.makedirs(os.path.join("runs", "summaries"), exist_ok=True)
    prev = json.load(open(os.path.join("runs", "summaries", "d28_t.json"))) if os.path.exists(os.path.join("runs", "summaries", "d28_t.json")) else {}
    for m, o in out.items():
        o["fbw_tau_final"] = prev.get(m, {}).get("fbw_tau_final", o.get("fbw_tau"))
    json.dump(out, open(os.path.join("runs", "summaries", "d28_t.json"), "w"), indent=1, default=float)
    # verification (D7's rule): real mean skips at tau* on the tuning prompts
    for m in out:
        p = os.path.join(P, m, "d28t", "fbw_tau", "samples.jsonl")
        if os.path.exists(p):
            sk = [sum(1 for c in json.loads(l)["method"]["log"] if c["branch"] == 0 and not c["computed"]) for l in open(p)]
            L.append(f"- {m} FBCache-w verification at tau*: real mean skips {np.mean(sk):.2f} over {len(sk)} videos "
                     f"({'within' if abs(np.mean(sk) - 1) <= 0.25 else 'outside'} 1 ± 0.25)")
    L.append("")


def stage_h(L):
    L += ["## Stage H (66 held-out videos, B200)", ""]
    ok_b, bad_b, ok_c = 0, 0, []
    for m in FB_STUDENTS:
        R = os.path.join(P, m, "d28h")
        rs = {}
        for name in ("base", "fb", "fbw", PROTOCOL[m], "skip1", "skip3"):
            _, x = load(os.path.join(R, name))
            rs[name] = x if len(x) >= N_HELD else None
        if not (rs["fb"] and rs["fbw"] and rs[PROTOCOL[m]] and rs["base"]):
            L.append(f"- {m}: pending")
            continue
        L += [f"### {m}", "", "| run | LPIPS→own | Δaes vs base | ΔDINO | ΔCLIP | Δmotion |", "|---|---|---|---|---|---|"]
        for name, x in rs.items():
            if x and name != "base":
                L.append(f"| {name} | {f3(own(x))} | "
                         + " | ".join(f3(paired(x, rs['base'], k)) for k in ("aesthetic", "dino_consistency", "clip_t", "motion")) + " |")
        dl = paired(rs["fbw"], rs["fb"], "base_lpips")
        da = paired(rs["fbw"], rs["fb"], "aesthetic")
        rep = (dl and dl[2] < 0) or (da and da[1] > 0)
        ok_b += bool(rep)
        bad_b += bool(dl and dl[1] > 0)
        mw = np.mean([v["base_lpips"] for v in rs["fbw"].values() if "base_lpips" in v])
        mp = np.mean([v["base_lpips"] for v in rs[PROTOCOL[m]].values() if "base_lpips" in v])
        ok_c.append(abs(mw - mp) <= 0.02)
        L += ["", f"- FBCache-w − FBCache: LPIPS→own {f3(dl)}, aesthetic {f3(da)}; mean LPIPS FBCache-w {mw:.4f} vs protocol {mp:.4f}", ""]
    T = json.load(open(os.path.join("runs", "summaries", "d28_t.json"))) if os.path.exists(os.path.join("runs", "summaries", "d28_t.json")) else {}
    for m in ("anyflow", "rcm"):
        picks = T.get(m, {}).get("teaw_picks")
        if not picks:
            L.append(f"- TeaCache-w {m}: pending")
            continue
        L.append(f"- TeaCache-w {m}: fixed skips {picks} (its held-out result is that skip run)")
        if m == "anyflow":
            _, s1 = load(os.path.join(P, m, "d28h", "skip1"))
            pk = picks[0][0] if len(picks) == 1 and len(picks[0]) == 1 else None
            if pk and pk != 1:
                _, sp = load(os.path.join(P, m, "d28h", f"skip{pk}"))
                d = paired(sp, s1, "base_lpips") if len(sp) >= N_HELD and len(s1) >= N_HELD else None
                L.append(f"- D28d AnyFlow (picks call {pk} ≠ 1, LPIPS→own below skip1's, CI below 0): {f3(d)} → {verdict(bool(d and d[2] < 0))}")
            else:
                L.append(f"- D28d AnyFlow (picks a call other than 1): {verdict(False)}")
        else:
            c = T[m]["cost"]
            pk = picks[0][0] if len(picks) == 1 and len(picks[0]) == 1 else None
            ok = pk is not None and (pk == 2 or c[str(pk)] <= c["2"]) if isinstance(next(iter(c)), str) else pk is not None and (pk == 2 or c[pk] <= c[2])
            L.append(f"- D28d rCM (picks call 2 or a call with lower tuning cost): call {pk} → {verdict(ok)}")
    if len(ok_c) == len(FB_STUDENTS):
        L += [f"- D28b (repair on ≥ 2 of 3, no drift regression): {ok_b}/3 repaired, {bad_b} regressions → {verdict(ok_b >= 2 and bad_b == 0)}",
              f"- D28c (FBCache-w within 0.02 LPIPS of the protocol on all three): {verdict(all(ok_c))}"]
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["t", "h"], default="t")
    args = ap.parse_args()
    L = ["# D28: sensitivity-weighted caching", ""]
    (stage_t if args.stage == "t" else stage_h)(L)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join("runs", "summaries", f"d28_{args.stage}.md"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
