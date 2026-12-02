"""D17 and D18 scorer (registered in reports/phase4_prereg.md). Thresholds are copied from the registrations and must not be edited.
All runs on one H100 NVL. Paired by (prompt, seed), cluster bootstrap over prompts, 2000 resamples, seed 0. Missing inputs are "pending".
fis means our reimplementation of FIS-DiT, in the residual reading.
  python -m gmsa.analysis.d17_gap [--out runs/summaries/d17_gap.md]     (cwd: the dir that holds runs/p2)
  python -m gmsa.analysis.d17_gap --choose                              (the planner's plans, as "model budget plan" lines)
"""
import argparse, itertools, json, math, os

import numpy as np

from gmsa.analysis.summarize import boot, load
from gmsa.methods.fis import frame_fraction

P = os.path.join("runs", "p2")
MODELS = ("wan22_4s", "anyflow", "rcm")
BLOCKS = {"wan22_4s": 40, "anyflow": 30, "rcm": 30}
F = 21
BUDGETS = (1.3, 1.6, 2.0)
QUAL = ("aesthetic", "dino_consistency", "clip_t", "motion")
VB = ("imaging_quality", "motion_smoothness", "temporal_flickering")
N_BOOT, N_TUNE, N_HELD = 2000, 8, 66
SINGLES = [tuple(n if i == k else 1 for i in range(4)) for n in (3, 5) for k in range(4)] + \
          [tuple(0 if i == k else 1 for i in range(4)) for k in (1, 2, 3)]
name = lambda p: "p_" + "".join(map(str, p))
f3 = lambda v: "pending" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
f4 = lambda v: "pending" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
verdict = lambda ok: "**holds**" if ok else "**fails**"


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def lat(m, tag=""):
    return jload(os.path.join(P, "latency_h100", f"{m}{tag}.json"))


def speed(m, r):
    d = jload(os.path.join(P, m, "speed17", r, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    out = {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}
    out.update(e2e_std=s["e2e"]["std"], peak=s.get("peak_mem_gb"))
    return out


def run(m, kind, r, n):
    path = os.path.join(P, m, kind, r)
    _, R = load(path)
    need = ("aesthetic",) if r == "base" else ("aesthetic", "base_lpips")
    if sum(all(k in x for k in need) for x in R.values()) < n:
        return None
    p = os.path.join(path, "vbench.jsonl")
    if os.path.exists(p):
        for line in open(p):
            x = json.loads(line)
            if (x["pid"], x["seed"]) in R:
                R[(x["pid"], x["seed"])].update({k: x[k] for k in VB})
    return R


def ci(d, g):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=g)
    return float(np.mean(d)), float(lo), float(hi)


def paired(A, B, key):
    if not A or not B:
        return None
    kk = sorted(x for x in A if x in B and key in A[x] and key in B[x])
    return ci([A[x][key] - B[x][key] for x in kk], [x[0] for x in kk]) if kk else None


def own(A):
    kk = sorted(x for x in A if "base_lpips" in A[x])
    return ci([A[x]["base_lpips"] for x in kk], [x[0] for x in kk])


def tune_cost(m, r):
    R = run(m, "d17t", r, N_TUNE)
    return own(R)[0] if R else None


def dit_fraction(m, plan, share):
    """DiT time of a plan relative to full calls: self-attention quadratic in frames, the rest linear; head and tail in full."""
    a = share["attn_self"] / share["dit"]
    B, S = BLOCKS[m], BLOCKS[m] - 3
    tot = 0.0
    for n in plan:
        if n == 1:
            tot += 1
        elif n >= 2:
            x = frame_fraction(F, n, S)
            tot += (B - S + S * (a * x * x + (1 - a) * x)) / B
    return tot / len(plan)


def pred_speed(m, plan, share):
    return 1 / (1 - share["dit"] + share["dit"] * dit_fraction(m, plan, share))


def single_costs(m):
    out = {}
    for p in SINGLES:
        c = tune_cost(m, name(p))
        if c is None:
            return None
        out[p] = c
    return out


def predict(plan, S, mode="quadrature"):
    parts = []
    for k, n in enumerate(plan):
        if n != 1:
            parts.append(S[tuple(n if i == k else 1 for i in range(4))])
    if mode == "sum":
        return sum(parts)
    return math.sqrt(sum(x * x for x in parts))


def choose(m):
    """The planner: for each budget, the plan with the lowest predicted drift whose predicted speedup reaches it. The last call stays full: reuse
    there lowered quality on three students (D5, D8, D16), and frame sparsity there left block artifacts on Wan2.2 (D18 stage V). No reuse at the first."""
    S, L = single_costs(m), lat(m)
    if not S or not L:
        return None
    plans = [p for p in itertools.product((1, 3, 5), (1, 3, 5, 0), (1, 3, 5, 0), (1,)) if p != (1, 1, 1, 1)]
    out = {}
    for b in BUDGETS:
        ok = [p for p in plans if pred_speed(m, p, L["share"]) >= b]
        if ok:
            out[b] = min(ok, key=lambda p: (predict(p, S), p))
    return out


def rank(v):
    return np.argsort(np.argsort(v))


def score(m, L):
    L += [f"## {m}", ""]
    la = lat(m)
    b = speed(m, "base")
    B = run(m, "d17", "base", N_HELD)
    if la:
        L.append("- latency probe: " + ", ".join(f"{k} {v:.1%}" for k, v in la["share"].items()) + f"; e2e {la['summary']['e2e']['mean']:.2f} s")
    rows = ["p_3331", "p_1333", "p_1331", "tae", "stack", "plan20_stack", "grid2", "p_5551", "grid2_075", "grid2_05", "grid2_025"]
    plans = choose(m) or {}
    rows += [name(p) for p in plans.values() if name(p) not in rows]
    cols = QUAL + VB
    L += ["", "| held-out run | n | speed× | LPIPS→own | " + " | ".join(f"Δ{k}" for k in cols) + " |", "|---|---|---|---|" + "---|" * len(cols)]
    for r in rows:
        R, s = run(m, "d17", r, N_HELD), speed(m, r)
        sp = f"{b['e2e'] / s['e2e']:.3f}" if b and s else ""
        if R and B:
            L.append(f"| {r} | {len(R)} | {sp} | {f3(own(R))} | " + " | ".join((f4 if k in VB else f3)(paired(R, B, k)) for k in cols) + " |")
        elif s:
            L.append(f"| {r} | pending | {sp} |")
    F3, D1 = run(m, "d17", "p_3331", N_HELD), run(m, "d17", "p_1333", N_HELD)
    grids = {k: tune_cost("wan22_4s", k) for k in ("grid2_075", "grid2_05", "grid2_025")} if m == "wan22_4s" else {}
    g = (min((k for k in grids if grids[k] is not None), key=grids.get) if all(v is not None for v in grids.values()) else None) if m == "wan22_4s" else "grid2"
    G = run(m, "d17", g, N_HELD) if g else None
    if m == "wan22_4s":
        L.append("- grid2 sweep, tuning LPIPS→own: " + ", ".join(f"{k} {'pending' if v is None else format(v, '.3f')}" for k, v in grids.items()) + f"; chosen {g}")
        if la:
            for p, n in (((3, 3, 3, 1), 3), ((5, 5, 5, 1), 5)):
                s = speed(m, name(p))
                if b and s:
                    pr, me = pred_speed(m, p, la["share"]), b["e2e"] / s["e2e"]
                    L.append(f"- D17a (fis n={n} within 15%): predicted {pr:.3f}×, measured {me:.3f}×, error {abs(pr - me) / me:.1%} → {verdict(abs(pr - me) / me <= 0.15)}; within 5%: {abs(pr - me) / me <= 0.05}")
                else:
                    L.append(f"- D17a (n={n}): pending")
        d = paired(F3, G, "base_lpips")
        s3, sg = speed(m, "p_3331"), speed(m, g) if g else None
        spd = f"; speeds fis {b['e2e'] / s3['e2e']:.3f}×, grid2 {b['e2e'] / sg['e2e']:.3f}×, differ {abs(s3['e2e'] / sg['e2e'] - 1):.1%}" if b and s3 and sg else "; speeds pending"
        L.append(f"- D17b (fis n=3 − grid2 LPIPS→own CI > 0): {f3(d)}{spd} → " + (verdict(d[1] > 0) if d else "pending"))
        if F3 and B:
            bad = [k for k in ("aesthetic", "dino_consistency") + VB if (paired(F3, B, k) or (0, 0, 0))[2] < 0]
            L.append(f"- D17c (fis n=3: at most one of five scores below 0): {bad} → {verdict(len(bad) <= 1)}" if all(k in next(iter(F3.values())) for k in VB) else "- D17c: pending VBench")
        if G and B:
            a, di = paired(G, B, "aesthetic"), paired(G, B, "dino_consistency")
            L.append(f"- D17d (grid2 lowers aesthetic or DINO): {f3(a)}, {f3(di)} → {verdict(a[2] < 0 or di[2] < 0)}")
        l720 = lat(m, "_720p")
        if l720:
            sh = l720["share"]
            s0, s1 = speed(m, "base_720p"), speed(m, "p_3331_720p")
            me = s0["e2e"] / s1["e2e"] if s0 and s1 else None
            ok = sh["vae"] <= 0.16 and sh["attn_self"] >= 0.40 and me is not None and abs(1.77 - me) / me <= 0.15
            L.append(f"- D17h (720p: VAE ≤ 16%, self-attention ≥ 40%, fis n=3 within 15% of 1.77×): VAE {sh['vae']:.1%}, attention {sh['attn_self']:.1%}, fis {me if me is None else round(me, 3)}× → " + (verdict(ok) if me else "pending"))
    Tq = run(m, "d17", "tae", N_HELD)
    st = speed(m, "tae")
    if m in ("anyflow", "rcm", "wan22_4s") and b and st:
        me = b["e2e"] / st["e2e"]
        ok = me >= 1.4 if m != "wan22_4s" else me <= 1.25
        L.append(f"- D17e (tae e2e {'≥ 1.4×' if m != 'wan22_4s' else '≤ 1.25×'}): {me:.3f}× → {verdict(ok)}")
    if Tq and B and "imaging_quality" in next(iter(Tq.values())):
        d = paired(Tq, B, "imaging_quality")
        L.append(f"- D17f (tae lowers imaging quality, CI < 0): {f4(d)} → {verdict(d[2] < 0)}")
    if m in ("wan22_4s", "anyflow"):
        c, sk, ta, stk = speed(m, "compiled_int8" if m == "wan22_4s" else "compiled"), speed(m, "skip2"), st, speed(m, "stack")
        if b and c and ta and stk:
            dit = b["dit"] * 3 / 4 / (b["dit"] / c["dit"])
            pr = b["e2e"] / (b["text"] + b["other"] + ta["vae"] + dit)
            me = b["e2e"] / stk["e2e"]
            L.append(f"- D17g (stack within 15%): predicted {pr:.3f}×, measured {me:.3f}×, error {abs(pr - me) / me:.1%} → {verdict(abs(pr - me) / me <= 0.15)}; within 5%: {abs(pr - me) / me <= 0.05}")
        else:
            L.append("- D17g: pending")
    # D18
    d = paired(D1, F3, "base_lpips")
    L.append(f"- D18b (dense first − dense last, LPIPS→own CI < 0): {f3(d)} → " + (verdict(d[2] < 0) if d else "pending"))
    for k in ("aesthetic", "dino_consistency"):
        L.append(f"  - {k}, dense first − dense last (reported): {f3(paired(D1, F3, k))}")
    S = single_costs(m)
    if S:
        rowsv, q, a, me = [], [], [], []
        for p in [(3, 3, 3, 1), (1, 3, 3, 3)] + VAL:
            c = tune_cost(m, name(p))
            if c is None:
                continue
            q.append(predict(p, S)), a.append(predict(p, S, "sum")), me.append(c)
            rowsv.append(f"{name(p)} {q[-1]:.3f}/{c:.3f}")
        if len(me) == 2 + len(VAL):
            q, a, me = map(np.array, (q, a, me))
            eq, ea = float(np.median(np.abs(q - me) / me)), float(np.median(np.abs(a - me) / me))
            rho = float(np.corrcoef(rank(q), rank(me))[0, 1])
            L.append(f"- D18c (quadrature: median error ≤ 20%, Spearman ≥ 0.8, better than sum): median {eq:.1%}, Spearman {rho:.2f}, sum's median {ea:.1%} → {verdict(eq <= 0.20 and rho >= 0.8 and eq < ea)}")
            L.append("  - predicted/measured: " + ", ".join(rowsv))
        else:
            L.append("- D18c: pending")
    if plans and la:
        errs, drift = [], []
        for bud, p in plans.items():
            s, R = speed(m, name(p)), run(m, "d17", name(p), N_HELD)
            ps, pd = pred_speed(m, p, la["share"]), predict(p, S)
            line = f"  - budget {bud}×: {name(p)}, predicted {ps:.3f}× and LPIPS {pd:.3f}"
            if s and b:
                me = b["e2e"] / s["e2e"]
                errs.append(abs(ps - me) / me)
                line += f"; measured {me:.3f}×"
            if R:
                drift.append(abs(pd - own(R)[0]) / own(R)[0])
                line += f", LPIPS {own(R)[0]:.3f}"
            L.append(line)
        if len(errs) == len(plans) and len(drift) == len(plans):
            L.append(f"- D18d-1 (speed within 5% at every budget; median drift error ≤ 25%): max {max(errs):.1%}, median {float(np.median(drift)):.1%} → {verdict(max(errs) <= 0.05 and float(np.median(drift)) <= 0.25)}")
        p16 = plans.get(1.6)
        if p16:
            Rp = run(m, "d17", name(p16), N_HELD)
            parts = []
            ok = bool(Rp)
            for tag, X, r in (("fis n=3", F3, "p_3331"), ("grid2", G, g)):
                dd = paired(Rp, X, "base_lpips") if Rp and name(p16) != r else None
                parts.append(f"{tag} {f3(dd)}" if dd else f"{tag} pending or same plan")
                ok = ok and dd is not None and dd[2] < 0
            L.append(f"- D18d-2 (planner at 1.6× drifts less than both, CI < 0): " + "; ".join(parts) + " → " + (verdict(ok) if Rp else "pending"))
    if m in ("wan22_4s", "anyflow"):
        ss = speed(m, "plan20_stack")
        if ss and b:
            L.append(f"- D18e (planner's top budget + tae + compile ≥ 2.5× e2e): {b['e2e'] / ss['e2e']:.3f}× → {verdict(b['e2e'] / ss['e2e'] >= 2.5)}")
        else:
            L.append("- D18e: pending")
    L.append("")


def headroom(L):
    L += ["## D18a: per-video adaptivity headroom", ""]
    R = {k: run("wan22_4s", "d17", k, N_HELD) for k in ("grid2_075", "grid2_05", "grid2_025")}
    if all(R.values()):
        kk = sorted(set.intersection(*[set(v) for v in R.values()]))
        A = np.array([[R[n][x]["base_lpips"] for n in R] for x in kk])
        fixed, orc = A.mean(0).min(), A.min(1).mean()
        L.append(f"- Wan2.2, among three two-call grids: fixed best {fixed:.3f}, per-video oracle {orc:.3f}, gain {1 - orc / fixed:.1%}; wins {np.bincount(A.argmin(1), minlength=3).tolist()} → {verdict(1 - orc / fixed <= 0.10)} (≤ 10%)")
    else:
        L.append("- D18a: pending")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d17_gap.md"))
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    if args.choose:
        for m in MODELS:
            for b, p in (choose(m) or {}).items():
                print(m, b, ",".join(map(str, p)))
        return
    L = ["# D17 and D18: closing the gaps; compute allocation on students", "", "One H100 NVL. fis = our reimplementation of FIS-DiT, residual reading.", ""]
    for m in MODELS:
        score(m, L)
    headroom(L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


VAL = []  # the validation plans, filled below from the registered seed


def _val():
    import random
    plans = [p for p in itertools.product((1, 3, 5), (1, 3, 5, 0), (1, 3, 5, 0), (1, 3, 5)) if p != (1, 1, 1, 1)]
    pool = [p for p in plans if p not in SINGLES and p not in ((3, 3, 3, 1), (1, 3, 3, 3))]
    return random.Random(0).sample(pool, 8)


VAL = _val()

if __name__ == "__main__":
    main()
