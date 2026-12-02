"""D9 scorer (registered in reports/phase4_prereg.md): held-out scale, rCM on Wan2.1-14B (model key rcm14).
Inputs: runs/p2/latency/rcm14.json; runs/p2/rcm14/speed/*; runs/p2/rcm14/t/{base,reuse_s1..3};
runs/p2/rcm14/d7tune/fb_log; runs/p2/rcm14/h/{base,d9_skip1..3,sparse_d0.2_w1,grid_drop2,compiled};
machine check runs/p2/rcm/speed/{base,base_s15}. Thresholds are copied from the registration and must not be edited.
Paired by (prompt, seed), cluster bootstrap over prompts, 2000 resamples, seed 0. Missing inputs are "pending".
  python -m gmsa.analysis.d9_scale [--out runs/summaries/d9_scale.md]"""
import argparse, json, os

import numpy as np

from gmsa.analysis.d7_tune import fb_skips, logs, tune_fb
from gmsa.analysis.summarize import boot, load

P = os.path.join("runs", "p2")
M = "rcm14"
N_BOOT = 2000
QUAL = ("aesthetic", "dino_consistency", "clip_t", "motion")


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def speed(run, model=M):
    d = jload(os.path.join(P, model, "speed", run, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    out = {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}
    out.update(e2e_std=s["e2e"]["std"], peak=s.get("peak_mem_gb"), n=s["n_valid"])
    return out


def run(kind, name, n):
    """metrics of a finished run (None unless every expected video is scored)."""
    _, R = load(os.path.join(P, M, kind, name))
    need = ("aesthetic",) if name == "base" else ("aesthetic", "base_lpips")
    return R if sum(all(k in r for k in need) for r in R.values()) >= n else None


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def paired(A, B, key):
    kk = sorted(x for x in A if x in B and key in A[x] and key in B[x])
    return ci([A[x][key] - B[x][key] for x in kk], [x[0] for x in kk])


def own(A):
    kk = sorted(x for x in A if "base_lpips" in A[x])
    return ci([A[x]["base_lpips"] for x in kk], [x[0] for x in kk])


f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
verdict = lambda ok: "**holds**" if ok else "**fails**"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d9_scale.md"))
    args = ap.parse_args()
    L = ["# D9: held-out scale, rCM Wan2.1-14B (rcm14)", ""]

    # ---- system: latency probe, timing runs (D9a-d)
    lat = jload(os.path.join(P, "latency", f"{M}.json"))
    b, c, q = speed("base"), speed("compiled"), speed("compiled_int8dq")
    L.append("## System (D9a-d)")
    if lat:
        sh, kern = lat["share"], lat["kernel"]
        L.append("- latency probe shares: " + ", ".join(f"{k} {v:.1%}" for k, v in sh.items())
                 + f"; e2e {lat['summary']['e2e']['mean']:.2f} s; self-attn shape {kern.get('shape')}")
        L.append(f"- D9a (VAE share ≤ 15%): {sh['vae']:.1%} → {verdict(sh['vae'] <= 0.15)}")
        k2 = kern.get("speedup0.2", float("nan"))
        L.append("- kernel speedups: " + ", ".join(f"{k} {v:.2f}" for k, v in kern.items() if k.startswith("speedup")))
        L.append(f"- D9c (kernel speedup at 0.2 ≥ 2.5×): {k2:.2f}× → {verdict(k2 >= 2.5)}")
    else:
        L += ["- D9a, D9c: pending (latency probe)"]
    if c and q:
        r = c["dit"] / q["dit"]
        L.append(f"- D9b (compiled INT8 DiT ≥ 1.10× over compiled bf16): {r:.3f}× "
                 f"(DiT {c['dit']:.2f} → {q['dit']:.2f} s; e2e {c['e2e']:.2f} → {q['e2e']:.2f} s) → {verdict(r >= 1.10)}")
        if lat:     # descriptive: INT8 acts on the linear layers; attention stays bf16 SDPA in both runs
            att = lat["summary"]["attn_self"]["mean"] + lat["summary"]["attn_cross"]["mean"]
            L.append(f"  - non-attention DiT time, compiled bf16 → INT8 (attention from the eager probe): "
                     f"{c['dit'] - att:.2f} → {q['dit'] - att:.2f} s ({(c['dit'] - att) / (q['dit'] - att):.2f}×)")
    else:
        L.append("- D9b: pending (compiled / compiled_int8dq timing)")
    rows, errs = [], []
    if b and lat:
        for name, kind, par in (("reuse_013", "step", 3 / 4), ("grid_drop2", "step", 3 / 4),
                                ("sparse_d0.2_w1", "sparse", 1 / 4)):
            s = speed(name)
            if not s:
                rows.append(f"| {name} | pending | | |")
                continue
            if kind == "step":
                f = b["dit"] / b["e2e"]
                pred = 1 / ((1 - f) + f * par)
            else:
                f, sk = lat["share"]["attn_self"], lat["kernel"]["speedup0.2"]
                pred = 1 / ((1 - f) + f * (par + (1 - par) / sk))
            meas = b["e2e"] / s["e2e"]
            errs.append(abs(pred - meas) / meas)
            rows.append(f"| {name} | {pred:.3f} | {meas:.3f} | {errs[-1] * 100:.1f}% |")
    L += ["", "| run | predicted e2e× | measured e2e× | error |", "|---|---|---|---|"] + (rows or ["| pending | | | |"])
    if len(errs) == 3:
        L.append(f"- D9d (all within 15%): {verdict(max(errs) <= 0.15)}; all within 5%: {max(errs) <= 0.05}")
    else:
        L.append("- D9d: pending")
    L += ["", "| timing run | e2e (s) | std | DiT (s) | VAE (s) | text (s) | peak GB | n |", "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "compiled", "compiled_int8dq", "reuse_013", "grid_drop2", "sparse_d0.2_w1"):
        s = speed(name)
        L.append(f"| {name} | " + (f"{s['e2e']:.2f} | {s['e2e_std']:.2f} | {s['dit']:.2f} | {s['vae']:.2f} | "
                                    f"{s['text']:.2f} | {s['peak']:.1f} | {s['n']} |" if s else "pending | | | | | | |"))
    m16, m15 = speed("base", "rcm"), speed("base_s15", "rcm")
    if m16 and m15:
        L.append(f"- machine check, rCM-1.3B base: 16-server GPU 7 {m16['e2e']:.2f} s (DiT {m16['dit']:.2f}, VAE "
                 f"{m16['vae']:.2f}); 15-server GPU 7 {m15['e2e']:.2f} s (DiT {m15['dit']:.2f}, VAE {m15['vae']:.2f}); "
                 f"ratio {m15['e2e'] / m16['e2e']:.3f}")

    # ---- step: tuning sweep, held-out, FBCache (D9e-h)
    L += ["", "## Step axis (D9e-h)"]
    tune = {k: run("t", f"reuse_s{k}", 8) for k in (1, 2, 3)}
    chosen = None
    if all(tune.values()):
        cost = {k: float(np.mean([r["base_lpips"] for r in R.values()])) for k, R in tune.items()}
        chosen, worst = min(cost, key=cost.get), max(cost, key=cost.get)
        L.append("- tuning skip cost (LPIPS→own, 8 prompts): " + ", ".join(f"k{k} {v:.3f}" for k, v in cost.items())
                 + f" (rCM-1.3B: k1 0.404, k2 0.311, k3 0.586)")
        L.append(f"- D9e (cheapest call 2, costliest call 3): cheapest {chosen}, costliest {worst} → "
                 f"{verdict(chosen == 2 and worst == 3)}")
    else:
        L.append("- D9e: pending (tuning runs)")
    H = {k: run("h", f"d9_skip{k}", 66) for k in (1, 2, 3)}
    B = run("h", "base", 66)
    if chosen and all(H.values()) and B:
        L += ["", "| held-out run | n | LPIPS→own | " + " | ".join(f"Δ{k} vs base" for k in QUAL) + " |",
              "|---|---|---|" + "---|" * len(QUAL)]
        extra = [("sparse_d0.2_w1", run("h", "sparse_d0.2_w1", 66)), ("grid_drop2", run("h", "grid_drop2", 66)),
                 ("compiled", run("h", "compiled", 66))]
        for name, R in [(f"d9_skip{k}", H[k]) for k in (1, 2, 3)] + extra:
            if R is None:
                L.append(f"| {name} | pending |")
                continue
            L.append(f"| {name} | {len(R)} | {f3(own(R))} | " + " | ".join(f3(paired(R, B, k)) for k in QUAL) + " |")
        means = {k: own(H[k])[0] for k in H}
        ok = min(means, key=means.get) == chosen
        parts = []
        for k in H:
            if k == chosen:
                continue
            d = paired(H[k], H[chosen], "base_lpips")
            parts.append(f"k{k} − k{chosen} {f3(d)}")
            ok &= d[1] > 0 or d[0] < 0.01
        L.append(f"- D9f (chosen call k{chosen} lowest held-out LPIPS→own; others CI > 0 or mean < 0.01): "
                 + "; ".join(parts) + f" → {verdict(ok)}")
        a3, ac = paired(H[3], B, "aesthetic"), paired(H[chosen], B, "aesthetic")
        L.append(f"- D9g (skip 3 Δaesthetic CI < 0 [{f3(a3)}]; chosen k{chosen} CI includes 0 or above "
                 f"[{f3(ac)}]) → {verdict(a3[2] < 0 and ac[2] >= 0)}")
    else:
        L.append("- D9f, D9g: pending (held-out runs)")
    try:
        lg = logs(M, "fbcache")
    except FileNotFoundError:
        lg = None
    if lg and len(lg) == 8:
        tau, m = tune_fb(lg)
        pos = [s for seq in lg.values() for s in fb_skips(seq, tau)]
        n3 = sum(1 for seq in lg.values() if 3 in fb_skips(seq, tau))
        ind = {k: float(np.mean([i for seq in lg.values() for s, i in seq if s == k and i is not None]))
               for k in (1, 2, 3)}
        L.append(f"- FBCache (D7 rule): tau* {tau:.4g}, simulated mean skips {m:.2f}, skipped calls "
                 f"{ {k: pos.count(k) for k in sorted(set(pos))} }; mean indicator per call "
                 + ", ".join(f"{k}: {v:.4g}" for k, v in ind.items()) + " (rCM-1.3B: 1.262, 1.198, 1.092)")
        L.append(f"- D9h (tuned FBCache skips call 3 in ≥ 5/8 tuning videos): {n3}/8 → {verdict(n3 >= 5)}")
    else:
        L.append("- D9h: pending (d7tune/fb_log)")

    # ---- spatial (D9i)
    L += ["", "## Sparse attention vs one call fewer (D9i)"]
    S, G = run("h", "sparse_d0.2_w1", 66), run("h", "grid_drop2", 66)
    if S and G:
        d = paired(S, G, "base_lpips")
        sp = [speed(n) for n in ("sparse_d0.2_w1", "grid_drop2")]
        spd = (f"; measured e2e speedups sparse {b['e2e'] / sp[0]['e2e']:.3f}×, one call fewer "
               f"{b['e2e'] / sp[1]['e2e']:.3f}×" if b and all(sp) else "; speedups pending")
        L.append(f"- D9i (sparse − grid_drop2 LPIPS→own CI > 0): LPIPS sparse {own(S)[0]:.3f}, drop {own(G)[0]:.3f}, "
                 f"paired {f3(d)} (rCM-1.3B held-out +0.118 [0.109, 0.126]){spd} → {verdict(d[1] > 0)}")
    else:
        L.append("- D9i: pending (held-out sparse / grid_drop2)")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
