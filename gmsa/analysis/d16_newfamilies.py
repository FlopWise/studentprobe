"""D16 scorer (registered in reports/phase4_prereg.md): two families outside the paper's three, Wan2.2 A14B with lightx2v's
4-step LoRAs (wan22_4s) and HunyuanVideo-1.5 with LightX2V's 4-step DiT (hy15_4s). Thresholds are copied from the registration
and must not be edited. Paired by (prompt, seed), cluster bootstrap over prompts, 2000 resamples, seed 0. Missing inputs are
"pending".
  python -m gmsa.analysis.d16_newfamilies [--out runs/summaries/d16_newfamilies.md]    (cwd: the dir that holds runs/p2)
  python -m gmsa.analysis.d16_newfamilies --thresholds                                 (the D7 rule's tau* per model)
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.d7_tune import fb_skips, logs, tune_fb
from gmsa.analysis.summarize import boot, load

P = os.path.join("runs", "p2")
MODELS = ("wan22_4s", "hy15_4s")
N_BOOT = 2000
N_TUNE, N_HELD = 8, 66
QUAL = ("aesthetic", "dino_consistency", "clip_t", "motion")
VB = ("imaging_quality", "motion_smoothness", "temporal_flickering")
HELD = {"wan22_4s": ("base", "skip1", "skip2", "skip3", "fbcache", "sparse_d0.2_w1", "grid_drop"),
        "hy15_4s": ("base", "skip1", "skip2", "skip3", "fbcache")}


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def speed(m, run):
    d = jload(os.path.join(P, m, "speed", run, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    out = {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}
    out.update(e2e_std=s["e2e"]["std"], peak=s.get("peak_mem_gb"), n=s["n_valid"])
    return out


def run(m, kind, name, n):
    """Metrics of a finished run, with VBench's values when present (None unless every expected video is scored)."""
    path = os.path.join(P, m, kind, name)
    _, R = load(path)
    need = ("aesthetic",) if name == "base" else ("aesthetic", "base_lpips")
    if sum(all(k in r for k in need) for r in R.values()) < n:
        return None
    p = os.path.join(path, "vbench.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            if (r["pid"], r["seed"]) in R:
                R[(r["pid"], r["seed"])].update({k: r[k] for k in VB})
    return R


def ci(d, pids):
    lo, hi = boot(d, n=N_BOOT, seed=0, groups=pids)
    return float(np.mean(d)), float(lo), float(hi)


def paired(A, B, key):
    kk = sorted(x for x in A if x in B and key in A[x] and key in B[x])
    return ci([A[x][key] - B[x][key] for x in kk], [x[0] for x in kk]) if kk else None


def own(A):
    kk = sorted(x for x in A if "base_lpips" in A[x])
    return ci([A[x]["base_lpips"] for x in kk], [x[0] for x in kk])


f3 = lambda v: "pending" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
f4 = lambda v: "pending" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
verdict = lambda ok: "**holds**" if ok else "**fails**"


def fb_log(m):
    try:
        L = logs(m, "fbcache")
    except FileNotFoundError:
        return None
    return L if len(L) == N_TUNE else None


def score(m, L):
    L += [f"## {m}", ""]
    lat, b = jload(os.path.join(P, "latency", f"{m}.json")), speed(m, "base")
    if lat:
        sh, kern = lat["share"], lat["kernel"]
        L.append("- latency probe shares: " + ", ".join(f"{k} {v:.1%}" for k, v in sh.items())
                 + f"; e2e {lat['summary']['e2e']['mean']:.2f} s; self-attn shape {kern.get('shape')}")
        L.append("- kernel speedups: " + ", ".join(f"{k} {v:.2f}" for k, v in kern.items() if k.startswith("speedup")))
        if m == "wan22_4s":
            L.append(f"- D16a (VAE share ≤ 15%): {sh['vae']:.1%} → {verdict(sh['vae'] <= 0.15)}")
    else:
        L.append("- D16a: pending (latency probe)")

    rows, errs = [], []
    for k in (1, 2, 3):
        s = speed(m, f"skip{k}")
        if b and s:
            f = b["dit"] / b["e2e"]
            pred, meas = 1 / ((1 - f) + f * 3 / 4), b["e2e"] / s["e2e"]
            errs.append(abs(pred - meas) / meas)
            rows.append(f"| skip{k} | {pred:.3f} | {meas:.3f} | {errs[-1] * 100:.1f}% |")
    L += ["", "| run | predicted e2e× | measured e2e× | error |", "|---|---|---|---|"] + (rows or ["| pending | | | |"])
    L.append(f"- D16b (each within 5%): {verdict(max(errs) <= 0.05)}" if len(errs) == 3 else "- D16b: pending")
    L += ["", "| timing run | e2e (s) | std | DiT (s) | VAE (s) | text (s) | peak GB | n |", "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "skip1", "skip2", "skip3", "sparse_d0.2_w1", "grid_drop"):
        s = speed(m, name)
        if s:
            L.append(f"| {name} | {s['e2e']:.2f} | {s['e2e_std']:.2f} | {s['dit']:.2f} | {s['vae']:.2f} | {s['text']:.2f} | "
                     f"{s['peak']:.1f} | {s['n']} |")

    L.append("")
    tune = {k: run(m, "t", f"reuse_s{k}", N_TUNE) for k in (1, 2, 3)}
    chosen = None
    if all(tune.values()):
        cost = {k: own(R)[0] for k, R in tune.items()}
        chosen, worst = min(cost, key=cost.get), max(cost, key=cost.get)
        L.append("- tuning skip cost (LPIPS→own, 8 prompts): " + ", ".join(f"k{k} {v:.3f}" for k, v in cost.items()))
        L.append(f"- D16c (k1 costliest, cheapest k2 or k3): costliest k{worst}, cheapest k{chosen} → "
                 f"{verdict(worst == 1 and chosen in (2, 3))}")
    else:
        L.append("- D16c: pending (tuning runs)")

    H = {r: run(m, "h", r, N_HELD) for r in HELD[m]}
    B = H["base"]
    skips = {k: H[f"skip{k}"] for k in (1, 2, 3)}
    if B:
        cols = QUAL + VB
        L += ["", "| held-out run | n | LPIPS→own | " + " | ".join(f"Δ{k}" for k in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
        L.append("| base (mean) | " + f"{len(B)} | | " + " | ".join(
            f"{np.mean([r[k] for r in B.values()]):.4f}" if all(k in r for r in B.values()) else "pending" for k in cols) + " |")
        for r in HELD[m][1:]:
            if H[r] is None:
                L.append(f"| {r} | pending |")
                continue
            L.append(f"| {r} | {len(H[r])} | {f3(own(H[r]))} | "
                     + " | ".join((f4 if k in VB else f3)(paired(H[r], B, k)) for k in cols) + " |")
    if chosen and all(skips.values()) and B:
        means = {k: own(R)[0] for k, R in skips.items()}
        ok = min(means, key=means.get) == chosen
        parts = []
        for k in skips:
            if k != chosen:
                d = paired(skips[k], skips[chosen], "base_lpips")
                parts.append(f"k{k} − k{chosen} {f3(d)}")
                ok &= d[1] > 0 or d[0] < 0.01
        L.append(f"- D16d (chosen k{chosen} lowest held-out LPIPS→own; others CI > 0 or mean < 0.01): " + "; ".join(parts)
                 + f" → {verdict(ok)}")
        a = paired(skips[chosen], B, "aesthetic")
        L.append(f"- D16e (chosen k{chosen} does not lower aesthetics: CI includes 0 or above): {f3(a)} → {verdict(a[2] >= 0)}")
    else:
        L.append("- D16d, D16e: pending (held-out runs)")

    lg = fb_log(m)
    if lg:
        tau, sim = tune_fb(lg)
        pos = [s for seq in lg.values() for s in fb_skips(seq, tau)]
        ind = {k: float(np.mean([i for seq in lg.values() for s, i in seq if s == k and i is not None])) for k in (1, 2, 3)}
        L.append(f"- FBCache (D7 rule): tau* {tau:.6g}, simulated mean skips {sim:.2f}, skipped calls "
                 f"{ {k: pos.count(k) for k in sorted(set(pos))} }; mean indicator per call "
                 + ", ".join(f"k{k}: {v:.4g}" for k, v in ind.items()))
        if m == "wan22_4s":
            n2 = sum(1 for seq in lg.values() if 2 in fb_skips(seq, tau))
            L.append(f"- D16f (tuned FBCache skips k2 in fewer than 50% of tuning videos): {n2}/{N_TUNE} → {verdict(n2 < N_TUNE / 2)}")
        V = run(m, "t", "fbcache", N_TUNE)
        if V:
            s, _ = load(os.path.join(P, m, "t", "fbcache"))
            real = [sum(1 for c in r["method"]["pattern"] if c == ".") for r in s.values()]
            L.append(f"- verification at tau* on the tuning prompts: real mean skips {np.mean(real):.2f} (the D7 rule moves tau* once if "
                     f"it differs from 1 by more than 0.25)")
    else:
        L.append("- FBCache tuning: pending (d7tune/fb_log)" + ("; D16f pending" if m == "wan22_4s" else ""))
    if m == "hy15_4s":
        F = H["fbcache"]
        if F and chosen and skips[chosen]:
            d = paired(F, skips[chosen], "base_lpips")
            L.append(f"- D16g (held-out LPIPS→own, tuned FBCache − k{chosen}, mean ≤ 0.02): {f3(d)} → {verdict(d[0] <= 0.02)}")
        else:
            L.append("- D16g: pending")
    if m == "wan22_4s":
        S, G = H["sparse_d0.2_w1"], H["grid_drop"]
        if S and G:
            d = paired(S, G, "base_lpips")
            sp = [speed(m, n) for n in ("sparse_d0.2_w1", "grid_drop")]
            spd = (f"; measured e2e speedups sparse {b['e2e'] / sp[0]['e2e']:.3f}×, one call fewer {b['e2e'] / sp[1]['e2e']:.3f}×"
                   if b and all(sp) else "; speedups pending")
            L.append(f"- D16h (sparse − grid_drop LPIPS→own CI > 0): LPIPS sparse {own(S)[0]:.3f}, drop {own(G)[0]:.3f}, paired {f3(d)}{spd} "
                     f"→ {verdict(d[1] > 0)}")
        else:
            L.append("- D16h: pending")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d16_newfamilies.md"))
    ap.add_argument("--thresholds", action="store_true")
    args = ap.parse_args()
    if args.thresholds:
        for m in MODELS:
            lg = fb_log(m)
            if lg:
                print(m, repr(float(tune_fb(lg)[0])))
        return
    L = ["# D16: Wan2.2 A14B and HunyuanVideo-1.5 4-step students", "",
         "Third-party distillations by LightX2V. hy15_4s runs at shift 9.0; the pipeline rounds its timesteps to bf16.", ""]
    for m in MODELS:
        score(m, L)
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
