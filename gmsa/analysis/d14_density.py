"""D14 scorer (registered in reports/phase4_prereg.md): sparse attention at several densities against the step grid.

Inputs. Fidelity (B200, 33 dev prompts, seed 0): runs/p2/<model>/q/<config>/{samples,metrics}.jsonl for AnyFlow and
rCM-1.3B; configs base, grid_drop2 (one call fewer, the paper's comparator), steps2 (native 2 steps) and
sparse_d{d}_w{w} (density d of key blocks, first w of 4 calls dense). Speed (--gpu TAG, one exclusive card of the
timing GPU): runs/p2/latency_TAG/<model>.json and runs/p2/<model>/speed_TAG/<config>/speed.json. Paired differences
in LPIPS to the model's own base, sparse − one call fewer, with bootstrap 95% CIs over prompts. Thresholds are copied
from the registration and must not be edited. Missing inputs are "pending".
  python -m gmsa.analysis.d14_density [--gpu h100] [--out runs/summaries/d14_density.md]"""
import argparse, json, os

import numpy as np

from gmsa.analysis.summarize import fmt_diff, load

P = os.path.join("runs", "p2")
MODELS = ("anyflow", "rcm")
DENS = (0.1, 0.2, 0.3, 0.5)
SPARSE = [f"sparse_d{d}_w{w}" for w in (1, 2) for d in DENS]
CONFIGS = ["base", "grid_drop2", "steps2"] + SPARSE
N_PROMPTS = 33
SPEED_TOL = 0.95            # D14a: a sparse config is "at least as fast" if its e2e speedup ≥ 0.95 × one call fewer's
KERNEL_MIN = 1.5            # the timing GPU qualifies if the kernel at density 0.2 is ≥ 1.5× dense at the model shape
AMDAHL_TOL = 0.15           # D14c
A800 = {"anyflow": {"sparse_d0.2_w1": 0.163, "grid_drop2": 0.081}, "rcm": {"sparse_d0.2_w1": 0.352, "grid_drop2": 0.221}}
VALID_TOL = 0.03


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def parse(cfg):
    d, w = cfg[len("sparse_d"):].split("_w")
    return float(d), int(w)


def fidelity(model):
    out = {}
    for c in CONFIGS:
        S, M = load(os.path.join(P, model, "q", c))
        out[c] = (S, M)
    return out


def mean(M, k):
    v = [r[k] for r in M.values() if k in r]
    return float(np.mean(v)) if v else float("nan")


def paired(F, a, b, metric="base_lpips"):
    Ma, Mb = F[a][1], F[b][1]
    keys = sorted(k for k in Ma if k in Mb and metric in Ma[k] and metric in Mb[k])
    if len(keys) < 2:
        return None
    s, m, lo, hi = fmt_diff([Ma[k][metric] for k in keys], [Mb[k][metric] for k in keys])
    return {"txt": s, "mean": m, "lo": lo, "hi": hi, "n": len(keys)}


def speed(model, tag, cfg):
    d = jload(os.path.join(P, model, f"speed_{tag}", cfg, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    return d["summary"]["e2e"]["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", help="timing GPU tag (speed_<tag>, latency_<tag>); omit while no timing GPU has run")
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d14_density.md"))
    args = ap.parse_args()
    L = ["# D14: sparse attention at several densities against the step grid", ""]
    F = {m: fidelity(m) for m in MODELS}
    complete = {m: all(len(F[m][c][1]) >= N_PROMPTS and all("base_lpips" in r for r in F[m][c][1].values())
                       for c in CONFIGS if c != "base") for m in MODELS}

    # ---- fidelity table (B200)
    L += ["## Fidelity on the B200 (LPIPS to the model's own base; paired difference to one call fewer)", "",
          "| model | config | n | key-block frac | LPIPS→own | PSNR | aesthetic | CLIP-T | motion | − one call fewer |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for c in CONFIGS[1:]:
            S, M = F[m][c]
            if not M:
                L.append(f"| {m} | {c} | 0 | | pending | | | | | |")
                continue
            kb = [r["method"]["key_block_frac"] for r in S.values() if (r.get("method") or {}).get("key_block_frac")]
            pd = paired(F[m], c, "grid_drop2") if c != "grid_drop2" else None
            L.append(f"| {m} | {c} | {len(M)} | {f'{np.mean(kb):.3f}' if kb else ''} | {mean(M, 'base_lpips'):.3f} | "
                     f"{mean(M, 'base_psnr'):.2f} | {mean(M, 'aesthetic'):.3f} | {mean(M, 'clip_t'):.2f} | "
                     f"{mean(M, 'motion'):.1f} | {pd['txt'] if pd else ''} |")
        bM = F[m]["base"][1]
        if bM:
            L.append(f"| {m} | base | {len(bM)} | | 0 | | {mean(bM, 'aesthetic'):.3f} | {mean(bM, 'clip_t'):.2f} | "
                     f"{mean(bM, 'motion'):.1f} | |")

    # ---- validity
    L += ["", "## Validity: B200 against the A800 values in the paper (dev prompts)"]
    for m in MODELS:
        for c, a in A800[m].items():
            M = F[m][c][1]
            if len(M) >= N_PROMPTS:
                v = mean(M, "base_lpips")
                L.append(f"- {m} {c}: {v:.3f} (A800 {a:.3f}; diff {v - a:+.3f}{'; above ' + str(VALID_TOL) if abs(v - a) > VALID_TOL else ''})")
            else:
                L.append(f"- {m} {c}: pending ({len(M)}/{N_PROMPTS})")

    # ---- D14b (fidelity only)
    L += ["", "## D14b: AnyFlow, sparse d = 0.2 with two dense calls drifts less than one call fewer"]
    if complete["anyflow"]:
        pd = paired(F["anyflow"], "sparse_d0.2_w2", "grid_drop2")
        L.append(f"- sparse_d0.2_w2 − grid_drop2: {pd['txt']} (n = {pd['n']}) → **{'holds' if pd['hi'] < 0 else 'fails'}** "
                 "(95% CI below 0)")
        r = paired(F["rcm"], "sparse_d0.2_w2", "grid_drop2") if complete["rcm"] else None
        L.append(f"- rCM, no prediction: {r['txt'] if r else 'pending'}")
    else:
        L.append("- pending")

    # ---- speed (timing GPU)
    L += ["", f"## Speed on the timing GPU ({args.gpu or 'none yet'})"]
    if not args.gpu:
        L.append("- D14a, D14c: pending (no timing GPU)")
    else:
        lat = {m: jload(os.path.join(P, f"latency_{args.gpu}", f"{m}.json")) for m in MODELS}
        qual = {m: bool(lat[m] and lat[m]["kernel"].get("speedup0.2", 0) >= KERNEL_MIN) for m in MODELS}
        for m in MODELS:
            if lat[m]:
                k = lat[m]["kernel"]
                L.append(f"- {m}: GPU {lat[m].get('gpu')}, self-attn share {lat[m]['share']['attn_self']:.1%}, VAE share "
                         f"{lat[m]['share']['vae']:.1%}, kernel " + ", ".join(f"{d}: {k.get(f'speedup{d}', float('nan')):.2f}×"
                                                                            for d in DENS)
                         + f" → {'qualifies' if qual[m] else 'does not qualify'} (kernel at 0.2 ≥ {KERNEL_MIN}×)")
            else:
                L.append(f"- {m}: latency probe pending")
        L += ["", "| model | config | e2e (s) | speedup | Amdahl pred. | error | LPIPS→own | − one call fewer |",
              "|---|---|---|---|---|---|---|---|"]
        sp, errs, d14a = {}, [], {}
        for m in MODELS:
            b = speed(m, args.gpu, "base")
            for c in CONFIGS[1:]:
                e = speed(m, args.gpu, c)
                if not (b and e):
                    L.append(f"| {m} | {c} | pending | | | | | |")
                    continue
                sp[m, c] = b / e
                pred = err = None
                if c.startswith("sparse") and lat[m]:
                    d, w = parse(c)
                    f, k, par = lat[m]["share"]["attn_self"], lat[m]["kernel"].get(f"speedup{d}"), w / 4
                    if k:
                        pred = 1 / ((1 - f) + f * (par + (1 - par) / k))
                        err = abs(pred - sp[m, c]) / sp[m, c]
                        errs.append(err)
                pd = paired(F[m], c, "grid_drop2") if c != "grid_drop2" and complete[m] else None
                L.append(f"| {m} | {c} | {e:.2f} | {sp[m, c]:.3f} | {f'{pred:.3f}' if pred else ''} | "
                         f"{f'{err:.1%}' if err is not None else ''} | {mean(F[m][c][1], 'base_lpips'):.3f} | "
                         f"{pd['txt'] if pd else ''} |")
            if (m, "grid_drop2") in sp and all((m, c) in sp for c in SPARSE) and complete[m] and qual[m]:
                fast = [c for c in SPARSE if sp[m, c] >= SPEED_TOL * sp[m, "grid_drop2"]]
                ok = [paired(F[m], c, "grid_drop2")["lo"] > 0 for c in fast]
                d14a[m] = ("not testable" if not fast else "holds" if all(ok) else "fails", fast)
        L.append("")
        for m in MODELS:
            if m in d14a:
                v, fast = d14a[m]
                L.append(f"- D14a {m}: sparse configs at least as fast as one call fewer (≥ {SPEED_TOL} × its speedup): "
                         f"{', '.join(fast) or 'none'} → **{v}** (each drifts further, 95% CI above 0)")
            else:
                L.append(f"- D14a {m}: pending" + ("" if not lat[m] or qual[m] else " (timing GPU does not qualify)"))
        n = 2 * len(SPARSE)
        if len(errs) == n:
            L.append(f"- D14c (all {n} sparse Amdahl predictions within {AMDAHL_TOL:.0%}): "
                     f"**{'holds' if max(errs) <= AMDAHL_TOL else 'fails'}**; max error {max(errs):.1%}")
        else:
            L.append(f"- D14c: pending ({len(errs)}/{n})")
        a, z = speed("rcm", args.gpu, "base"), speed("rcm", args.gpu, "base_end")
        if a and z:
            L.append(f"- machine check, rCM-1.3B base first / last: {a:.2f} / {z:.2f} s (ratio {z / a:.3f})")
        for m in MODELS:
            if lat[m] and (m, "steps2") in sp:
                f = lat[m]["share"]["attn_self"]
                L.append(f"- {m}: Amdahl bound of sparse with an infinitely fast kernel, first call dense: "
                         f"{1 / ((1 - f) + f / 4):.3f}× vs two calls fewer measured {sp[m, 'steps2']:.3f}×")

    # ---- D14d (addendum): equal drift, ideal kernel; a = self-attention share of a dense call's DiT time
    L += ["", "## D14d (addendum): settings that drift no more than one call fewer, with an ideal kernel"]
    gpus = ["b200"] + ([args.gpu] if args.gpu else [])
    a = {}
    for g in gpus:
        for m in MODELS:
            la = jload(os.path.join(P, f"latency_{g}", f"{m}.json"))
            if la:
                a[g, m] = la["summary"]["attn_self"]["mean"] / la["summary"]["dit"]["mean"]
    L.append("- a (self-attention / DiT time of the base run): " + ", ".join(f"{g} {m} {v:.3f}" for (g, m), v in a.items()))
    verdict = []
    for m in MODELS:
        if not complete[m]:
            L.append(f"- {m}: pending")
            verdict.append(None)
            continue
        cand = [c for c in SPARSE if paired(F[m], c, "grid_drop2")["lo"] <= 0]
        ok = True
        for c in cand:
            d, w = parse(c)
            fr = [(r["method"]["key_block_frac"] * (r["method"]["sparse_calls"] + r["method"]["dense_self_calls"])
                   - r["method"]["dense_self_calls"]) / r["method"]["sparse_calls"] for r in F[m][c][0].values()]
            dr = float(np.mean(fr))
            saves = {g: (4 - w) * a[g, m] * (1 - dr) for g in gpus if (g, m) in a}
            ok &= bool(saves) and all(v < 1 for v in saves.values()) and len(saves) == len(gpus)
            L.append(f"- {m} {c} (realised fraction {dr:.4f}, Δ to one call fewer "
                     f"{paired(F[m], c, 'grid_drop2')['txt']}): ideal saving in calls "
                     + ", ".join(f"{g} {v:.3f}" for g, v in saves.items()) + f" (one call fewer saves 1; break-even a = "
                     f"{1 / ((4 - w) * (1 - dr)):.3f})")
        if not cand:
            L.append(f"- {m}: no setting drifts as little as one call fewer")
        verdict.append(ok)
    if None not in verdict:
        L.append(f"- D14d (every such setting saves < 1 call on {', '.join(gpus)}): **{'holds' if all(verdict) else 'fails'}**"
                 + ("" if args.gpu else " (B200 only; the timing GPU is pending)"))

    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
