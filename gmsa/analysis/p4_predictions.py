"""Score the pre-registered LTX predictions P1–P5 (reports/phase4_prereg.md) from the raw probe / run / speed files.

  python -m gmsa.analysis.p4_predictions [--out runs/summaries/p4_predictions.md]

Thresholds are copied from the pre-registration and must not be edited. Missing inputs are reported as "pending".
Student (ltx, 7 steps) call k is matched to teacher (ltx_dev, 30 steps) call MATCH[k] (nearest σ).
"""
import argparse, json, os
from collections import defaultdict

import numpy as np

from gmsa.analysis.paired import compare
from gmsa.analysis.summarize import load

MATCH = [0, 5, 10, 15, 19, 23, 26]
EARLY, LATE = (1, 2, 3), (5, 6)
P = "runs/p2"


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def block_cos(probe):
    """mean over prompts of (mean over blocks of cos_prev), per step (segment 0)."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in probe["blocks"]:
        if r.get("cos_prev") is not None and r.get("seg", 0) == 0:
            acc[r["step"]][r["pid"]].append(r["cos_prev"])
    return {s: float(np.mean([np.mean(v) for v in per.values()])) for s, per in acc.items()}


def attn_cov(probe, key):
    acc = defaultdict(lambda: defaultdict(list))
    for r in probe["attn"]:
        if key in r and r.get("seg", 0) == 0:
            acc[r["step"]][r["pid"]].append(np.mean(r[key]))
    return {s: float(np.mean([np.mean(v) for v in per.values()])) for s, per in acc.items()}


def lp(model, run):
    _, M = load(os.path.join(P, model, "q", run))
    v = [m["base_lpips"] for m in M.values() if "base_lpips" in m]
    return float(np.mean(v)) if len(v) >= 33 else None


def speed(model, run):
    d = jload(os.path.join(P, model, "speed", run, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    return {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["# Pre-registered predictions P1–P5 (LTX-Video 0.9.7 dev → distilled)", ""]
    st = jload(f"{P}/probes/ltx.json")
    tm = jload(f"{P}/probes/ltx_dev_matched.json")
    extra = None
    # ---- P1
    L.append("## P1 matched-interval law")
    if st and tm:
        cs, ct = block_cos(st), block_cos(tm)
        L += ["| student call k | σ interval | student cos | teacher cos (calls %s) | teacher − student |" % "/".join(map(str, MATCH)),
              "|---|---|---|---|---|"]
        sig = [1.0, 0.9917, 0.9833, 0.975, 0.9078, 0.7229, 0.4203]
        diffs = []
        for k in range(1, 7):
            a, b = cs.get(k), ct.get(MATCH[k])
            d = None if a is None or b is None else b - a
            diffs.append(d)
            L.append(f"| {k} | {sig[k-1]:.4f}→{sig[k]:.4f} | {a if a is None else round(a, 3)} | "
                     f"{b if b is None else round(b, 3)} | {d if d is None else round(d, 3)} |")
        pa = all(cs.get(k, 0) >= 0.90 for k in EARLY)
        pb = all(cs.get(k, 1) <= 0.85 for k in LATE)
        pc = all(d is not None and abs(d) <= 0.20 for d in diffs)
        extra = float(np.mean([d for d in diffs if d is not None]))
        L.append(f"\n(a) early cos ≥ 0.90: **{pa}**; (b) late cos ≤ 0.85: **{pb}**; (c) |teacher − student| ≤ 0.20 "
                 f"at every call: **{pc}** → **P1 {'holds' if pa and pc else 'fails'}**; extra (mean) = {extra:+.3f}")
    else:
        L.append("pending (probes)")
    # ---- P4
    L += ["", "## P4 attention coverage invariance (|Δ| ≤ 0.03 at every matched call)"]
    if st and tm and any("cov@0.1" in r for r in st["attn"]):
        ok = True
        L += ["| call k | cov@0.1 student / teacher / Δ | cov@0.2 student / teacher / Δ |", "|---|---|---|"]
        for k in range(7):
            cells = []
            for key in ("cov@0.1", "cov@0.2"):
                a, b = attn_cov(st, key).get(k), attn_cov(tm, key).get(MATCH[k])
                if a is None or b is None:
                    cells.append("–")
                    continue
                ok &= abs(a - b) <= 0.03
                cells.append(f"{a:.3f} / {b:.3f} / {a - b:+.3f}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append(f"\n**P4 {'holds' if ok else 'fails'}**")
    else:
        L.append("pending (probes)")
    # ---- P2
    L += ["", "## P2 reuse − grid-matched drop (LPIPS→own), sign predicted from extra"]
    if extra is not None:
        pred = ">0" if extra >= 0.10 else ("≤0" if extra <= 0.05 else "none (|Δ| ≤ 0.05 expected)")
        L += [f"extra = {extra:+.3f} → predicted: {pred}", "", "| skip k | reuse − drop | verdict |", "|---|---|---|"]
        for k in range(1, 7):
            try:
                txt, m, lo, hi, n = compare("ltx", f"reuse_s{k}", f"drop_s{k}", raw=True)
            except (FileNotFoundError, ValueError, ZeroDivisionError):
                L.append(f"| {k} | pending | |")
                continue
            if n < 33:
                L.append(f"| {k} | pending ({n}) | |")
                continue
            tie = lo <= 0 <= hi
            if pred == ">0":
                v = "tie" if tie else ("correct" if lo > 0 else "wrong")
            elif pred == "≤0":
                v = "tie" if tie else ("correct" if hi < 0 else "wrong")
            else:
                v = "|Δ| ≤ 0.05" if abs(m) <= 0.05 else "|Δ| > 0.05"
            L.append(f"| {k} | {txt} | {v} |")
    else:
        L.append("pending (needs P1 extra)")
    # ---- P3
    L += ["", "## P3 free early steps (cost ≤ 2× compile floor; late skips ≥ 3× median early cost)"]
    floor = lp("ltx", "compiled")
    early = {f"{m}_s{k}": lp("ltx", f"{m}_s{k}") for m in ("reuse", "drop") for k in EARLY}
    late = {f"{m}_s{k}": lp("ltx", f"{m}_s{k}") for m in ("reuse", "drop") for k in LATE}
    if floor is not None and all(v is not None for v in {**early, **late}.values()):
        med = float(np.median(list(early.values())))
        L.append(f"compile floor {floor:.3f}; early: " + ", ".join(f"{k} {v:.3f}" for k, v in early.items()))
        L.append("late: " + ", ".join(f"{k} {v:.3f}" for k, v in late.items()) + f"; median early {med:.3f}")
        p3a = all(v <= 2 * floor for v in early.values())
        p3b = all(v >= 3 * med for v in late.values())
        L.append(f"\nearly ≤ 2×floor: **{p3a}**; late ≥ 3× median early: **{p3b}** → **P3 {'holds' if p3a and p3b else 'fails'}**"
                 + ("" if extra is None or (st and min(block_cos(st).get(k, 0) for k in EARLY) >= 0.9)
                    else " (P1(a) failed → P3 not tested, reported only)"))
    else:
        L.append("pending (quality runs)")
    # ---- P5
    L += ["", "## P5 Amdahl (predicted vs measured e2e speedup within 15%)"]
    lat = {m: jload(f"{P}/latency/{m}.json") for m in ("ltx", "ltx_dev")}
    rows = []
    for m, n_steps, runs in (("ltx", 7, {"reuse_s2": ("step", 6 / 7), "drop_s2": ("step", 6 / 7),
                                          "sparse_d0.2_w1": ("sparse", 1)}),
                             ("ltx_dev", 30, {"steps15": ("step", 0.5), "sparse_d0.2_w6": ("sparse", 6)})):
        b = speed(m, "base")
        if not b or not lat[m]:
            rows.append(f"| {m} | pending | | | |")
            continue
        sh = lat[m]["share"]
        for run, (kind, par) in runs.items():
            s = speed(m, run)
            if not s:
                rows.append(f"| {m} {run} | pending | | | |")
                continue
            if kind == "step":
                f = b["dit"] / b["e2e"]
                pred = 1 / ((1 - f) + f * par)
            else:
                f = sh["attn_self"]
                sk = lat[m]["kernel"].get("speedup0.2")
                dense = par / n_steps
                pred = 1 / ((1 - f) + f * (dense + (1 - dense) / sk))
            meas = b["e2e"] / s["e2e"]
            rows.append(f"| {m} {run} | {pred:.3f} | {meas:.3f} | {abs(pred - meas) / meas * 100:.1f}% | "
                        f"{'ok' if abs(pred - meas) / meas <= 0.15 else 'off'} |")
    L += ["| run | predicted e2e× | measured e2e× | error | ≤15% |", "|---|---|---|---|---|"] + rows
    for m in ("ltx", "ltx_dev"):
        if lat[m]:
            sh = lat[m]["share"]
            L.append(f"\n{m} shares: " + ", ".join(f"{k} {v:.1%}" for k, v in sh.items()) +
                     f"; kernel speedup@0.2 {lat[m]['kernel'].get('speedup0.2', float('nan')):.2f}")
        c, q = speed(m, "compiled"), speed(m, "compiled_int8dq")
        if c and q:
            L.append(f"{m} INT8+compile DiT speedup over compiled bf16: {c['dit'] / q['dit']:.3f} (predicted < 1.15)")
        sp, b = speed(m, "sparse_d0.2_w1" if m == "ltx" else "sparse_d0.2_w6"), speed(m, "base")
        if sp and b and lat[m]:
            L.append(f"{m} sparse e2e {b['e2e'] / sp['e2e']:.3f}× (predicted < 1.10 if self-attn share "
                     f"{lat[m]['share']['attn_self']:.1%} < 20%)")
    txt = "\n".join(L)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
