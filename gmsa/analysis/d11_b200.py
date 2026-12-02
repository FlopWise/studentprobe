"""D11 scorer (registered in reports/phase4_prereg.md): the system axis on a second GPU type (NVIDIA B200).

Inputs (all B200, one exclusive GPU, PyTorch default numerics): runs/p2/latency_b200/<model>.json (latency probe) and
runs/p2/<model>/speed_b200/<run>/speed.json (2 warm-ups, 5 timed runs). Machine check: rCM-1.3B base timed first
(base) and last (base_end). Amdahl predictions use f = DiT share of the base timing run for step runs (fraction of DiT
calls kept) and f = self-attention share of the latency probe with the kernel speedup at density 0.2 for sparse runs
(first w of n calls dense). Thresholds are copied from the registration and must not be edited.
  python -m gmsa.analysis.d11_b200 [--out runs/summaries/d11_b200.md]"""
import argparse, json, os

P = os.path.join("runs", "p2")
# model: (step run, fraction of DiT calls kept), (sparse run, fraction of calls dense)
RUNS = {"anyflow": (("reuse_013", 3 / 4), ("sparse_d0.2_w1", 1 / 4)),
        "rcm": (("reuse_013", 3 / 4), ("sparse_d0.2_w1", 1 / 4)),
        "rcm14": (("reuse_013", 3 / 4), ("sparse_d0.2_w1", 1 / 4)),
        "wan": (("steps25", 1 / 2), ("sparse_d0.2_w10", 10 / 50)),
        "ltx": (("reuse_s2", 6 / 7), ("sparse_d0.2_w1", 1 / 7)),
        "ltx_dev": (("steps15", 1 / 2), ("sparse_d0.2_w6", 6 / 30))}
# paper Tab. 5 (A800): e2e s, VAE share, self-attn share, kernel speedup at 0.2, compiled INT8 DiT speedup
A800 = {"wan": (192, .030, .59, 3.10, 1.03), "anyflow": (12.8, .311, .33, 3.08, 1.04), "rcm": (11.4, .353, .39, 3.10, 1.04),
        "rcm14": (43.4, .095, .46, 3.15, 1.13), "ltx_dev": (59.3, .009, .15, 1.00, 1.24),
        "ltx": (7.77, .068, .14, 1.08, 1.23)}


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def speed(model, run):
    d = jload(os.path.join(P, model, "speed_b200", run, "speed.json"))
    if not d or not d["summary"].get("n_valid"):
        return None
    s = d["summary"]
    out = {k: s[k]["mean"] for k in ("e2e", "dit", "vae", "text", "other")}
    out.update(e2e_std=s["e2e"]["std"], peak=s.get("peak_mem_gb"), n=s["n_valid"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "d11_b200.md"))
    args = ap.parse_args()
    L = ["# D11: the system axis on NVIDIA B200", ""]
    lat = {m: jload(os.path.join(P, "latency_b200", f"{m}.json")) for m in RUNS}

    # ---- descriptive table
    L += ["| model | e2e (s) | VAE share | self-attn share | kernel 0.2 | compiled INT8 DiT | compile DiT | "
          "A800 (e2e, VAE, attn, kernel, INT8) |", "|---|---|---|---|---|---|---|---|"]
    int8 = {}
    for m in RUNS:
        b, c, q = speed(m, "base"), speed(m, "compiled"), speed(m, "compiled_int8dq")
        la = lat[m]
        if c and q:
            int8[m] = c["dit"] / q["dit"]
        cells = [f"{b['e2e']:.2f} ± {b['e2e_std']:.2f}" if b else "pending",
                 f"{la['share']['vae']:.1%}" if la else "pending",
                 f"{la['share']['attn_self']:.1%}" if la else "pending",
                 f"{la['kernel'].get('speedup0.2', float('nan')):.2f}×" if la and la.get("kernel") else "pending",
                 f"{int8[m]:.3f}×" if m in int8 else "pending",
                 f"{b['dit'] / c['dit']:.3f}×" if b and c else "pending"]
        a = A800[m]
        L.append(f"| {m} | " + " | ".join(cells) + f" | {a[0]}, {a[1]:.1%}, {a[2]:.0%}, {a[3]:.2f}×, {a[4]:.2f}× |")

    # ---- D11a Amdahl
    L += ["", "| model | run | predicted e2e× | measured e2e× | error |", "|---|---|---|---|---|"]
    errs = []
    for m, ((srun, keep), (prun, dense)) in RUNS.items():
        b, la = speed(m, "base"), lat[m]
        for run, kind, par in ((srun, "step", keep), (prun, "sparse", dense)):
            s = speed(m, run)
            if not (b and s and (kind == "step" or (la and la.get("kernel")))):
                L.append(f"| {m} | {run} | pending | | |")
                continue
            if kind == "step":
                f = b["dit"] / b["e2e"]
                pred = 1 / ((1 - f) + f * par)
            else:
                f, k = la["share"]["attn_self"], la["kernel"]["speedup0.2"]
                pred = 1 / ((1 - f) + f * (par + (1 - par) / k))
            meas = b["e2e"] / s["e2e"]
            errs.append(abs(pred - meas) / meas)
            L.append(f"| {m} | {run} | {pred:.3f} | {meas:.3f} | {errs[-1]:.1%} |")
    n = 2 * len(RUNS)
    if len(errs) == n:
        L.append(f"\n- D11a (all {n} predictions within 15%): **{'holds' if max(errs) <= 0.15 else 'fails'}**; "
                 f"max error {max(errs):.1%}; within 5%: {sum(e <= 0.05 for e in errs)}/{n}")
    else:
        L.append(f"\n- D11a: pending ({len(errs)}/{n})")

    # ---- D11b decoder share of the 1.3B Wan students
    if lat["anyflow"] and lat["rcm"]:
        v = {m: lat[m]["share"]["vae"] for m in ("anyflow", "rcm")}
        L.append(f"- D11b (VAE share ≥ 20% for AnyFlow and rCM-1.3B): "
                 + ", ".join(f"{m} {x:.1%}" for m, x in v.items())
                 + f" → **{'holds' if min(v.values()) >= 0.20 else 'fails'}**")
    else:
        L.append("- D11b: pending")

    # ---- D11c kernel at the Wan shapes
    if all(lat[m] and lat[m].get("kernel") for m in ("rcm", "rcm14")):
        k = {m: lat[m]["kernel"]["speedup0.2"] for m in ("rcm", "rcm14")}
        L.append(f"- D11c (kernel speedup at 0.2 < 2.0× at the Wan-1.3B and Wan-14B shapes): "
                 + ", ".join(f"{m} {x:.2f}× (shape {lat[m]['kernel'].get('shape')})" for m, x in k.items())
                 + f" → **{'holds' if max(k.values()) < 2.0 else 'fails'}**")
    else:
        L.append("- D11c: pending")

    # ---- D11d INT8 follows model size
    if all(m in int8 for m in ("rcm14", "ltx", "rcm", "anyflow")):
        ok = min(int8["rcm14"], int8["ltx"]) > max(int8["rcm"], int8["anyflow"])
        L.append(f"- D11d (compiled INT8 DiT speedup: rCM-14B and LTX distilled each above rCM-1.3B and AnyFlow): "
                 + ", ".join(f"{m} {int8[m]:.3f}×" for m in ("rcm14", "ltx", "rcm", "anyflow"))
                 + f" → **{'holds' if ok else 'fails'}**")
    else:
        L.append("- D11d: pending")

    # ---- machine check
    a, z = speed("rcm", "base"), speed("rcm", "base_end")
    if a and z:
        L.append(f"- machine check, rCM-1.3B base first / last: {a['e2e']:.2f} / {z['e2e']:.2f} s "
                 f"(ratio {z['e2e'] / a['e2e']:.3f})")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
