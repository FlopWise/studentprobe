"""Numbers of paper Tab. 4 (latency split) and supplement Tab. 3 (LTX timings), from the raw latency-probe and speed
files.
  python -m gmsa.analysis.latency_table [--out runs/summaries/latency_table.md]"""
import argparse, json, os

P = os.path.join("runs", "p2")
LAT = ["wan", "anyflow", "rcm", "self_forcing", "klein_base", "klein", "ltx_dev", "ltx"]
INT8 = ["wan", "anyflow", "rcm", "self_forcing", "ltx_dev", "ltx"]      # compiled W8A8 vs compiled bf16
LTX = {"ltx": ["base", "compiled", "compiled_int8dq", "reuse_s2", "sparse_d0.2_w1"],
       "ltx_dev": ["base", "compiled", "compiled_int8dq", "sparse_d0.2_w6", "steps15"]}


def speed(model, run):
    p = os.path.join(P, model, "speed", run, "speed.json")
    return json.load(open(p))["summary"] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "summaries", "latency_table.md"))
    args = ap.parse_args()
    L = ["# Latency split (latency probe, PyTorch default numerics) and INT8 / LTX timings", "",
         "| model | e2e (s) | std | VAE share | self-attn share | sparse kernel @0.2 | INT8 DiT (compiled) |",
         "|---|---|---|---|---|---|---|"]
    for m in LAT:
        d = json.load(open(os.path.join(P, "latency", f"{m}.json")))
        s, sh, k = d["summary"], d["share"], d.get("kernel", {})
        i8 = ""
        if m in INT8:
            a, b = speed(m, "compiled"), speed(m, "compiled_int8dq")
            if a and b:
                i8 = f"{a['dit']['mean'] / b['dit']['mean']:.3f}"
        L.append(f"| {m} | {s['e2e']['mean']:.2f} | {s['e2e']['std']:.2f} | {100 * sh['vae']:.1f}% | "
                 f"{100 * sh['attn_self']:.1f}% | {k.get('speedup0.2', float('nan')):.2f} | {i8} |")
    L += ["", "| model | run | e2e (s) | std | DiT (s) | VAE (s) | peak GB | n_valid |", "|---|---|---|---|---|---|---|---|"]
    for m, runs in LTX.items():
        for r in runs:
            s = speed(m, r)
            if s is None:
                L.append(f"| {m} | {r} | missing |||||| ")
                continue
            g = lambda key: s[key]["mean"] if key in s else float("nan")
            L.append(f"| {m} | {r} | {g('e2e'):.2f} | {s['e2e']['std']:.2f} | {g('dit'):.2f} | {g('vae'):.2f} | "
                     f"{s.get('peak_mem_gb', float('nan')):.1f} | {s.get('n_valid')} |")
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
