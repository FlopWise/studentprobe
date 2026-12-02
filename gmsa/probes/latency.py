"""Latency-split probe (the Amdahl part of the transfer probe): where does one generation spend its time?

  python -m gmsa.probes.latency --model ltx --prompts prompts/vbench_diag33.jsonl --out runs/p2/latency/ltx.json

After `--warmup` untimed generations, `--runs` generations are timed. The pipeline's own split (text encoder, DiT,
VAE decode, other; synchronised wall clock, gmsa.models.pipes) is refined inside the DiT by CUDA events around every
attention call: self-attention over visual tokens (Lq, Lk >= 1024) vs cross-attention. Events do not synchronise, so
the DiT timing is unchanged apart from event overhead.
A kernel micro-benchmark then times dense SDPA vs the block-sparse kernel (gmsa.methods.sparse) at the model's own
self-attention shape for the densities in --densities: the component speedup that, with the attention share, predicts
the end-to-end gain of sparse attention without running the method (Amdahl).
Run on an exclusive GPU (speed queue).
"""
import argparse, importlib, json, os, statistics as st, time

import torch

from gmsa.models.pipes import PipeRunner
from gmsa.probes.run_probe import ATTN_MODULE


def bench(fn, n=10):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--densities", default="0.1,0.2,0.3")
    ap.add_argument("--height", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    size = {k: v for k, v in (("height", args.height), ("width", args.width)) if v}
    R = PipeRunner(args.model, call_overrides=size)
    name, _, attr = ATTN_MODULE[args.model].partition(":")
    attr = attr or "dispatch_attention_fn"
    mod = importlib.import_module(name)
    orig = getattr(mod, attr)
    on, events, shapes = {"v": False}, [], {}

    def wrapped(q, k, v, *a, **kw):
        if not on["v"]:
            return orig(q, k, v, *a, **kw)
        kind = "self" if min(q.shape[1], k.shape[1]) >= 1024 else "cross"
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = orig(q, k, v, *a, **kw)
        e.record()
        events.append((kind, s, e))
        shapes.setdefault(kind, (tuple(q.shape), tuple(k.shape), str(q.dtype)))
        return out

    setattr(mod, attr, wrapped)
    prompt = json.loads(open(args.prompts).readline())["prompt"]
    for _ in range(args.warmup):
        R.generate(prompt, 0)
    runs = []
    for _ in range(args.runs):
        events.clear()
        on["v"] = True
        _, s = R.generate(prompt, 0)
        on["v"] = False
        torch.cuda.synchronize()
        att = {"self": 0.0, "cross": 0.0}
        n = {"self": 0, "cross": 0}
        for kind, a, b in events:
            att[kind] += a.elapsed_time(b) / 1e3
            n[kind] += 1
        t = s["time"]
        runs.append({"e2e": s["e2e"], "text": t["text"], "dit": t["dit"], "vae": t["vae"], "other": t["other"],
                     "attn_self": att["self"], "attn_cross": att["cross"], "n_attn_self": n["self"],
                     "n_attn_cross": n["cross"], "dit_rest": t["dit"] - att["self"] - att["cross"],
                     "n_calls": s["n_calls"]})
    setattr(mod, attr, orig)
    keys = [k for k in runs[0] if not k.startswith("n_")]
    summ = {k: {"mean": st.mean(r[k] for r in runs), "std": st.pstdev(r[k] for r in runs)} for k in keys}
    e2e = summ["e2e"]["mean"]
    share = {k: summ[k]["mean"] / e2e for k in ("text", "dit", "vae", "other", "attn_self", "attn_cross", "dit_rest")}
    kern = {}
    if "self" in shapes and "anyflow_far" not in args.model:
        from gmsa.methods.sparse import block_sparse_attention
        (b, L, h, d), _, _ = shapes["self"]
        q, k, v = (torch.randn(1, L, h, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        dense = bench(lambda: torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(1, 2) for x in (q, k, v))))
        kern = {"shape": [1, L, h, d], "batch_in_model": b, "dense_ms": dense * 1e3}
        for dens in (float(x) for x in args.densities.split(",")):
            t = bench(lambda: block_sparse_attention(q, k, v, dens))
            kern[f"sparse{dens}_ms"] = t * 1e3
            kern[f"speedup{dens}"] = dense / t
    out = {"model": args.model, "spec": R.spec, "prompt": prompt, "runs": runs, "summary": summ, "share": share,
           "n_attn_self": runs[-1]["n_attn_self"], "n_attn_cross": runs[-1]["n_attn_cross"], "shapes": shapes,
           "kernel": kern, "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    print(json.dumps({"share": share, "kernel": kern}, indent=1))


if __name__ == "__main__":
    main()
