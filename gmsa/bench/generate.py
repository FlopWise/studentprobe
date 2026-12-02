"""Single entry point for every generation run (all models via their stock diffusers pipeline).

quality mode (default): for each (prompt, seed) not yet done, generate and save the output (images: PNG; videos:
  lossless RGB mp4, libx264rgb crf 0) plus a per-sample record (timing split, calls, block evaluations, peak memory,
  whether another process shared the GPU, method trace). Resumable.
speed mode (--speed N): W warm-ups then N timed runs of the first prompt; a run counts only if no other process was
  on the GPU right before and after it.

Orthogonal options that stack on any method: --quant int8dq (torchao W8A8 dynamic, INT8 tensor cores),
--attn <diffusers attention backend> (e.g. sage, flex).

Example:
  python -m gmsa.bench.generate --model wan --method teacache --method-cfg '{"thresh":0.08}' \
      --prompts prompts/vbench_diag.jsonl --seeds 0 --out runs/p2/wan/q/teacache_0.08
"""
import argparse, json, os, statistics as st, time

import numpy as np
import torch

from gmsa.bench.env import dump_json, other_processes, run_meta, visible_gpu_uuid
from gmsa.methods import build
from gmsa.models.pipes import PipeRunner


def read_prompts(path, limit=None, offset=0):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows[offset: offset + limit if limit else None]


def save_output(kind, arr, stem):
    if kind == "image":
        from PIL import Image
        Image.fromarray(arr).save(stem + ".png")
    else:
        import imageio
        w = imageio.get_writer(stem + ".mp4", fps=16, codec="libx264rgb", quality=None,
                               output_params=["-crf", "0", "-preset", "veryfast"], macro_block_size=1)
        for fr in arr:
            w.append_data(fr)
        w.close()


def apply_options(R, args):
    if args.quant == "int8dq":
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
        for tf in R.transformers:
            quantize_(tf, Int8DynamicActivationInt8WeightConfig())
    elif args.quant:
        raise ValueError(args.quant)
    if args.attn:
        for tf in R.transformers:
            tf.set_attention_backend(args.attn)
    if args.compile:
        # compile each block's own forward (not the transformer): step controllers wrap block forwards around this
        # compiled function, so caching / probing logic stays in Python and no recompiles are triggered by it
        import torch._dynamo as dynamo
        from gmsa.methods.stack import adapter_for
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
        for tf in R.transformers:
            for b in adapter_for(tf).blocks:
                b.forward = torch.compile(b.forward, dynamic=False)


def one(R, prompt, seed, uuid):
    torch.cuda.reset_peak_memory_stats()
    before = other_processes(uuid)
    arr, stats = R.generate(prompt, seed)
    after = other_processes(uuid)
    stats.update(prompt=prompt, seed=seed, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                 gpu_shared=bool(before or after), other_pids=sorted(set(before + after)))
    return arr, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="baseline")
    ap.add_argument("--method-cfg", default="{}")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--shift", type=float)
    ap.add_argument("--tae", help="tiny decoder instead of the VAE, a file stem in lightx2v/Autoencoders (lighttaew2_1)")
    ap.add_argument("--pardecode", help="D27: context-primed parallel VAE decoding, 'segments,warmup' (e.g. 4,2)")
    ap.add_argument("--save-latents", action="store_true", help="D27: also save the latent passed to vae.decode")
    ap.add_argument("--euler-grid", help="comma list of unshifted sigmas for a fixed-grid Euler student, e.g. 1,0.75,0.25")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--timesteps", help="comma list of timesteps to use (Self-Forcing sampler, e.g. 1000,750,250; LTX "
                                        "pipeline timesteps, may be fractional, e.g. ...,725,0.03)")
    ap.add_argument("--timesteps-rest", help="Self-Forcing: trained timesteps for chunks after the first")
    ap.add_argument("--chunk-timesteps", help="Self-Forcing: trained timesteps per chunk, chunks separated by ';' "
                                              "(D26), e.g. 1000,500;...;1000,750,500,250")
    ap.add_argument("--sigmas", help="comma list of pre-shift sigmas passed to the pipeline (e.g. AnyFlow 1.0,0.75,0.25)")
    ap.add_argument("--rcm-mid", help="comma list of rCM TrigFlow mid times (default 1.5,1.4,1.0)")
    ap.add_argument("--drop-steps", help="LTX: grid-matched drop, remove these step indices from the pipeline's default "
                                         "timestep grid ('-' = pass the full default grid explicitly, sanity check)")
    ap.add_argument("--quant")
    ap.add_argument("--attn")
    ap.add_argument("--compile", action="store_true", help="torch.compile every transformer block (dynamic=False)")
    ap.add_argument("--vae", choices=["fp32", "bf16"], help="override the pipeline's as-released VAE precision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--tf32", choices=["off", "default"], default="off",
                    help="off: no TF32 anywhere (numerics of all quality runs); default: PyTorch's defaults (cuDNN "
                         "convolutions in TF32), i.e. how a released pipeline runs; matters only for fp32 components "
                         "such as the Wan teacher's fp32 VAE")
    args = ap.parse_args()

    if args.tf32 == "off":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)
    uuid = visible_gpu_uuid(0)
    over = {k: v for k, v in (("num_frames", args.frames), ("height", args.height), ("width", args.width)) if v}
    if args.timesteps:
        over["timesteps"] = [float(x) if "." in x else int(x) for x in args.timesteps.split(",")]
    if args.timesteps_rest:
        over["timesteps_rest"] = [int(x) for x in args.timesteps_rest.split(",")]
    if args.chunk_timesteps:
        over["chunk_timesteps"] = [[int(x) for x in c.split(",")] for c in args.chunk_timesteps.split(";")]
    if args.sigmas:
        over["sigmas"] = [float(x) for x in args.sigmas.split(",")]
    if args.rcm_mid:
        over["rcm_mid_t"] = [float(x) for x in args.rcm_mid.split(",")]
    R = PipeRunner(args.model, steps=args.steps, guidance=args.guidance, shift=args.shift, call_overrides=over,
                   vae_fp32=None if args.vae is None else args.vae == "fp32",
                   euler_grid=[float(x) for x in args.euler_grid.split(",")] if args.euler_grid else None, tae=args.tae,
                   pardecode=tuple(int(x) for x in args.pardecode.split(",")) if args.pardecode else None)
    if args.drop_steps:
        from diffusers.pipelines.ltx.pipeline_ltx_condition import linear_quadratic_schedule
        assert R.spec["pipe"] == "LTXConditionPipeline", "--drop-steps is implemented for LTX only"
        drop = {int(x) for x in args.drop_steps.split(",") if x not in ("", "-")}
        ts = (linear_quadratic_schedule(R.steps) * 1000).tolist()
        R.call_kw["timesteps"] = [t for i, t in enumerate(ts) if i not in drop]
    apply_options(R, args)
    method = build(args.method, **json.loads(args.method_cfg))
    R.attach(method)
    prompts = read_prompts(args.prompts, args.limit, args.offset)
    seeds = [int(s) for s in args.seeds.split(",")]
    meta = run_meta(args)
    meta.update(model=args.model, spec=R.spec, steps=R.steps, guidance=R.guidance, shift=R.shift, call=R.call_kw,
                method=None if method is None else method.describe(), n_blocks=R.n_blocks)
    dump_json(meta, os.path.join(args.out, "config.json"))

    if args.speed:
        p = prompts[0]["prompt"]
        for _ in range(args.warmup):
            one(R, p, seeds[0], uuid)
        runs, k = [], 0
        while k < args.speed and len(runs) < args.speed * 4:
            _, s = one(R, p, seeds[0], uuid)
            s["valid"] = not s["gpu_shared"]
            s.pop("method", None) if s.get("method") and s["method"].get("log") is None else None
            runs.append(s)
            k += s["valid"]
            if not s["valid"]:
                time.sleep(30)
        valid = [r for r in runs if r["valid"]]
        summ = {"n_valid": len(valid), "n_attempts": len(runs)}
        if valid:
            xs = [r["e2e"] for r in valid]
            summ["e2e"] = {"mean": st.mean(xs), "std": st.pstdev(xs), "min": min(xs), "max": max(xs)}
            for key in ("text", "dit", "vae", "other"):
                v = [r["time"][key] for r in valid]
                summ[key] = {"mean": st.mean(v), "std": st.pstdev(v)}
            summ["peak_mem_gb"] = max(r["peak_mem_gb"] for r in valid)
            summ["n_calls"] = valid[-1]["n_calls"]
            if valid[-1].get("method"):
                summ["method"] = {k: v for k, v in valid[-1]["method"].items() if k != "log"}
        dump_json({"meta": meta, "summary": summ, "runs": runs}, os.path.join(args.out, "speed.json"))
        print(json.dumps(summ, default=str)[:1500])
        return

    recs_path = os.path.join(args.out, "samples.jsonl")
    done = set()
    if os.path.exists(recs_path):
        done = {(json.loads(l)["pid"], json.loads(l)["seed"]) for l in open(recs_path)}
    for row in prompts:
        for s in seeds:
            if (row["id"], s) in done:
                continue
            R.latent_path = os.path.join(args.out, f"{row['id']}_s{s}.latent.pt") if args.save_latents else None
            arr, rec = one(R, row["prompt"], s, uuid)
            R.latent_path = None
            if not args.no_save:
                save_output(R.kind, arr, os.path.join(args.out, f"{row['id']}_s{s}"))
            rec["pid"] = row["id"]
            with open(recs_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            m = rec.get("method") or {}
            print(f"{row['id']} s{s} e2e {rec['e2e']:.1f}s dit {rec['time']['dit']:.1f}s vae {rec['time']['vae']:.1f}s "
                  f"nfe {m.get('nfe_equiv', rec['n_denoise_calls'])} {m.get('pattern', '')} "
                  f"mem {rec['peak_mem_gb']:.1f}G shared={rec['gpu_shared']}", flush=True)


if __name__ == "__main__":
    main()
