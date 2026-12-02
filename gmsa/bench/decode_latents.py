"""D27: decode latents saved by `generate --save-latents` with the stock sequential VAE, the context-primed parallel
decoder, or LightX2V's tiny decoder, so that every decoder sees the same latents.

quality mode: one lossless mp4 per latent plus samples.jsonl (decode time, peak memory), in the layout of generate.py.
speed mode (--speed N): W warm-ups then N timed decodes of the first latent (decode only), saved as speed.json.

Example:
  python -m gmsa.bench.decode_latents --model anyflow --latents runs/p2/anyflow/d27/grid2c --mode par --segments 4 \
      --warmup-frames 2 --out runs/p2/anyflow/d27/grid2c_par4w2
"""
import argparse, glob, json, os, statistics as st, time

import diffusers
import torch

from gmsa.bench.env import dump_json, other_processes, run_meta, visible_gpu_uuid
from gmsa.bench.generate import save_output
from gmsa.models.base import find_snapshot
from gmsa.models.pipes import SPECS


def load_decoder(model, mode, tae, device, segments=4, warmup_frames=2):
    spec = SPECS[model]
    vae = diffusers.AutoencoderKLWan.from_pretrained(find_snapshot(spec["repo"]), subfolder="vae",
                                                     torch_dtype=torch.bfloat16)
    if spec.get("vae_fp32"):
        vae.to(torch.float32)
    vae.to(device).eval()
    if mode == "tae":
        from vendor.taehv.tae import TAEHV
        net = TAEHV(os.path.join(find_snapshot("lightx2v/Autoencoders"), tae + ".safetensors")).to(device, torch.bfloat16)
        return vae, lambda z: net.decode_video(z.to(torch.bfloat16).transpose(1, 2), parallel=True,
                                               show_progress_bar=False).transpose(1, 2).float() * 2 - 1
    if mode == "lightvae":                       # D29: LightX2V's pruned Wan2.1 VAE (lightvaew2_1)
        from gmsa.models.lightvae_shim import lightvae_decode, load_lightvae
        net = load_lightvae(os.path.join(find_snapshot("lightx2v/Autoencoders"), tae + ".safetensors"), device)
        return vae, lambda z: lightvae_decode(net, z.to(device))
    if mode == "par":
        from gmsa.methods.pardecode import make_decode
        dec = make_decode(vae, segments, warmup_frames)
        return vae, lambda z: dec(z.to(vae.device, vae.dtype), return_dict=False)[0]
    return vae, lambda z: vae.decode(z.to(vae.device, vae.dtype), return_dict=False)[0]


@torch.no_grad()
def run(decode, z):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    video = decode(z)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    arr = (video[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)      # F, H, W, C (as postprocess_video)
    arr = (arr * 255).round().to(torch.uint8).cpu().numpy()
    return arr, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--latents", required=True, help="a run directory written with --save-latents")
    ap.add_argument("--mode", choices=["seq", "par", "tae", "lightvae"], required=True)
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--warmup-frames", type=int, default=2, help="context latent frames before each later core")
    ap.add_argument("--tae", default="lighttaew2_1", help="file stem in lightx2v/Autoencoders (tae: lighttaew2_1, lighttaew2_1_v2, taew2_1; lightvae: lightvaew2_1)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--tf32", choices=["off", "default"], default="off")
    args = ap.parse_args()
    if args.tf32 == "off":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)
    uuid = visible_gpu_uuid(0)
    _, decode = load_decoder(args.model, args.mode, args.tae, "cuda", args.segments, args.warmup_frames)
    files = sorted(glob.glob(os.path.join(args.latents, "*.latent.pt")))[: args.limit]
    assert files, f"no latents in {args.latents}"
    meta = run_meta(args)
    meta.update(model=args.model, mode=args.mode, segments=args.segments, warmup_frames=args.warmup_frames,
                latents=args.latents, kind="d27_decode")
    dump_json(meta, os.path.join(args.out, "config.json"))

    if args.speed:
        z = torch.load(files[0]).cuda()
        for _ in range(args.warmup):
            run(decode, z)
        runs = []
        while sum(r["valid"] for r in runs) < args.speed and len(runs) < args.speed * 4:
            torch.cuda.reset_peak_memory_stats()
            before = other_processes(uuid)
            _, dt = run(decode, z)
            after = other_processes(uuid)
            runs.append({"vae": dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                         "valid": not (before or after)})
            if not runs[-1]["valid"]:
                time.sleep(30)
        v = [r["vae"] for r in runs if r["valid"]]
        summ = {"n_valid": len(v), "vae": {"mean": st.mean(v), "std": st.pstdev(v)} if v else None,
                "peak_mem_gb": max(r["peak_mem_gb"] for r in runs)}
        dump_json({"meta": meta, "summary": summ, "runs": runs}, os.path.join(args.out, "speed.json"))
        print(json.dumps(summ))
        return

    recs = os.path.join(args.out, "samples.jsonl")
    done = {json.loads(l)["stem"] for l in open(recs)} if os.path.exists(recs) else set()
    src = {}
    sp = os.path.join(args.latents, "samples.jsonl")
    if os.path.exists(sp):
        for l in open(sp):
            r = json.loads(l)
            src[f"{r['pid']}_s{r['seed']}"] = r
    for f in files:
        stem = os.path.basename(f)[: -len(".latent.pt")]
        if stem in done:
            continue
        torch.cuda.reset_peak_memory_stats()
        arr, dt = run(decode, torch.load(f).cuda())
        save_output("video", arr, os.path.join(args.out, stem))
        r = src.get(stem, {})
        rec = {"stem": stem, "pid": r.get("pid", stem.rsplit("_s", 1)[0]), "seed": r.get("seed", int(stem.rsplit("_s", 1)[1])),
               "prompt": r.get("prompt"), "vae": dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
               "n_frames": int(arr.shape[0])}
        with open(recs, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{stem} decode {dt:.2f}s frames {arr.shape[0]} mem {rec['peak_mem_gb']:.1f}G", flush=True)


if __name__ == "__main__":
    main()
