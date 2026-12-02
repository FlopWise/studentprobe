"""Self-Forcing (Huang et al., 2506.08009): Wan2.1-T2V-1.3B made causal and DMD-distilled to 4 steps, with its official
inference loop (guandeh17/Self-Forcing pipeline/causal_inference.py; configs self_forcing_dmd.yaml + default_config.yaml;
README command uses the EMA weights):
  21 latent frames generated in 7 chunks of 3; per chunk 4 denoiser calls at the warped steps [1000, 750, 500, 250]
  (FlowMatch shift 5 -> t = 1000, 937.5, 833.3, 625): x0 = x_t - sigma_t * v, then x_next = (1 - s') x0 + s' * fresh
  noise; after the chunk one cache pass on the denoised chunk at t = 0 (context_noise 0) writes the clean KV cache.
  Global attention to all past frames (local_attn_size -1). Everything in bf16 (inference.py casts the pipeline,
  VAE included, to bf16).
Model code: vendor/self_forcing (Apache-2.0). Text encoder and VAE: the Wan2.1-1.3B release weights via diffusers.
"""
import glob, os

import torch

from gmsa.models.base import HF_CACHE

SF_SRC = "models--gdhe17--Self-Forcing/snapshots/*/checkpoints/self_forcing_dmd.pt"
WAN13B = dict(model_type="t2v", patch_size=(1, 2, 2), text_len=512, in_dim=16, dim=1536, ffn_dim=8960, freq_dim=256,
              text_dim=4096, out_dim=16, num_heads=12, num_layers=30, local_attn_size=-1, sink_size=0, qk_norm=True,
              cross_attn_norm=True, eps=1e-6)
STEPS = (1000, 750, 500, 250)
FRAMES_PER_CHUNK = 3
FRAME_TOKENS = 1560


def load_sf_transformer(dtype, ckpt=SF_SRC, key="generator_ema"):
    from vendor.self_forcing.causal_model import CausalWanModel
    m = CausalWanModel(**WAN13B)
    sd = torch.load(glob.glob(os.path.join(HF_CACHE, ckpt))[0], map_location="cpu", weights_only=False)[key]
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    m.load_state_dict(sd, strict=True)
    return m.to(dtype).eval()


def _schedule(shift=5.0, n=1000):
    """FlowMatchScheduler(shift, sigma_min=0, extra_one_step=True).set_timesteps(1000) of the official code."""
    s = torch.linspace(1.0, 0.0, n + 1)[:-1]
    sig = shift * s / (1 + (shift - 1) * s)
    return sig, sig * n


def sf_sample(runner, prompt, seed):
    pipe, dev, tf = runner.pipe, runner.device, runner.transformer
    pe, _ = pipe.encode_prompt(prompt=prompt, do_classifier_free_guidance=False, num_videos_per_prompt=1,
                               max_sequence_length=512, device=dev)
    pe = pe.to(torch.bfloat16)
    kw = runner.call_kw
    n_lat = (kw["num_frames"] - 1) // 4 + 1
    h, w = kw["height"] // 8, kw["width"] // 8
    assert n_lat % FRAMES_PER_CHUNK == 0
    sig, ts = _schedule()
    sig, ts = sig.to(dev), ts.to(dev)
    steps = kw.get("timesteps") or STEPS[: runner.steps]          # a subset of the trained steps (D3 step drops)
    tall = torch.cat([ts, ts.new_zeros(1)])
    tlist = tall[1000 - torch.tensor(list(steps))]
    rest = kw.get("timesteps_rest")                               # chunks after the first (context-anchored)
    tlist_rest = tall[1000 - torch.tensor(list(rest))] if rest else tlist
    per_chunk = kw.get("chunk_timesteps")                         # one trained-timestep list per chunk (D26)
    if per_chunk:
        assert len(per_chunk) == n_lat // FRAMES_PER_CHUNK, (len(per_chunk), n_lat // FRAMES_PER_CHUNK)
        per_chunk = [tall[1000 - torch.tensor(list(c))] for c in per_chunk]
    gen = torch.Generator(device=dev).manual_seed(seed)
    noise = torch.randn([1, n_lat, 16, h, w], device=dev, dtype=torch.bfloat16, generator=gen)
    kv = [{"k": torch.zeros([1, n_lat * FRAME_TOKENS, 12, 128], dtype=torch.bfloat16, device=dev),
           "v": torch.zeros([1, n_lat * FRAME_TOKENS, 12, 128], dtype=torch.bfloat16, device=dev),
           "global_end_index": torch.tensor([0], dtype=torch.long, device=dev),
           "local_end_index": torch.tensor([0], dtype=torch.long, device=dev)} for _ in range(30)]
    xc = [{"k": torch.zeros([1, 512, 12, 128], dtype=torch.bfloat16, device=dev),
           "v": torch.zeros([1, 512, 12, 128], dtype=torch.bfloat16, device=dev), "is_init": False} for _ in range(30)]

    def sigma_of(t):
        return sig[torch.argmin((ts - t).abs())].double()

    def call(x_bfchw, t, start):
        tt = torch.ones([1, x_bfchw.shape[1]], device=dev, dtype=torch.int64) * t
        v = tf(x_bfchw.permute(0, 2, 1, 3, 4), tt, context=pe, seq_len=n_lat * FRAME_TOKENS, kv_cache=kv,
               crossattn_cache=xc, current_start=start * FRAME_TOKENS)
        return v.permute(0, 2, 1, 3, 4), tt

    out = torch.zeros_like(noise)
    for c in range(n_lat // FRAMES_PER_CHUNK):
        f0 = c * FRAMES_PER_CHUNK
        x = noise[:, f0:f0 + FRAMES_PER_CHUNK]
        tl = per_chunk[c] if per_chunk else (tlist if c == 0 else tlist_rest)
        for i, t in enumerate(tl):
            v, tt = call(x, t, f0)
            x0 = (x.double() - sigma_of(tt.flatten()[0].float()) * v.double()).to(v.dtype)
            if i < len(tl) - 1:
                s_next = sigma_of(tl[i + 1]).float().reshape(1, 1, 1, 1, 1)      # float32 math as add_noise
                fresh = torch.randn(x0.shape, device=dev, dtype=torch.bfloat16, generator=gen)
                x = ((1 - s_next) * x0 + s_next * fresh).type_as(fresh)
        out[:, f0:f0 + FRAMES_PER_CHUNK] = x0
        call(x0, torch.zeros((), device=dev), f0)            # clean-context cache pass (t = 0)
    vae = pipe.vae
    z = out.permute(0, 2, 1, 3, 4).to(vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(dev, z.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(dev, z.dtype)
    video = vae.decode(z / std + mean, return_dict=False)[0]
    return ((video.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 4, 1)[0].cpu().numpy()   # F, H, W, C in [0, 1]
