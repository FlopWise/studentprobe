"""rCM (Zheng et al., 2510.08431) Wan2.1-T2V-1.3B 480p few-step model with its official sampler
(NVlabs/rcm, rcm/inference/wan2pt1_t2v_rcm_infer.py):
  TrigFlow times [atan(sigma_max), *mid_t, 0] -> RF times t = sin/(cos+sin); x = noise * t0;
  per step: v = net(x, t*1000); x0 = x - t*v; x = (1 - t_next) * x0 + t_next * fresh_noise.
Weights: worstcoder/rcm-Wan rCM_Wan2.1_T2V_{1.3B,14B}_480p.pt (original Wan layout, 'net.' prefix), converted once
to diffusers layout with diffusers' own single-file converter (14B: transformer config of Wan-AI/Wan2.1-T2V-14B-Diffusers;
the official script uses the same sampler and mid times for both sizes). Text encoder / VAE are the base Wan2.1 ones,
shared by 1.3B and 14B; the VAE runs in bf16 as in rCM's script (rcm/tokenizers/wan2pt1.py:
Wan2pt1VAEInterface(dtype=torch.bfloat16)).
"""
import glob, math, os, time

import torch

from gmsa.models.base import HF_CACHE, find_snapshot

RCM_SRC = "models--worstcoder--rcm-Wan/snapshots/*/rCM_Wan2.1_T2V_{}_480p.pt"
RCM_CONV = {"1.3B": os.path.join(HF_CACHE, "gmsa_converted", "rcm_wan2.1_t2v_1.3b_480p_v2.safetensors"),
            "14B": os.path.join(HF_CACHE, "gmsa_converted", "rcm_wan2.1_t2v_14b_480p.safetensors")}
BASE = {"1.3B": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "14B": "Wan-AI/Wan2.1-T2V-14B-Diffusers"}   # 14B: config only


def ensure_converted(size="1.3B"):
    if os.path.exists(RCM_CONV[size]):
        return RCM_CONV[size]
    from safetensors.torch import save_file
    src = glob.glob(os.path.join(HF_CACHE, RCM_SRC.format(size)))[0]
    sd = torch.load(src, map_location="cpu", weights_only=False)
    out = {k[len("net."):] if k.startswith("net.") else k: v for k, v in sd.items()
           if torch.is_tensor(v) and v.dim() > 0 and "accum_" not in k}
    # rCM's patch embedding is an nn.Linear over "(c kt kh kw)"-flattened patches, i.e. exactly Wan's Conv3d kernel
    # flattened; the head's "(kt kh kw d)" output order already matches diffusers' unpatchify.
    w = out["patch_embedding.weight"]
    if w.dim() == 2:
        out["patch_embedding.weight"] = w.reshape(w.shape[0], 16, 1, 2, 2)
    os.makedirs(os.path.dirname(RCM_CONV[size]), exist_ok=True)
    tmp = f"{RCM_CONV[size]}.{os.getpid()}.part"        # concurrent loaders never see a half-written file
    save_file({k: v.contiguous() for k, v in out.items()}, tmp)
    os.replace(tmp, RCM_CONV[size])
    return RCM_CONV[size]


def load_rcm_transformer(dtype, size="1.3B"):
    from diffusers import WanTransformer3DModel
    return WanTransformer3DModel.from_single_file(ensure_converted(size), config=find_snapshot(BASE[size]),
                                                  subfolder="transformer", torch_dtype=dtype)


def rcm_sample(runner, prompt, seed, sigma_max=80.0, mid_t=(1.5, 1.4, 1.0)):
    pipe, dev = runner.pipe, runner.device
    pe, _ = pipe.encode_prompt(prompt=prompt, do_classifier_free_guidance=False, num_videos_per_prompt=1,
                               max_sequence_length=512, device=dev)
    pe = pe.to(runner.transformer.dtype)
    kw = runner.call_kw
    lat_f = (kw["num_frames"] - 1) // 4 + 1
    shape = (1, 16, lat_f, kw["height"] // 8, kw["width"] // 8)
    gen = torch.Generator(device=dev).manual_seed(seed)
    noise = torch.randn(shape, dtype=torch.float32, device=dev, generator=gen)
    mid_t = kw.get("rcm_mid_t", mid_t)                      # grid-matched step drops (D1): a subset of the mid times
    ts = torch.tensor([math.atan(sigma_max), *list(mid_t)[: runner.steps - 1], 0.0], dtype=torch.float64, device=dev)
    ts = torch.sin(ts) / (torch.cos(ts) + torch.sin(ts))
    runner.rcm_ts = ts
    x = noise.to(torch.float64) * ts[0]
    for t_cur, t_next in zip(ts[:-1], ts[1:]):
        v = runner.transformer(hidden_states=x.to(runner.transformer.dtype),
                               timestep=(t_cur.float() * 1000).expand(1).to(runner.transformer.dtype),
                               encoder_hidden_states=pe, return_dict=False)[0].to(torch.float64)
        x = (1 - t_next) * (x - t_cur * v) + t_next * torch.randn(shape, dtype=torch.float32, device=dev, generator=gen)
    vae = pipe.vae
    z = x.to(vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(dev, z.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(dev, z.dtype)
    video = vae.decode(z / std + mean, return_dict=False)[0]
    return ((video.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 4, 1)[0].float().cpu().numpy()   # F, H, W, C in [0,1]
