"""Wan2.1 text-to-video runner: own sampling loop around the diffusers modules.

The loop reproduces `WanPipeline.__call__` exactly (checked in tests/test_wan_equiv.py) but exposes
- a split transformer forward (embed -> blocks -> head) so cache methods can reuse block-stack outputs,
- per-call counters (full forwards, block evaluations) for NFE accounting,
- separate timing of text encoding, denoising and VAE decoding.
"""
import torch
from diffusers import WanPipeline

from gmsa.models.base import Runner, find_snapshot

# Official Wan2.1 default negative prompt (Wan repo, shared_config.sample_neg_prompt).
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
           "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
           "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


class WanRunner(Runner):
    kind = "video"
    default_steps = 50
    default_guidance = 5.0

    def __init__(self, repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", device="cuda", dtype=torch.bfloat16,
                 height=480, width=832, frames=81, transformer=None):
        super().__init__(device)
        path = find_snapshot(repo)
        kw = {"transformer": transformer} if transformer is not None else {}
        self.pipe = WanPipeline.from_pretrained(path, torch_dtype=dtype, **kw)
        # VAE in fp32 as in the diffusers Wan example / official code.
        self.pipe.vae.to(torch.float32)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.transformer = self.pipe.transformer
        self.dtype = dtype
        self.height, self.width, self.frames = height, width, frames
        self.scheduler_config = dict(self.pipe.scheduler.config)

    # ---------------- conditioning ----------------
    @torch.no_grad()
    def encode(self, prompt, negative_prompt=WAN_NEG, guidance=None):
        g = self.default_guidance if guidance is None else guidance
        pe, ne = self.pipe.encode_prompt(prompt=prompt, negative_prompt=negative_prompt,
                                         do_classifier_free_guidance=g > 1.0, num_videos_per_prompt=1,
                                         max_sequence_length=512, device=self.device)
        return {"cond": pe.to(self.dtype), "uncond": None if ne is None else ne.to(self.dtype), "guidance": g}

    def init_latents(self, seed, batch=1):
        gen = torch.Generator("cpu").manual_seed(seed)
        return self.pipe.prepare_latents(batch, self.transformer.config.in_channels, self.height, self.width,
                                         self.frames, torch.float32, self.device, gen, None)

    # ---------------- transformer (split) ----------------
    def embed(self, x, t, ctx):
        m = self.transformer
        b, c, f, h, w = x.shape
        p_t, p_h, p_w = m.config.patch_size
        rope = m.rope(x)
        hs = m.patch_embedding(x).flatten(2).transpose(1, 2).contiguous()
        temb, tproj, ctx, _ = m.condition_embedder(t, ctx, None, timestep_seq_len=None)
        tproj = tproj.unflatten(1, (6, -1))
        return {"h": hs, "ctx": ctx, "tproj": tproj, "temb": temb, "rope": rope,
                "shape": (b, f // p_t, h // p_h, w // p_w, p_t, p_h, p_w)}

    def block(self, i, h, st):
        return self.transformer.blocks[i](h, st["ctx"], st["tproj"], st["rope"])

    @property
    def n_blocks(self):
        return len(self.transformer.blocks)

    def head(self, h, st):
        m = self.transformer
        shift, scale = (m.scale_shift_table.to(st["temb"].device) + st["temb"].unsqueeze(1)).chunk(2, dim=1)
        h = (m.norm_out(h.float()) * (1 + scale) + shift).type_as(h)
        h = m.proj_out(h)
        b, pf, ph, pw, p_t, p_h, p_w = st["shape"]
        h = h.reshape(b, pf, ph, pw, p_t, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return h.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def model_input(self, x, t):
        return x.to(self.dtype), t.expand(x.shape[0])

    # ---------------- decode ----------------
    @torch.no_grad()
    def decode(self, latents):
        vae = self.pipe.vae
        z = latents.to(vae.device, vae.dtype)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
        video = vae.decode(z / std + mean, return_dict=False)[0]  # b c f h w in [-1, 1]
        return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1).cpu()  # b f h w c
