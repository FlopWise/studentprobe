"""Stock-pipeline runner: every model is sampled by its official diffusers pipeline (so the sampler, schedule and
guidance are exactly the released ones); we only add hooks for timing, call/NFE accounting and the block-stack
controller used by caching methods.

Per call of `generate`, the runner reports wall-clock segments measured with device synchronisation:
  text  = text-encoder forwards,  dit = transformer forwards (incl. any method overhead inside the forward),
  vae   = VAE decode,              e2e = whole pipeline call,  other = e2e - text - dit - vae.
"""
import os
import time

import diffusers
import torch

from gmsa.models.base import find_snapshot
from gmsa.models.wan import WAN_NEG

LTX_NEG = "worst quality, inconsistent motion, blurry, jittery, distorted"

# Official / model-card sampling settings. Wan: official Wan2.1 T2V defaults (generate.py): 50 UniPC steps,
# shift 5.0, CFG 5.0, Wan's default negative prompt (TeaCache/MagCache were calibrated under these settings).
SPECS = {
    "wan": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="video", steps=50,
                guidance=5.0, shift=5.0, negative=WAN_NEG, vae_fp32=True,
                call=dict(height=480, width=832, num_frames=81)),
    # Wan2.1-T2V-14B teacher (D10): official 14B DiT with the 1.3B repo's text encoder, VAE, tokenizer and scheduler,
    # which are byte-identical in the two Diffusers repos (14/14 files, LFS sha256); same official sampling as "wan".
    "wan14": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="video", steps=50,
                  guidance=5.0, shift=5.0, negative=WAN_NEG, vae_fp32=True,
                  transformer_repo="Wan-AI/Wan2.1-T2V-14B-Diffusers",
                  call=dict(height=480, width=832, num_frames=81)),
    "anyflow": dict(pipe="AnyFlowPipeline", repo="nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers", kind="video",
                    steps=4, guidance=1.0, call=dict(height=480, width=832, num_frames=81)),
    # FAR uses FlexAttention block masks; uncompiled flex materialises the full score matrix, so we compile the
    # flex kernel (as intended by the model code: masks are built outside the compiled region).
    "anyflow_far": dict(pipe="AnyFlowFARPipeline", repo="nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers", kind="video",
                        steps=4, guidance=1.0, compile_flex=True, call=dict(height=480, width=832, num_frames=81)),
    # rCM (consistency + DMD regulariser) 4-step distilled Wan2.1-1.3B with its official stochastic sampler.
    "rcm": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="video", steps=4, guidance=1.0,
                transformer="rcm", sampler="rcm", vae_fp32=False,       # rCM's inference script decodes in bf16
                call=dict(height=480, width=832, num_frames=81)),
    # rCM 4-step distilled Wan2.1-14B (D9, held-out scale): same sampler, resolution, text encoder and bf16 VAE as rcm;
    # only the DiT differs (dim 5120, 40 blocks, 40 heads vs 1536 / 30 / 12).
    "rcm14": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="video", steps=4, guidance=1.0,
                  transformer="rcm", rcm_size="14B", sampler="rcm", vae_fp32=False,
                  call=dict(height=480, width=832, num_frames=81)),
    # Wan2.2 T2V A14B (D16, two experts: transformer for t >= 875, transformer_2 below) with lightx2v's 4-step LoRAs fused
    # into both. Euler, shift 5, CFG 1, 4 steps (maintainers, Wan2.2-Lightning discussion 5), the step list of their
    # scheduler: t = 1000, 937.5, 833.3, 625, so calls 0-1 use the high-noise expert and calls 2-3 the low-noise one.
    "wan22_4s": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.2-T2V-A14B-Diffusers", kind="video", steps=4, guidance=1.0,
                     euler_grid=(1.0, 0.75, 0.5, 0.25), shift=5.0, vae_fp32=True,
                     lora=("lightx2v/Wan2.2-Lightning", "Wan2.2-T2V-A14B-4steps-lora-250928"),
                     call=dict(height=480, width=832, num_frames=81)),
    # HunyuanVideo-1.5 480p T2V with LightX2V's 4-step DiT (D16, gmsa.models.hy15). Shift: the model card says 9.0 and
    # LightX2V's config file says 5.0; the validation run decides (reports/phase4_prereg.md, D16).
    "hy15_4s": dict(pipe="HunyuanVideo15Pipeline", repo="hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                    kind="video", steps=4, guidance=1.0, transformer="hy15", guider=True,
                    euler_grid=(1.0, 0.75, 0.5, 0.25), shift=9.0, call=dict(num_frames=81)),
    "self_forcing": dict(pipe="WanPipeline", repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="video", steps=4,
                         guidance=1.0, transformer="self_forcing", sampler="self_forcing", vae_fp32=False,
                         call=dict(height=480, width=832, num_frames=81)),
    "klein_base": dict(pipe="Flux2KleinPipeline", repo="black-forest-labs/FLUX.2-klein-base-4B", kind="image",
                       steps=50, guidance=4.0, call=dict(height=1024, width=1024)),
    "klein": dict(pipe="Flux2KleinPipeline", repo="black-forest-labs/FLUX.2-klein-4B", kind="image",
                  steps=4, guidance=1.0, call=dict(height=1024, width=1024)),
    # LTX-Video 0.9.7 13B (second video family): dev (teacher) and its official distilled student, single-scale
    # first pass (no latent upsampler), model-card negative prompt and decode settings for both. The pipeline batches
    # CFG into one transformer call ([uncond; cond]), so a teacher call is two forward-equivalents.
    "ltx_dev": dict(pipe="LTXConditionPipeline", repo="Lightricks/LTX-Video-0.9.7-dev", kind="video", steps=30,
                    guidance=3.0, negative=LTX_NEG, cfg_batched=True,
                    call=dict(height=512, width=704, num_frames=121, decode_timestep=0.05, decode_noise_scale=0.025)),
    "ltx": dict(pipe="LTXConditionPipeline", repo="Lightricks/LTX-Video-0.9.7-distilled", kind="video", steps=7,
                guidance=1.0, negative=LTX_NEG,
                call=dict(height=512, width=704, num_frames=121, decode_timestep=0.05, decode_noise_scale=0.025)),
    # diagnostic D2: the student with a plain decode (no decoder-side denoising: decode_timestep 0, no noise)
    "ltx_nd": dict(pipe="LTXConditionPipeline", repo="Lightricks/LTX-Video-0.9.7-distilled", kind="video", steps=7,
                   guidance=1.0, negative=LTX_NEG,
                   call=dict(height=512, width=704, num_frames=121, decode_timestep=0.0, decode_noise_scale=0.0)),
    "zimage": dict(pipe="ZImagePipeline", repo="Tongyi-MAI/Z-Image", kind="image", steps=50, guidance=4.0,
                   call=dict(height=1024, width=1024)),
    "zimage_turbo": dict(pipe="ZImagePipeline", repo="Tongyi-MAI/Z-Image-Turbo", kind="image", steps=9,
                         guidance=0.0, call=dict(height=1024, width=1024)),
}


class _Timer:
    def __init__(self):
        self.t = {}
        self._t0 = {}

    def start(self, k):
        torch.cuda.synchronize()
        self._t0[k] = time.perf_counter()

    def stop(self, k):
        torch.cuda.synchronize()
        self.t[k] = self.t.get(k, 0.0) + time.perf_counter() - self._t0.pop(k)


class _FixedGridEuler(diffusers.FlowMatchEulerDiscreteScheduler):
    """Flow-match Euler on a student's trained step list (unshifted sigmas; the base class applies `shift`), whatever the
    pipeline asks for: WanPipeline cannot pass sigmas, and the default spacing is not the list these students use."""

    def __init__(self, *a, grid=(), **k):
        super().__init__(*a, **k)
        self.grid = list(grid)

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, **k):
        super().set_timesteps(device=device, sigmas=self.grid)


class PipeRunner:
    def __init__(self, key, device="cuda", dtype=torch.bfloat16, steps=None, guidance=None, shift=None,
                 repo=None, call_overrides=None, vae_fp32=None, euler_grid=None, tae=None, pardecode=None):
        self.key = key
        self.spec = dict(SPECS[key])
        if self.spec.get("compile_flex"):
            import torch._dynamo as dynamo
            import torch.nn.attention.flex_attention as fa
            dynamo.config.cache_size_limit = 64
            if not getattr(fa.flex_attention, "_gmsa_compiled", False):
                compiled = torch.compile(fa.flex_attention, dynamic=False)
                compiled._gmsa_compiled = True
                fa.flex_attention = compiled
        self.kind = self.spec["kind"]
        cls = getattr(diffusers, self.spec["pipe"])
        path = find_snapshot(repo or self.spec["repo"])
        extra = {}
        own_tf = None
        if self.spec.get("transformer") == "rcm":
            from gmsa.models.rcm import load_rcm_transformer
            extra["transformer"] = load_rcm_transformer(dtype, self.spec.get("rcm_size", "1.3B"))
        elif self.spec.get("transformer") == "hy15":
            from gmsa.models.hy15 import load_hy15_transformer
            extra["transformer"] = load_hy15_transformer(dtype, repo or self.spec["repo"])
        elif self.spec.get("transformer_repo"):                # DiT from another repo (wan14: the 14B teacher)
            extra["transformer"] = diffusers.WanTransformer3DModel.from_pretrained(
                find_snapshot(self.spec["transformer_repo"]), subfolder="transformer", torch_dtype=dtype)
        elif self.spec.get("transformer") == "self_forcing":   # not a diffusers class: kept outside the pipeline
            from gmsa.models.self_forcing import load_sf_transformer
            own_tf = load_sf_transformer(dtype)
            extra["transformer"] = None
        self.pipe = cls.from_pretrained(path, torch_dtype=dtype, **extra)
        if vae_fp32 is not None:            # override the as-released VAE precision (matched-VAE timing)
            self.spec["vae_fp32"] = vae_fp32
        if self.spec.get("vae_fp32"):
            self.pipe.vae.to(torch.float32)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = torch.device(device)
        if self.spec.get("lora"):
            lora_repo, sub = self.spec["lora"]
            d = os.path.join(find_snapshot(lora_repo), sub)
            self.pipe.load_lora_weights(d, weight_name="high_noise_model.safetensors", adapter_name="high")
            self.pipe.load_lora_weights(d, weight_name="low_noise_model.safetensors", adapter_name="low",
                                        load_into_transformer_2=True)
            self.pipe.fuse_lora(adapter_names=["high"], components=["transformer"])
            self.pipe.fuse_lora(adapter_names=["low"], components=["transformer_2"])
            self.pipe.unload_lora_weights()
        self.transformer = self.pipe.transformer if own_tf is None else own_tf.to(device)
        # every expert of the model (Wan2.2 has two): hooks and controllers go on all of them
        self.transformers = [self.transformer] + [t for t in [getattr(self.pipe, "transformer_2", None)] if t is not None]
        self.steps = steps or self.spec["steps"]
        self.guidance = self.spec["guidance"] if guidance is None else guidance
        self.shift = self.spec.get("shift") if shift is None else shift
        if euler_grid or self.spec.get("euler_grid"):
            self.pipe.scheduler = _FixedGridEuler(num_train_timesteps=1000, shift=float(self.shift),
                                                  grid=euler_grid or self.spec["euler_grid"])
        elif self.shift is not None:
            sc = self.pipe.scheduler
            if "flow_shift" in sc.config:
                sc.register_to_config(flow_shift=float(self.shift))
            elif "shift" in sc.config:
                sc.register_to_config(shift=float(self.shift))
        if self.spec.get("guider"):            # this pipeline takes its CFG scale from a guider, not a call argument
            self.pipe.guider = self.pipe.guider.new(guidance_scale=float(self.guidance))
        self.call_kw = dict(self.spec["call"])
        self.call_kw.update(call_overrides or {})
        if tae:      # D17: LightX2V's tiny decoder takes the raw latents the pipelines pass to vae.decode (need_scaled)
            from vendor.taehv.tae import TAEHV
            net = TAEHV(os.path.join(find_snapshot("lightx2v/Autoencoders"), tae + ".safetensors")).to(device, torch.bfloat16)

            def tae_decode(latents, *a, **k):
                x = latents.to(torch.bfloat16).transpose(1, 2)
                return (net.decode_video(x, parallel=True, show_progress_bar=False).transpose(1, 2).float() * 2 - 1,)
            self.pipe.vae.decode = tae_decode
        if pardecode:  # D27: context-primed parallel decoding of the full VAE, (segments, warm-up latent frames)
            from gmsa.methods.pardecode import make_decode
            self.pipe.vae.decode = make_decode(self.pipe.vae, *pardecode)
        self.latent_path = None   # D27: when set, the latent passed to vae.decode is saved there (outside the timer)
        self.timer = _Timer()
        self.calls = []          # per transformer call: dict(t=..., prefill=bool)
        self._install_hooks()
        self.controller = None

    # ---------------- hooks ----------------
    def _install_hooks(self):
        def tf_pre(mod, args, kwargs):
            self.timer.start("dit")
            ts = kwargs.get("timestep", args[1] if len(args) > 1 else None)
            flag = kwargs.get("kv_cache_flag") or {}
            info = {"t": float(ts.flatten()[0]) if torch.is_tensor(ts) else None,
                    "prefill": bool(isinstance(flag, dict) and flag.get("is_cache_step", False))}
            if kwargs.get("crossattn_cache") is not None and info["t"] == 0.0:
                info["prefill"] = True               # Self-Forcing: clean-context KV-cache pass at t = 0
            self.calls.append(info)
            if self.controller is not None:
                self.controller.on_call(info, args, kwargs)

        def tf_post(mod, args, kwargs, out):
            self.timer.stop("dit")
            if self.controller is not None:
                self.controller.on_call_end()

        for tf in self.transformers:
            tf.register_forward_pre_hook(tf_pre, with_kwargs=True)
            tf.register_forward_hook(tf_post, with_kwargs=True)

        encs = [getattr(self.pipe, n) for n in ("text_encoder", "text_encoder_2") if getattr(self.pipe, n, None) is not None]
        for enc in encs:
            enc.register_forward_pre_hook(lambda m, a: self.timer.start("text"))
            enc.register_forward_hook(lambda m, a, o: self.timer.stop("text"))

        vae = self.pipe.vae
        orig_decode = vae.decode

        def timed_decode(*a, **k):
            if self.latent_path:
                torch.save((a[0] if a else k["z"]).detach().cpu().clone(), self.latent_path)
            self.timer.start("vae")
            try:
                return orig_decode(*a, **k)
            finally:
                self.timer.stop("vae")
        vae.decode = timed_decode

    def attach(self, controller):
        self.detach()
        self.controller = controller
        if controller is not None:
            controller.attach(self)

    def detach(self):
        """Restore pristine block forwards (stock behaviour)."""
        for tf in self.transformers:
            for b in tf.modules():
                if hasattr(b, "_gmsa_orig_forward"):
                    b.forward = b._gmsa_orig_forward
            h = getattr(tf, "_gmsa_cond_hook", None)
            if h is not None:
                h.remove()
                tf._gmsa_cond_hook = None
        patch = getattr(self.transformer, "_gmsa_attn_patch", None)
        if patch is not None:                    # attention-level methods patch the module's dispatch function
            setattr(patch[0], patch[1], patch[2])
            self.transformer._gmsa_attn_patch = None
        self.controller = None

    @property
    def n_blocks(self):
        from gmsa.methods.stack import adapter_for
        return len(adapter_for(self.transformer).blocks)

    # ---------------- generation ----------------
    @torch.no_grad()
    def generate(self, prompt, seed):
        self.timer.t = {}
        self.calls = []
        if self.controller is not None:
            self.controller.begin_sample()
        kw = dict(self.call_kw)
        kw.update(prompt=prompt, num_inference_steps=self.steps, generator=torch.Generator("cpu").manual_seed(seed),
                  output_type="np")
        if not self.spec.get("guider"):
            kw["guidance_scale"] = self.guidance
        if self.spec.get("negative") is not None:
            kw["negative_prompt"] = self.spec["negative"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if self.spec.get("sampler") == "rcm":
            from gmsa.models.rcm import rcm_sample
            arr = rcm_sample(self, prompt, seed)
        elif self.spec.get("sampler") == "self_forcing":
            from gmsa.models.self_forcing import sf_sample
            arr = sf_sample(self, prompt, seed)
        else:
            out = self.pipe(**kw)
            arr = out.frames[0] if self.kind == "video" else out.images[0]
        torch.cuda.synchronize()
        e2e = time.perf_counter() - t0
        arr = (torch.from_numpy(arr).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        seg = {k: self.timer.t.get(k, 0.0) for k in ("text", "dit", "vae")}
        seg["other"] = e2e - sum(seg.values())
        stats = {"e2e": e2e, "time": seg, "n_calls": len(self.calls),
                 "n_denoise_calls": sum(1 for c in self.calls if not c["prefill"])}
        if self.controller is not None:
            stats["method"] = self.controller.summary()
        return arr, stats
