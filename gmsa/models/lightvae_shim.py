"""D29: load LightX2V's LightVAE (lightvaew2_1: the Wan2.1 VAE pruned to a quarter of its channels, then trained and
distilled; lightx2v/Autoencoders) with the model code of the LightX2V repository (Apache-2.0), cloned on the server at
$GMSA_EXT/LightX2V (commit 77bb43d, read 2026-11-06). Only the model definition is used; LightX2V's device constant,
environment flag, weight loader and logger are replaced by the stubs below.
"""
import importlib.util, os, sys, types

import torch
from safetensors.torch import load_file

EXT = os.environ.get("GMSA_EXT", "")  # path to the external checkouts; see README "Setup"
VAE_PY = os.path.join(EXT, "LightX2V", "lightx2v", "models", "video_encoders", "hf", "wan", "vae.py")


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _load_module():
    if "gmsa_lightx2v_vae" in sys.modules:
        return sys.modules["gmsa_lightx2v_vae"]
    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, debug=lambda *a, **k: None)
    for pkg in ("lightx2v", "lightx2v.utils", "lightx2v_platform", "lightx2v_platform.base"):
        sys.modules.setdefault(pkg, types.ModuleType(pkg))
    _stub("loguru", logger=log)
    _stub("lightx2v.utils.envs", GET_USE_CHANNELS_LAST_3D=lambda: False)
    _stub("lightx2v.utils.utils", load_weights=lambda path, **k: load_file(path))
    _stub("lightx2v_platform.base.global_var", AI_DEVICE="cuda")
    spec = importlib.util.spec_from_file_location("gmsa_lightx2v_vae", VAE_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gmsa_lightx2v_vae"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_lightvae(path, device="cuda", dtype=torch.bfloat16):
    mod = _load_module()
    model = mod._video_vae(pretrained_path=path, z_dim=16, dtype=dtype, pruning_rate=0.75)
    return model.to(device, dtype).eval().requires_grad_(False)


@torch.no_grad()
def lightvae_decode(model, z):
    """z: latents in VAE space (as passed to diffusers' vae.decode) -> video in [-1, 1], (B, C, F, H, W)."""
    return model.decode(z.to(next(model.parameters()).dtype), scale=[0.0, 1.0]).clamp(-1, 1)
