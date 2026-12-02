"""HunyuanVideo-1.5 480p T2V with LightX2V's 4-step checkpoint (D16, a family outside the paper's three).
The checkpoint is a full 8.33B DiT in Tencent's original key format (lightx2v/hy1.5-distill-models, not a Tencent
release; Tencent's own T2V "distilled" model is CFG-distilled and still takes 50 steps). diffusers 0.41 has no single-file
loader for it, so it is converted once with diffusers' own key mapping (vendor/hunyuan15) and loaded strictly. The
community Diffusers repo gives the transformer config, the text encoders and the VAE; its 50-step DiT is not needed here.
"""
import glob, os

import torch

from gmsa.models.base import HF_CACHE, find_snapshot

SRC = "models--lightx2v--hy1.5-distill-models/snapshots/*/hy1.5_t2v_480p_lightx2v_4step.safetensors"
CONV = os.path.join(HF_CACHE, "gmsa_converted", "hy15_t2v_480p_lightx2v_4step.safetensors")


def ensure_converted(config):
    if os.path.exists(CONV):
        return CONV
    from safetensors.torch import load_file, save_file
    from vendor.hunyuan15.convert_transformer import convert_hyvideo15_transformer_to_diffusers
    sd = load_file(glob.glob(os.path.join(HF_CACHE, SRC))[0])
    out = convert_hyvideo15_transformer_to_diffusers(sd, config=config)
    assert not sd, f"unconverted keys: {sorted(sd)[:5]}"
    os.makedirs(os.path.dirname(CONV), exist_ok=True)
    tmp = f"{CONV}.{os.getpid()}.part"        # concurrent loaders never see a half-written file
    save_file({k: v.contiguous() for k, v in out.items()}, tmp)
    os.replace(tmp, CONV)
    return CONV


def load_hy15_transformer(dtype, repo):
    from diffusers import HunyuanVideo15Transformer3DModel
    from safetensors.torch import load_file
    cfg = HunyuanVideo15Transformer3DModel.load_config(find_snapshot(repo), subfolder="transformer")
    with torch.device("meta"):
        tf = HunyuanVideo15Transformer3DModel.from_config(cfg)
    tf.load_state_dict(load_file(ensure_converted(tf.config)), strict=True, assign=True)
    assert not any(x.is_meta for x in list(tf.parameters()) + list(tf.buffers()))
    return tf.to(dtype)
