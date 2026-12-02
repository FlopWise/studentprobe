"""D27: context-primed parallel decoding of a causal video VAE (diffusers AutoencoderKLWan).

The stock decoder runs its causal 3D convolutions one latent frame at a time (21 steps for 81 frames), each step small
enough to leave a large GPU idle. Here the latent sequence is split into S temporal cores; every core after the first is
prefixed with at least w latent frames of context that fill the causal caches, all windows are decoded as one batch in
max-window-length steps, the context frames' outputs are dropped and the cores are concatenated. The first window starts at
frame 0, so it is exact; later windows differ from the sequential decode only through caches primed by w frames instead
of the whole history. w >= 1 is required: a window's first latent frame is decoded as a first chunk (one pixel frame
instead of four), which is only allowed for a discarded context frame or for frame 0.
"""
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify


def layout(T, segments, warmup):
    """Windows (start, keep_from, keep_to) in latent frames, all of the same length Lw."""
    assert segments >= 1 and (segments == 1 or warmup >= 1)
    c = [round(T * s / segments) for s in range(segments + 1)]
    Lw = max([c[1] - c[0]] + [c[s + 1] - c[s] + warmup for s in range(1, segments)])
    Lw = min(Lw, T)
    wins = [(0, 0, c[1])]
    for s in range(1, segments):
        a = max(0, c[s + 1] - Lw)
        wins.append((a, c[s], c[s + 1]))
    return Lw, wins


def _pix(j, f):
    """Pixel frames of window-relative latent frame j (frame 0 of a window is decoded as a first chunk)."""
    return (0, 1) if j == 0 else (1 + f * (j - 1), 1 + f * j)


@torch.no_grad()
def parallel_decode(vae, z, segments, warmup):
    b, _, T, _, _ = z.shape
    assert b == 1, "one video at a time"
    if segments <= 1 or T <= 1:
        return vae._decode(z, return_dict=False)[0]
    Lw, wins = layout(T, segments, warmup)
    vae.clear_cache()
    x = vae.post_quant_conv(z)                      # 1x1x1 causal conv: frame-local, safe before slicing
    xw = torch.cat([x[:, :, a:a + Lw] for a, _, _ in wins], 0)
    outs = []
    for i in range(Lw):
        vae._conv_idx = [0]
        outs.append(vae.decoder(xw[:, :, i:i + 1], feat_cache=vae._feat_map, feat_idx=vae._conv_idx,
                                first_chunk=(i == 0)))
    vae.clear_cache()
    out = torch.cat(outs, 2)
    del outs
    if vae.config.patch_size is not None:
        out = unpatchify(out, patch_size=vae.config.patch_size)
    f = (out.shape[2] - 1) // (Lw - 1) if Lw > 1 else 1
    parts = []
    for k, (a, lo, hi) in enumerate(wins):
        p0, p1 = _pix(lo - a, f)[0], _pix(hi - 1 - a, f)[1]
        parts.append(out[k:k + 1, :, p0:p1])
    return torch.clamp(torch.cat(parts, 2), min=-1.0, max=1.0)


def make_decode(vae, segments, warmup):
    """A drop-in for vae.decode(z, return_dict=...)."""
    from diffusers.models.autoencoders.vae import DecoderOutput

    def decode(z, return_dict=True, **_):
        video = parallel_decode(vae, z, segments, warmup)
        return (video,) if not return_dict else DecoderOutput(sample=video)
    return decode
