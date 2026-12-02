"""Oracle attention-sparsity probe.

Patches `dispatch_attention_fn` in a transformer module so that, for selected self-attention calls, we sample
`n_q` random query tokens, compute their exact softmax attention over all keys (post-RoPE q/k as passed to the
kernel) and record, per head, the fraction of attention mass captured by the top-p% keys (p in KEEP), the mass of
the top K keys (K in KABS, D13), plus the attention entropy. This is the upper bound any training-free sparse-attention method can preserve at that density.
The attention output itself is computed by the original kernel (outputs are unchanged).
"""
import contextlib
import importlib
import math

import torch

KEEP = (0.01, 0.05, 0.10, 0.20, 0.30)
KABS = (256, 1024)             # D13: mass of a fixed number of top keys (fraction coverage depends on the key count)
SEL = (0.1, 0.2, 0.3)          # densities for the realised pooled-score block selection (gmsa.methods.sparse)


class AttnProbe:
    def __init__(self, n_q=256, seed=0, every_layer=4, bidx=0):
        self.n_q = n_q
        self.bidx = bidx            # batch element to measure (-1: conditional half of a batched-CFG call)
        self.gen = torch.Generator("cpu").manual_seed(seed)
        self.every_layer = every_layer
        self.records = []
        self.ctx = {}
        self._layer = 0

    def new_call(self, **ctx):
        self.ctx = ctx
        self._layer = 0

    @torch.no_grad()
    def measure(self, q, k, mask=None):
        # q, k: (B, L, H, D) (diffusers dispatch layout). With a KV cache (AR models) Lk > Lq; zero rows are the
        # 128-padding of the flex path and are excluded, and a FlexAttention BlockMask is evaluated exactly through
        # its mask_mod for the sampled queries, so coverage is measured over the keys the model can actually attend.
        layer = self._layer
        self._layer += 1
        if layer % self.every_layer:
            return
        b, lq, h, d = q.shape
        lk = k.shape[1]
        if min(lq, lk) < 1024:             # self-attention over visual tokens only (text cross-attn has 512 keys)
            return
        q, k = q[self.bidx:][:1], k[self.bidx:][:1]
        q_ok = (q[0].float().abs().sum((-1, -2)) > 0).nonzero().flatten()
        k_ok = k[0].float().abs().sum((-1, -2)) > 0
        idx = q_ok[torch.randperm(len(q_ok), generator=self.gen)[: self.n_q].to(q_ok.device)]
        valid = k_ok[None].expand(len(idx), lk)
        if mask is not None and hasattr(mask, "mask_mod"):
            z = torch.zeros((), dtype=torch.int64, device=q.device)
            try:
                mm = mask.mask_mod(z, z, idx[:, None], torch.arange(lk, device=q.device)[None])
                valid = valid & mm.to(torch.bool).expand(len(idx), lk)
            except Exception as e:                   # recorded, never silently ignored
                self.ctx = dict(self.ctx, mask_error=repr(e)[:200])
        qs = q[0, idx].float().transpose(0, 1)          # H, n, D
        ks = k[0].float().transpose(0, 1)               # H, L, D
        logits = torch.bmm(qs, ks.transpose(1, 2)) / d ** 0.5
        logits = logits.masked_fill(~valid[None], float("-inf"))
        p = logits.softmax(-1)                           # H, n, L
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean(-1)
        srt = p.sort(-1, descending=True).values.cumsum(-1)
        nv = valid.sum(-1)                               # n
        cov = {}
        for kp in KEEP:
            pos = (nv.float() * kp).long().clamp_min(1) - 1
            cov[f"cov@{kp}"] = srt.gather(-1, pos[None, :, None].expand(h, -1, 1))[..., 0].mean(-1).cpu().tolist()
        for ka in KABS:
            pos = nv.clamp(max=ka) - 1
            cov[f"covk@{ka}"] = srt.gather(-1, pos[None, :, None].expand(h, -1, 1))[..., 0].mean(-1).cpu().tolist()
        if mask is None and lq == lk:
            # mass captured by the blocks that gmsa.methods.sparse would select (same selection rule, diagonal kept)
            from gmsa.methods.sparse import BLOCK, select_blocks
            kb = torch.arange(lk, device=q.device) // BLOCK
            nb = int(kb[-1]) + 1
            bmass = torch.zeros(p.shape[0], p.shape[1], nb, device=p.device).index_add_(2, kb, p)  # H, n, nb
            bsrt = bmass.sort(-1, descending=True).values.cumsum(-1)
            for dens in SEL:
                sel = select_blocks(q, k, dens)[0][0]                            # H, nb, nb (bool)
                tok = sel[:, (idx // BLOCK)][:, :, kb]                          # H, n, L
                cov[f"sel@{dens}"] = (p * tok).sum(-1).mean(-1).cpu().tolist()
                # per-query block oracle: best `dens` fraction of 128-token key blocks by true mass
                cov[f"blk@{dens}"] = bsrt[..., max(1, math.ceil(dens * nb)) - 1].mean(-1).cpu().tolist()
        self.records.append(dict(self.ctx, layer=layer, L=int(nv.float().mean().item()), Lq=len(q_ok),
                                 entropy=ent.cpu().tolist(), **cov))


@contextlib.contextmanager
def patched(module_name, probe):
    """Patch the attention function of a transformer module: `module` (its dispatch_attention_fn, diffusers models)
    or `module:attr` (e.g. vendor.self_forcing.causal_model:attention); q, k, v in (B, L, H, D) layout either way."""
    module_name, _, attr = module_name.partition(":")
    attr = attr or "dispatch_attention_fn"
    mod = importlib.import_module(module_name)
    orig = getattr(mod, attr)

    def wrapped(query, key, value, *a, **k):
        if probe.ctx.get("active"):
            probe.measure(query, key, k.get("attn_mask"))
        return orig(query, key, value, *a, **k)

    setattr(mod, attr, wrapped)
    try:
        yield probe
    finally:
        setattr(mod, attr, orig)
