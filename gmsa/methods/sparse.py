"""Training-free dynamic block-sparse self-attention (pooled-score block top-k, the block-selection stage shared by
MInference-style block-sparse kernels, SpargeAttn and XAttention), run with a compiled FlexAttention kernel.

For each self-attention call over visual tokens (Lq = Lk >= 1024, no mask) at an active step:
  pad L to a multiple of 128, mean-pool q and k over each 128-token block (padding excluded), score key blocks per
  query block and head with softmax(q_b . k_b / sqrt(d)), keep the top `density` fraction of key blocks per query
  block (always including the diagonal block), and attend exactly within the kept blocks (padding keys masked).
Steps with index < `dense_steps` (per segment) and all cross-attention calls use the stock dense kernel; with
`sparse_steps` (list) only those step indices are sparse (per-step sensitivity diagnostics).
Masked / KV-cached attention (AR models) is passed through dense.

The density is the fraction of key blocks computed; the oracle probe (gmsa.probes.attention) gives the best possible
attention-mass coverage at the same density, so method error can be compared with the oracle bound per model.
"""
import importlib
import math

import torch

from gmsa.methods import register
from gmsa.methods.base import Method

ATTN_MODULE = {"wan": "diffusers.models.transformers.transformer_wan",
               "rcm": "diffusers.models.transformers.transformer_wan",
               "rcm14": "diffusers.models.transformers.transformer_wan",
               "wan22_4s": "diffusers.models.transformers.transformer_wan",
               "wan14": "diffusers.models.transformers.transformer_wan",
               "self_forcing": "vendor.self_forcing.causal_model:attention",
               "anyflow": "diffusers.models.transformers.transformer_anyflow",
               "anyflow_far": "diffusers.models.transformers.transformer_anyflow_far",
               "ltx_dev": "diffusers.models.transformers.transformer_ltx",
               "ltx": "diffusers.models.transformers.transformer_ltx"}
BLOCK = 128
_FLEX = None


def _flex():
    global _FLEX
    if _FLEX is None:
        import torch._dynamo as dynamo
        from torch.nn.attention.flex_attention import flex_attention
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def select_blocks(q, k, density):
    """Pooled-score block selection. q, k: (B, L, H, D). Returns (sel (B, H, nb, nb) bool, padded q/k/v helpers)."""
    b, L, h, d = q.shape
    nb = math.ceil(L / BLOCK)
    pad = nb * BLOCK - L
    qh, kh = (x.transpose(1, 2) for x in (q, k))                         # B, H, L, D
    if pad:
        qh, kh = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (qh, kh))
    cnt = torch.full((nb,), float(BLOCK), device=q.device)
    cnt[-1] = BLOCK - pad
    qb = qh.float().view(b, h, nb, BLOCK, d).sum(3) / cnt[:, None]
    kb = kh.float().view(b, h, nb, BLOCK, d).sum(3) / cnt[:, None]
    s = torch.softmax(qb @ kb.transpose(-1, -2) / math.sqrt(d), -1)     # B, H, nb, nb
    eye = torch.eye(nb, dtype=torch.bool, device=q.device)
    s = s.masked_fill(eye, 2.0)                                           # diagonal always kept
    keep = max(1, math.ceil(density * nb))
    idx = s.topk(keep, -1).indices                                        # B, H, nb, keep
    sel = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)
    return sel, keep / nb


def block_sparse_attention(q, k, v, density, scale=None, sel=None):
    """q, k, v: (B, L, H, D) -> (B, L, H, D); also returns the realised fraction of key blocks computed.
    sel (B, H, nb, nb) bool: use this selection instead of the pooled-score one (D20's oracle)."""
    from torch.nn.attention.flex_attention import BlockMask
    b, L, h, d = q.shape
    nb = math.ceil(L / BLOCK)
    pad = nb * BLOCK - L
    sel, frac = select_blocks(q, k, density) if sel is None else (sel, sel[0, 0, 0].float().mean().item())
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))                  # B, H, L, D
    if pad:
        qh, kh, vh = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (qh, kh, vh))
    # blocks other than the last are "full" (no mask evaluation); the last key block holds the padding -> partial
    full = sel.clone()
    part = torch.zeros_like(sel)
    if pad:
        full[..., -1] = False
        part[..., -1] = sel[..., -1]

    def to_idx(m):
        num = m.sum(-1).to(torch.int32)
        order = torch.argsort((~m).to(torch.int8), dim=-1, stable=True).to(torch.int32)
        return num, order

    pn, pi = to_idx(part)
    fn, fi = to_idx(full)

    def mask_mod(bb, hh, qi, kv):
        return kv < L

    bm = BlockMask.from_kv_blocks(pn, pi, fn, fi, BLOCK_SIZE=BLOCK, mask_mod=mask_mod, seq_lengths=(nb * BLOCK, nb * BLOCK))
    o = _flex()(qh, kh, vh, block_mask=bm, scale=scale)
    return o[:, :, :L].transpose(1, 2), frac


@register
class BlockSparse(Method):
    name = "sparse"

    def __init__(self, density=0.2, dense_steps=0, sparse_steps=None, **cfg):
        super().__init__(density=density, dense_steps=dense_steps, sparse_steps=sparse_steps, **cfg)
        self.density = density
        self.dense_steps = dense_steps
        self.sparse_steps = None if sparse_steps is None else set(sparse_steps)   # per-step sensitivity runs

    def _sparse_now(self):
        if self.sparse_steps is not None:
            return self.step in self.sparse_steps
        return self.step >= self.dense_steps

    def attach(self, runner):
        self.runner = runner
        name, _, attr = ATTN_MODULE[runner.key].partition(":")
        attr = attr or "dispatch_attention_fn"
        mod = importlib.import_module(name)
        orig = getattr(mod, "_gmsa_orig_" + attr, None) or getattr(mod, attr)
        setattr(mod, "_gmsa_orig_" + attr, orig)

        def wrapped(query, key, value, *a, **k):
            if (self.active and self._sparse_now() and k.get("attn_mask") is None
                    and query.shape[1] == key.shape[1] >= 1024):
                out, frac = self._attend(query, key, value, k.get("scale"))
                self.n_sparse += 1
                self.frac_sum += frac
                return out.to(query.dtype)
            if self.active:
                if query.shape[1] == key.shape[1] >= 1024:
                    self.n_dense += 1
                    self._dense_seen(query, key)
            return orig(query, key, value, *a, **k)

        setattr(mod, attr, wrapped)
        runner.transformer._gmsa_attn_patch = (mod, attr, orig)

    def _attend(self, q, k, v, scale):
        return block_sparse_attention(q, k, v, self.density, scale)

    def _dense_seen(self, q, k):
        pass

    def begin_sample(self):
        self.seg, self.step, self.branch, self.last_t = -1, 0, 0, None
        self.active = False
        self.n_sparse = self.n_dense = 0
        self.frac_sum = 0.0

    def on_call(self, info, args, kwargs):
        t = info["t"]
        self.active = not info["prefill"] and t is not None
        if not self.active:
            return
        if self.last_t is None or t > self.last_t + 1e-4:
            self.seg, self.step, self.branch = self.seg + 1, 0, 0
        elif abs(t - self.last_t) <= 1e-4:
            self.branch += 1
        else:
            self.step, self.branch = self.step + 1, 0
        self.last_t = t

    def on_call_end(self):
        pass

    def summary(self):
        n = self.n_sparse + self.n_dense
        return {"name": self.name, "cfg": self.cfg, "sparse_calls": self.n_sparse, "dense_self_calls": self.n_dense,
                "key_block_frac": (self.frac_sum + self.n_dense) / max(n, 1)}
