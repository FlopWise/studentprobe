"""D30: our port of Rectified SpaAttn (arXiv 2511.19835; algorithm read from BienLuky/Rectified-SpaAttn at 7bbc0be,
rectified_spaattn/rectified_wan21_attn.py and gapr_mask.py, 2026-11-06), on the setting of gmsa.methods.sparse.

Per self-attention call over visual tokens: tokens in Hilbert order (their helper, imported from the clone at
$GMSA_EXT/Rectified-SpaAttn/utils), 128-token blocks, mean-pooled q and k, pooled block probabilities P = softmax(q_b.k_b /
sqrt(d)). Kept blocks per query block: the fewest key blocks whose pooled probability sums to `p_remain`, at least
top_k = (1 - sa_drop_rate) * #blocks, plus the Hilbert neighbours of the query block and, for first-frame query blocks,
all first-frame key blocks. The kept blocks are attended exactly (our FlexAttention kernel); the result is scaled by
R = sum of P over kept blocks and over the blocks the GAPR test excludes from rectification, and the remaining blocks
add P x mean-pooled v. The first `dense_layers` self-attention calls of every DiT call stay dense (their distilled-Wan2.1
setting: 2), and calls with step index < `dense_steps` too (the paper's rule: 1).
Their code pools the zero-padded last block; ours excludes padding, as gmsa.methods.sparse does. Speed is read under an
ideal kernel (attention time proportional to the realised fraction of key blocks; selection and rectification free).
"""
import math, os, sys

import torch
import torch.nn.functional as F

from gmsa.methods import register
from gmsa.methods.sparse import BLOCK, BlockSparse, block_sparse_attention

EXT = os.environ.get("GMSA_EXT", "")  # path to the external checkouts; see README "Setup"


def _hilbert(t, h, w, axis_order=("w", "h", "t")):
    sys.path.insert(0, os.path.join(EXT, "Rectified-SpaAttn"))
    from utils.jenga_gilbert import gilbert_block_neighbor_mapping, gilbert_mapping
    _, order = gilbert_mapping(t, h, w, axis_order=axis_order)
    nbr = gilbert_block_neighbor_mapping(t, h, w, axis_order=axis_order)
    order = torch.as_tensor(order, dtype=torch.long)
    return order, torch.argsort(order), torch.as_tensor(nbr).bool()


def gapr_exclude(qblk, kblk, qp, kp):
    """Their GAPR test: True where the pooled correction's estimated error exceeds its gain (block left to R)."""
    b, h, nq, iq, d = qblk.shape
    nk, jk = kblk.shape[2], kblk.shape[3]
    dq = (qblk - qp[..., None, :]).abs().mean(-2)                        # B, H, nq, d
    dk = (kblk - kp[..., None, :]).abs().mean(-2)                        # B, H, nk, d
    err = ((dq @ kp.transpose(-1, -2)).abs() + (qp @ dk.transpose(-1, -2)).abs()) * iq * jk
    gain = iq * jk * (qp @ kp.transpose(-1, -2)).abs()
    return ~(gain > err)


def rectified_attention(q, k, v, scale, p_remain, top_k, nbr, ff_blocks):
    """q, k, v: (B, L, H, D), tokens already in Hilbert order -> (B, L, H, D), realised key-block fraction."""
    b, L, h, d = q.shape
    nb = math.ceil(L / BLOCK)
    pad = nb * BLOCK - L
    qh, kh, vh = (x.transpose(1, 2).float() for x in (q, k, v))           # B, H, L, D
    if pad:
        qh, kh, vh = (F.pad(x, (0, 0, 0, pad)) for x in (qh, kh, vh))
    cnt = torch.full((nb,), float(BLOCK), device=q.device)
    cnt[-1] = BLOCK - pad
    qblk, kblk, vblk = (x.view(b, h, nb, BLOCK, d) for x in (qh, kh, vh))
    qp, kp, vp = (x.sum(3) / cnt[:, None] for x in (qblk, kblk, vblk))
    probs = torch.softmax(qp @ kp.transpose(-1, -2) * (d ** -0.5), -1)   # B, H, nb, nb
    srt, idx = torch.sort(probs, -1, descending=True)
    need = torch.clamp((srt.cumsum(-1) <= p_remain).sum(-1) + 1, min=top_k)
    rank = torch.empty_like(idx).scatter_(-1, idx, torch.arange(nb, device=q.device).expand_as(idx))
    sel = rank < need[..., None]
    sel |= nbr[:nb, :nb].to(q.device)[None, None]
    if ff_blocks > 0:
        sel[:, :, :ff_blocks, :ff_blocks] = True
    keep = sel | gapr_exclude(qblk, kblk, qp, kp)
    R = probs.masked_fill(~keep, 0.0).sum(-1)                              # B, H, nb
    rest = probs.masked_fill(keep, 0.0) @ vp                               # B, H, nb, D
    out, _ = block_sparse_attention(q, k, v, None, scale, sel=sel)        # B, L, H, D, normalised over kept blocks
    R_t = R.repeat_interleave(BLOCK, -1)[..., :L].transpose(1, 2)[..., None]
    rest_t = rest.repeat_interleave(BLOCK, -2)[:, :, :L].transpose(1, 2)
    return out.float() * R_t + rest_t, sel.float().mean().item()


@register
class Rectified(BlockSparse):
    name = "rectified"

    def __init__(self, sa_drop_rate=0.8, p_remain=0.3, dense_layers=2, dense_steps=0, **cfg):
        super().__init__(density=None, dense_steps=dense_steps, sa_drop_rate=sa_drop_rate, p_remain=p_remain,
                         dense_layers=dense_layers, **cfg)
        self.sa_drop_rate, self.p_remain, self.dense_layers = sa_drop_rate, p_remain, dense_layers
        self.layer = 0

    def attach(self, runner):
        super().attach(runner)
        c = runner.call_kw
        self.grid = ((c["num_frames"] - 1) // 4 + 1, c["height"] // 16, c["width"] // 16)
        order, inv, nbr = _hilbert(*self.grid)
        dev = runner.device
        self.order, self.inv, self.nbr = order.to(dev), inv.to(dev), nbr.to(dev)
        n = self.grid[0] * self.grid[1] * self.grid[2]
        nb = math.ceil(n / BLOCK)
        self.top_k = int((1 - self.sa_drop_rate) * nb)
        self.ff_blocks = math.ceil(nb // self.grid[0])                      # as their scripts: blocks of the first latent frame

    def on_call(self, info, args, kwargs):
        super().on_call(info, args, kwargs)
        self.layer = 0

    def _attend(self, q, k, v, scale):
        li, self.layer = self.layer, self.layer + 1
        if li < self.dense_layers:
            o = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)), scale=scale)
            return o.transpose(1, 2), 1.0
        assert q.shape[1] == self.order.numel(), (q.shape, self.grid)
        qo, ko, vo = (x[:, self.order] for x in (q, k, v))
        out, frac = rectified_attention(qo, ko, vo, scale, self.p_remain, self.top_k, self.nbr, self.ff_blocks)
        return out[:, self.inv], frac
