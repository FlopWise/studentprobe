"""D20: what a better selector could reach, on the setting of gmsa.methods.sparse (first call dense, density as given).

  oracle_block  per query block, the key blocks with the most true attention mass (exact softmax; its cost is not counted)
  oracle_token  per query token, the keys with the most true mass; no block kernel could run this, so it bounds selection itself
  sap           semantic-aware permutation after SVG2 (arXiv 2505.18875, svg-project/Sparse-VideoGen; our port): k-means on q and k
                per head after RoPE, warm-started; key clusters kept by weighted-softmax top-p over centroids, with a minimum ratio.
                Attention is computed exactly on the kept pairs. Its FlashInfer kernel and fast k-means are not reproduced, so seconds
                from this port mean nothing; the scorer gives its speed under an ideal kernel, with k-means free.

All three replace only the selection, so they read as drift at a density, not as deployable methods. Single-branch calls (B = 1) only.
"""
import math

import torch

from gmsa.methods import register
from gmsa.methods.sparse import BLOCK, BlockSparse, block_sparse_attention


def _heads(x):
    return x[0].transpose(0, 1).float()                                  # (1, L, H, D) -> H, L, D


def true_block_mass(q, k, scale, chunk_blocks=8):
    """H, nb, nb: true attention mass of each key block, summed over the tokens of each query block."""
    qh, kh = _heads(q), _heads(k)
    h, L, d = qh.shape
    nb = math.ceil(L / BLOCK)
    s = 1 / math.sqrt(d) if scale is None else scale
    mass = torch.zeros(h, nb, nb, device=q.device)
    kt = kh.transpose(1, 2)
    kb = torch.arange(L, device=q.device) // BLOCK
    for a in range(0, nb, chunk_blocks):
        i, j = a * BLOCK, min((a + chunk_blocks) * BLOCK, L)
        p = torch.bmm(qh[:, i:j], kt).mul_(s).softmax(-1)                # H, n, L
        pk = torch.zeros(h, j - i, nb, device=q.device).index_add_(2, kb, p)
        qb = torch.arange(i, j, device=q.device) // BLOCK
        mass.index_add_(1, qb, pk)
        del p, pk
    return mass


def token_oracle_attention(q, k, v, density, scale, chunk=512):
    qh, kh, vh = _heads(q), _heads(k), _heads(v)
    h, L, d = qh.shape
    keep = max(1, math.ceil(density * L))
    s = 1 / math.sqrt(d) if scale is None else scale
    kt = kh.transpose(1, 2)
    out = []
    for i in range(0, L, chunk):
        lo = torch.bmm(qh[:, i:i + chunk], kt).mul_(s)                   # H, n, L
        if keep < L:                                                      # every key kept: the mask would be all True
            idx = lo.topk(keep, -1).indices
            m = torch.zeros_like(lo, dtype=torch.bool).scatter_(-1, idx, True)
            lo.masked_fill_(~m, float("-inf"))
            del idx, m
        out.append(torch.bmm(lo.softmax(-1), vh))
        del lo
    return torch.cat(out, 1).transpose(0, 1)[None]                       # 1, L, H, D


def kmeans(x, n_clusters, iters, centroids=None, gen=None, tol=1e-4):
    """Euclidean k-means per head. x: H, L, D. Returns (labels H, L; centroids H, C, D; sizes H, C)."""
    h, L, d = x.shape
    if centroids is None:
        idx = torch.randint(0, L, (h, n_clusters), generator=gen).to(x.device)
        centroids = x.gather(1, idx[..., None].expand(-1, -1, d))
    x2 = (x * x).sum(-1, keepdim=True)
    for _ in range(max(iters, 1)):
        labels = (x2 + (centroids * centroids).sum(-1)[:, None] - 2 * torch.bmm(x, centroids.transpose(1, 2))).argmin(-1)
        sums = torch.zeros_like(centroids).scatter_add_(1, labels[..., None].expand(-1, -1, d), x)
        cnt = torch.zeros(h, n_clusters, device=x.device).scatter_add_(1, labels, torch.ones_like(labels, dtype=x.dtype))
        new = torch.where(cnt[..., None] > 0, sums / cnt[..., None].clamp_min(1), centroids)
        shift = (new - centroids).norm(dim=-1).max()
        centroids = new
        if shift < tol:
            break
    return labels, centroids, cnt


def dynamic_map(qc, kc, ksize, top_p, min_kc_ratio):
    """H, Cq, Ck bool: key clusters kept per query cluster. Centroid scores, softmax weighted by key-cluster size, top-p with a minimum."""
    s = torch.bmm(qc, kc.transpose(1, 2)) / math.sqrt(qc.shape[-1])
    p = (s - s.max(-1, keepdim=True).values).exp() * ksize[:, None]
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    srt, idx = p.sort(-1, descending=True)
    cum = srt.cumsum(-1)
    drop = cum > top_p
    drop = torch.cat([torch.zeros_like(drop[..., :1]), drop[..., :-1]], -1)  # the cluster that crosses p stays
    n_min = int(min_kc_ratio * kc.shape[1])
    if n_min > 0:
        drop[..., :n_min] = False
    return torch.zeros_like(p, dtype=torch.bool).scatter_(-1, idx, ~drop)


def masked_attention(q, k, v, qlab, klab, dmap, scale, chunk=1024):
    qh, kh, vh = _heads(q), _heads(k), _heads(v)
    h, L, d = qh.shape
    s = 1 / math.sqrt(d) if scale is None else scale
    kt = kh.transpose(1, 2)
    out, kept = [], 0
    for i in range(0, L, chunk):
        ql = qlab[:, i:i + chunk]
        rows = dmap.gather(1, ql[..., None].expand(-1, -1, dmap.shape[-1]))  # H, n, Ck
        m = rows.gather(2, klab[:, None].expand(-1, ql.shape[1], -1))       # H, n, L
        kept += m.sum().item()
        lo = torch.bmm(qh[:, i:i + chunk], kt).mul_(s).masked_fill_(~m, float("-inf"))
        out.append(torch.bmm(lo.softmax(-1), vh))
        del rows, m, lo
    return torch.cat(out, 1).transpose(0, 1)[None], kept / (h * L * L)


@register
class OracleBlock(BlockSparse):
    name = "oracle_block"

    def _attend(self, q, k, v, scale):
        mass = true_block_mass(q, k, scale)
        keep = max(1, math.ceil(self.density * mass.shape[-1]))
        idx = mass.topk(keep, -1).indices
        sel = torch.zeros_like(mass, dtype=torch.bool).scatter_(-1, idx, True)[None]
        return block_sparse_attention(q, k, v, self.density, scale, sel=sel)


@register
class OracleToken(BlockSparse):
    name = "oracle_token"

    def _attend(self, q, k, v, scale):
        return token_oracle_attention(q, k, v, self.density, scale), self.density


@register
class SAP(BlockSparse):
    name = "sap"

    def __init__(self, top_p=0.9, min_kc_ratio=0.10, num_q=200, num_k=1000, iter_init=50, iter_step=2, first_layers=1, dense_steps=1, seed=0, **cfg):
        super().__init__(density=None, dense_steps=dense_steps, top_p=top_p, min_kc_ratio=min_kc_ratio, num_q=num_q, num_k=num_k,
                         iter_init=iter_init, iter_step=iter_step, first_layers=first_layers, seed=seed, **cfg)
        self.top_p, self.min_kc_ratio, self.num_q, self.num_k = top_p, min_kc_ratio, num_q, num_k
        self.iter_init, self.iter_step, self.first_layers, self.seed_ = iter_init, iter_step, first_layers, seed

    def begin_sample(self):
        super().begin_sample()
        self.cent = {}
        self.gen = torch.Generator("cpu").manual_seed(self.seed_)
        self.layer = 0

    def on_call(self, info, args, kwargs):
        super().on_call(info, args, kwargs)
        self.layer = 0

    def _cluster(self, tag, x):
        key = (self.layer, tag)
        n = self.num_q if tag == "q" else self.num_k
        warm = self.cent.get(key)
        lab, c, cnt = kmeans(x, n, self.iter_step if warm is not None else self.iter_init, warm, self.gen)
        self.cent[key] = c
        return lab, c, cnt

    def _dense_seen(self, q, k):                                         # the official 480p script seeds the centroids on dense steps
        if (self.layer, "q") not in self.cent:
            self._cluster("q", _heads(q))
            self._cluster("k", _heads(k))
        self.layer += 1

    def _attend(self, q, k, v, scale):
        if self.layer < self.first_layers:
            self.layer += 1
            qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
            return torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, scale=scale).transpose(1, 2), 1.0
        ql, qc, _ = self._cluster("q", _heads(q))
        kl, kc, ks = self._cluster("k", _heads(k))
        out, frac = masked_attention(q, k, v, ql, kl, dynamic_map(qc, kc, ks, self.top_p, self.min_kc_ratio), scale)
        self.layer += 1
        return out, frac

    def summary(self):
        s = super().summary()
        s["sparse_pair_frac"] = self.frac_sum / max(self.n_sparse, 1)
        return s
