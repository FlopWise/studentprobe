"""D20 selector checks on real q/k/v shapes, on a GPU.

  python tests/test_selectors.py     # at density 1 and top_p 1, each path equals dense attention; oracle mass bounds the pooled selection's
"""
import time

import torch

from gmsa.methods.selectors import dynamic_map, kmeans, masked_attention, token_oracle_attention, true_block_mass
from gmsa.methods.sparse import BLOCK, block_sparse_attention, select_blocks


def main():
    torch.manual_seed(0)
    B, L, H, D = 1, 32760, 12, 128
    q, k, v = (torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    k[:, :, :, :8] += 3 * q[:, :, :, :8]
    ref = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2).float()
    err = lambda o: ((o.float() - ref).norm() / ref.norm()).item()
    t0 = time.perf_counter()
    mass = true_block_mass(q, k, None)
    t1 = time.perf_counter()
    nb = mass.shape[-1]
    assert abs(mass.sum(-1).mean().item() - BLOCK * (L / (nb * BLOCK))) < 1, "the mass of a query block sums to its token count"
    print(f"true_block_mass {t1 - t0:.2f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    sel_all = torch.ones(1, H, nb, nb, dtype=torch.bool, device="cuda")
    e = err(block_sparse_attention(q, k, v, 1.0, sel=sel_all)[0])
    print(f"oracle block, all selected: rel err {e:.4f}")
    assert e < 0.05
    pooled = select_blocks(q, k, 0.2)[0][0]
    keep = pooled[0, 0].sum().item()
    top = mass.topk(keep, -1).indices
    o = torch.zeros_like(mass, dtype=torch.bool).scatter_(-1, top, True)
    mp, mo = (mass * pooled).sum().item(), (mass * o).sum().item()
    print(f"mass kept at density 0.2: pooled {mp / mass.sum().item():.4f}, oracle {mo / mass.sum().item():.4f}")
    assert mo >= mp
    t0 = time.perf_counter()
    e = err(token_oracle_attention(q, k, v, 1.0, None))
    print(f"token oracle, density 1: rel err {e:.4f}, {time.perf_counter() - t0:.2f} s")
    assert e < 0.05
    t0 = time.perf_counter()
    token_oracle_attention(q, k, v, 0.2, None)
    print(f"token oracle, density 0.2: {time.perf_counter() - t0:.2f} s per call")
    qh, kh = (x[0].transpose(0, 1).float() for x in (q, k))
    g = torch.Generator("cpu").manual_seed(0)
    t0 = time.perf_counter()
    ql, qc, _ = kmeans(qh, 200, 50, gen=g)
    kl, kc, ks = kmeans(kh, 1000, 50, gen=g)
    print(f"k-means, 50 iterations: {time.perf_counter() - t0:.2f} s")
    dm = dynamic_map(qc, kc, ks, 1.0, 1.0)
    assert dm.all(), "top_p 1 with minimum ratio 1 keeps every cluster"
    out, frac = masked_attention(q, k, v, ql, kl, dm, None)
    e = err(out)
    print(f"sap, everything kept: frac {frac:.3f}, rel err {e:.4f}")
    assert e < 0.05 and frac == 1.0
    t0 = time.perf_counter()
    out, frac = masked_attention(q, k, v, ql, kl, dynamic_map(qc, kc, ks, 0.9, 0.10), None)
    print(f"sap, top_p 0.9: pair fraction {frac:.3f}, {time.perf_counter() - t0:.2f} s per call")
    print("selectors ok, peak", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB")


if __name__ == "__main__":
    main()
