"""Block-sparse attention checks on real q/k/v shapes and on a model.

  python tests/test_sparse.py            # kernel: density 1 == dense (up to kernel rounding); density sweep error
  python tests/test_sparse.py wan 17     # model: density 1.0 ~ stock output, 0.2 runs, detach restores stock
"""
import sys, time

import numpy as np
import torch


def kernel():
    from gmsa.methods.sparse import block_sparse_attention
    torch.manual_seed(0)
    B, L, H, D = 1, 32760, 12, 128
    q, k, v = (torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    k[:, :, :, :8] += 3 * q[:, :, :, :8]        # some structure
    ref = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
    for dens in (1.0, 0.3, 0.1):
        out, frac = block_sparse_attention(q, k, v, dens)
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(5):
            block_sparse_attention(q, k, v, dens)
        torch.cuda.synchronize(); ts = (time.perf_counter() - t0) / 5
        print(f"density {dens:.1f} frac {frac:.3f} rel err {err:.4f} time {ts * 1e3:.1f} ms")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(5):
        torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)))
    torch.cuda.synchronize(); print(f"sdpa dense {(time.perf_counter() - t0) / 5 * 1e3:.1f} ms")


def model(key, frames=None):
    from gmsa.methods import build
    from gmsa.models.pipes import PipeRunner
    over = {"num_frames": frames} if frames else {}
    R = PipeRunner(key, call_overrides=over)
    p = "A corgi running on a beach at sunset, cinematic."
    a0, s0 = R.generate(p, 0)
    for dens in (1.0, 0.2):
        R.attach(build("sparse", density=dens))
        a, s = R.generate(p, 0)
        d = np.abs(a.astype(int) - a0.astype(int))
        mse = ((a.astype(float) - a0.astype(float)) ** 2).mean()
        print(f"density {dens}: max|diff| {d.max()} psnr {10 * np.log10(255 ** 2 / max(mse, 1e-12)):.2f} "
              f"dit {s['time']['dit']:.1f}s (dense {s0['time']['dit']:.1f}s) {s['method']}")
    R.detach()
    a1, _ = R.generate(p, 0)
    assert np.array_equal(a1, a0), "detach did not restore the stock attention"
    print("OK")


if __name__ == "__main__":
    kernel() if len(sys.argv) == 1 else model(sys.argv[1], *[int(x) for x in sys.argv[2:]])
