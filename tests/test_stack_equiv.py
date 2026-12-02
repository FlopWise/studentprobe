"""The block-stack controller must be transparent: with every step computed, outputs equal the stock pipeline
bit-for-bit (for each model). Also smoke-tests TeaCache / MagCache / FBCache / Taylor on one prompt.

Run on the server: .venv/bin/python tests/test_stack_equiv.py <model> [frames]
"""
import sys

import numpy as np
import torch

from gmsa.methods import build
from gmsa.models.pipes import PipeRunner

PROMPT = "A cat walks on the grass, realistic style."


def main(model, frames=17):
    over = {"num_frames": frames} if model in ("wan", "anyflow", "anyflow_far", "rcm", "self_forcing") else {}
    R = PipeRunner(model, call_overrides=over)
    ref, s0 = R.generate(PROMPT, 0)
    print("baseline", {k: round(v, 2) for k, v in s0["time"].items()}, "calls", s0["n_calls"])
    R.attach(build("schedule", compute_steps=list(range(R.steps))))
    out, s1 = R.generate(PROMPT, 0)
    d = np.abs(out.astype(int) - ref.astype(int)).max()
    print("schedule(all) max|diff| =", d, "pattern", s1["method"]["pattern"], "nfe", s1["method"]["nfe_equiv"])
    assert d == 0, "controller not transparent"
    R.attach(build("probe"))
    out, s2 = R.generate(PROMPT, 0)
    assert np.abs(out.astype(int) - ref.astype(int)).max() == 0
    log = s2["method"]["log"]
    print("probe rows", len(log), "first", log[:2])
    for name, cfg in (("teacache", {"thresh": 0.08}), ("magcache", {"thresh": 0.12, "K": 4}),
                      ("fbcache", {"thresh": 0.05}), ("taylor", {"N": 3, "order": 1})):
        if name == "teacache" and not hasattr(R.transformer, "condition_embedder"):
            continue                       # TeaCache's indicator is defined on diffusers-Wan's condition embedder
        if model != "wan" and name in ("teacache", "magcache"):
            cfg = dict(cfg, **({"coef": "none"} if name == "teacache" else {"ratios": [1.0] * R.steps}))
        R.attach(build(name, **cfg))
        out, s = R.generate(PROMPT, 0)
        if s["method"]["pattern"].count(".") == 0:
            assert np.abs(out.astype(int) - ref.astype(int)).max() == 0, f"{name}: all computed but output differs"
        mse = ((out.astype(float) - ref.astype(float)) ** 2).mean()
        psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
        print(f"{name:9s} pattern {s['method']['pattern']} nfe {s['method']['nfe_equiv']:.2f} "
              f"dit {s['time']['dit']:.1f}s psnr {psnr:.2f}")
    R.attach(None)
    out, _ = R.generate(PROMPT, 0)
    assert np.abs(out.astype(int) - ref.astype(int)).max() == 0, "detach did not restore stock behaviour"
    print("OK")


if __name__ == "__main__":
    main(sys.argv[1], *[int(a) for a in sys.argv[2:]])
