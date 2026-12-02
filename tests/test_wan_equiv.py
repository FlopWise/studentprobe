"""Our Wan sampling loop must reproduce the stock WanPipeline bit-exactly (same seed, steps, guidance).

Run on the server: .venv/bin/python tests/test_wan_equiv.py [frames] [steps]
"""
import sys, time

import torch

from gmsa.methods import build
from gmsa.models.wan import WAN_NEG, WanRunner


def main(frames=17, steps=8):
    R = WanRunner(frames=frames)
    prompt = "A cat walks on the grass, realistic style."
    seed = 0
    # stock pipeline, latent output
    gen = torch.Generator("cpu").manual_seed(seed)
    lat0 = R.init_latents(seed)
    ref = R.pipe(prompt=prompt, negative_prompt=WAN_NEG, height=R.height, width=R.width, num_frames=frames,
                 num_inference_steps=steps, guidance_scale=5.0, latents=lat0.clone(), output_type="latent").frames
    # ours
    cond = R.encode(prompt)
    lat = R.sample(R.init_latents(seed), cond, build("baseline"), steps=steps)
    d = (lat.float() - ref.float()).abs().max().item()
    print(f"max|ours - stock| = {d:.3e}; forwards={R.counters.forwards} steps={R.counters.steps}")
    # split forward == module forward
    x = lat0.to(R.dtype); t = torch.tensor([500.0], device=R.device)
    a = R.transformer(hidden_states=x, timestep=t, encoder_hidden_states=cond["cond"], return_dict=False)[0]
    b = R.full_forward(x=x, t=t, ctx=cond["cond"])
    print(f"max|split - module| = {(a.float() - b.float()).abs().max().item():.3e}")
    assert d == 0.0 and (a == b).all(), "not bit-exact"
    # init latents identical to the pipeline's own generator path
    gen = torch.Generator("cpu").manual_seed(seed)
    l2 = R.pipe.prepare_latents(1, 16, R.height, R.width, frames, torch.float32, R.device, gen, None)
    assert torch.equal(l2, lat0)
    print("OK bit-exact")


if __name__ == "__main__":
    main(*[int(a) for a in sys.argv[1:]])
