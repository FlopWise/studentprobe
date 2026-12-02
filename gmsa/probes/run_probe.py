"""Mechanism probes on a few prompts: oracle attention sparsity (per layer/head) and per-block residual size.

  python -m gmsa.probes.run_probe --model anyflow --prompts prompts/vbench_tune.jsonl --limit 4 \
      --out runs/p2/probes/anyflow.json [--steps 0,1,2,3]

Per transformer call (branch 0 only; AR prefill calls excluded) we record (segment, step, t):
  - attention: top-p% key mass coverage and entropy for sampled queries in every 4th layer (gmsa.probes.attention)
  - blocks: relative residual ||out-in||/||in|| of every block, and cosine(out-in, previous step's out-in)
  - out: the transformer output v (velocity) and input x per call: norms, cosine(v, previous v) and
    ||v - previous v|| / ||previous v||; with the sampler's sigma grid ("sigmas") this gives the local error of reusing
    the previous output, |Δσ_k|·||v_k - v_{k-1}|| / ||x_k|| (diagnostic D2)
Outputs are unchanged (the probe only reads tensors).
"""
import argparse, json, os

import torch

from gmsa.models.pipes import PipeRunner
from gmsa.probes.attention import AttnProbe, patched

TOKEN_BLOCKS = (0, 7, 15, 22, 29)   # blocks where per-token change quantiles are recorded
ATTN_MODULE = {"wan": "diffusers.models.transformers.transformer_wan",
               "anyflow": "diffusers.models.transformers.transformer_anyflow",
               "anyflow_far": "diffusers.models.transformers.transformer_anyflow_far",
               "rcm": "diffusers.models.transformers.transformer_wan",
               "rcm14": "diffusers.models.transformers.transformer_wan",
               "wan14": "diffusers.models.transformers.transformer_wan",
               "wan22_4s": "diffusers.models.transformers.transformer_wan",
               "hy15_4s": "diffusers.models.transformers.transformer_hunyuan_video15",
               "self_forcing": "vendor.self_forcing.causal_model:attention",
               "klein": "diffusers.models.transformers.transformer_flux2",
               "klein_base": "diffusers.models.transformers.transformer_flux2",
               "ltx_dev": "diffusers.models.transformers.transformer_ltx",
               "ltx": "diffusers.models.transformers.transformer_ltx"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--steps", default="", help="comma list of step indices to probe (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-q", type=int, default=256)
    ap.add_argument("--q-seed", type=int, default=0, help="seed of the sampled queries (D21c)")
    ap.add_argument("--n-steps", type=int, help="override the model's step count (D24: AnyFlow on a fine grid)")
    args = ap.parse_args()
    R = PipeRunner(args.model, steps=args.n_steps)
    sel = {int(s) for s in args.steps.split(",") if s != ""}
    # pipelines that batch CFG into one call (LTX: [uncond; cond]) are probed on the conditional element only
    bidx = -1 if R.spec.get("cfg_batched") else 0
    probe = AttnProbe(n_q=args.n_q, seed=args.q_seed, bidx=bidx)
    tf = R.transformer
    # FLUX.2: probe the single-stream blocks (hidden -> hidden over the concatenated text+image tokens)
    if hasattr(tf, "single_transformer_blocks"):
        blocks = list(tf.single_transformer_blocks)
    else:
        from gmsa.methods.stack import adapter_for
        blocks = adapter_for(tf).blocks
    st = {"seg": -1, "step": 0, "branch": 0, "last_t": None, "active": False, "prev": {}}
    block_rows = []

    def pre(mod, a, k):
        ts = k.get("timestep", a[1] if len(a) > 1 else None)
        flag = k.get("kv_cache_flag") or {}
        t = float(ts.flatten()[0])
        prefill = (isinstance(flag, dict) and flag.get("is_cache_step", False)) or \
            (k.get("crossattn_cache") is not None and t == 0.0)          # Self-Forcing's t=0 cache pass
        if prefill:
            st["active"] = False
            probe.new_call(active=False)
            return
        if st["last_t"] is None or t > st["last_t"] + 1e-4:
            st.update(seg=st["seg"] + 1, step=0, branch=0)
        elif abs(t - st["last_t"]) <= 1e-4:
            st["branch"] += 1
        else:
            st.update(step=st["step"] + 1, branch=0)
        st["last_t"] = t
        act = st["branch"] == 0 and (not sel or st["step"] in sel)
        st["active"] = act
        st["cur"] = dict(pid=st.get("pid"), seg=st["seg"], step=st["step"], t=round(t, 2))
        probe.new_call(active=act, **st["cur"])

    R.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    out_rows = []

    def post(mod, a, k, out):
        if not st["active"]:
            return
        v = (out[0] if isinstance(out, tuple) else getattr(out, "sample", out))[bidx].float()   # Self-Forcing: tensor
        x = a[0] if a else k.get("hidden_states")
        row = dict(st["cur"], v_norm=v.norm().item(), x_norm=x[bidx].float().norm().item() if torch.is_tensor(x) else None)
        key = ("v", st["cur"]["seg"])
        if key in st["prev"]:
            pv = st["prev"][key]
            row["v_cos"] = torch.nn.functional.cosine_similarity(v.flatten(), pv.flatten(), dim=0).item()
            row["dv_norm"] = (v - pv).norm().item()
            row["dv_rel"] = row["dv_norm"] / max(pv.norm().item(), 1e-12)
        st["prev"][key] = v
        out_rows.append(row)

    R.transformer.register_forward_hook(post, with_kwargs=True)

    def mk(i):
        def hook(mod, a, k, out):
            if not st["active"]:
                return
            h_in = (a[0] if a else k["hidden_states"])[bidx].float()
            out = out[1] if isinstance(out, tuple) else out
            r = out[bidx].float() - h_in
            key = (st["cur"]["seg"], i)
            row = dict(st["cur"], block=i, rel=(r.norm() / h_in.norm().clamp_min(1e-12)).item())
            if key in st["prev"]:
                pr = st["prev"][key]
                row["cos_prev"] = torch.nn.functional.cosine_similarity(r.flatten(), pr.flatten(), dim=0).item()
                row["rel_change"] = ((r - pr).norm() / pr.norm().clamp_min(1e-12)).item()
                if i in TOKEN_BLOCKS and r.shape == pr.shape:
                    # per-token relative change of this block's residual: how heterogeneous is the step-to-step change?
                    tok = ((r - pr).norm(dim=-1) / pr.norm(dim=-1).clamp_min(1e-6)).flatten()
                    qs = torch.quantile(tok[torch.randperm(tok.numel(), device=tok.device)[:65536]],
                                        torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=tok.device))
                    row["tok_q"] = [round(x, 4) for x in qs.tolist()]
                    row["tok_frac"] = {str(th): (tok < th).float().mean().item() for th in (0.05, 0.1, 0.2, 0.3)}
            st["prev"][key] = r
            block_rows.append(row)
        return hook

    for i, b in enumerate(blocks):
        b.register_forward_hook(mk(i), with_kwargs=True)
    rows = [json.loads(l) for l in open(args.prompts) if l.strip()][: args.limit]
    sigmas = None
    with patched(ATTN_MODULE[args.model], probe):
        for r in rows:
            st.update(pid=r["id"], seg=-1, last_t=None, prev={})
            R.generate(r["prompt"], 0)
            sig = getattr(R.pipe.scheduler, "sigmas", None)
            sigmas = sig.tolist() if torch.is_tensor(sig) else sigmas
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"model": args.model, "attn": probe.records, "blocks": block_rows, "out": out_rows, "sigmas": sigmas},
              open(args.out, "w"))
    print("attn rows", len(probe.records), "block rows", len(block_rows))


if __name__ == "__main__":
    main()
