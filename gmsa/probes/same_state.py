"""D21a: teacher and student on the same states. While the student samples, the teacher runs on each state the student sees (same
latents, time and text; conditional branch), and block residuals are compared.

  python -m gmsa.probes.same_state --student anyflow --teacher wan --prompts prompts/vbench_tune.jsonl --limit 8 --out runs/p2/probes/d21/anyflow.json

Per (pid, call, block): cos_ts, teacher vs student on one state; cos_s and cos_t, each model between the two consecutive states. Outputs are unchanged.
"""
import argparse, inspect, json, os

import torch

from gmsa.methods.stack import adapter_for
from gmsa.models.pipes import PipeRunner


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


def block_hooks(tf, store):
    def mk(i):
        def hook(mod, a, k, out):
            h_in = (a[0] if a else k["hidden_states"]).float()
            o = out[1] if isinstance(out, tuple) else out
            store[i] = (o.float() - h_in)[0].to("cpu", torch.bfloat16)   # 14B: 40 blocks, two models, two calls
        return hook
    return [b.register_forward_hook(mk(i), with_kwargs=True) for i, b in enumerate(adapter_for(tf).blocks)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--offset", type=int, default=0, help="first prompt (D23 runs the held-out prompts in shards)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    S = PipeRunner(args.student)
    T = PipeRunner(args.teacher)
    T.pipe.text_encoder, T.pipe.vae = None, None
    torch.cuda.empty_cache()
    ts_tf = T.transformer
    names = set(inspect.signature(ts_tf.forward).parameters)
    rs, rt = {}, {}
    block_hooks(S.transformer, rs)
    block_hooks(ts_tf, rt)
    st = {"call": -1, "prev_s": {}, "prev_t": {}, "pid": None}
    rows = []

    def post(mod, a, k, out):
        kw = dict(k)
        if a:
            kw["hidden_states"] = a[0]
        kw = {n: v for n, v in kw.items() if n in names}
        x = kw["hidden_states"]
        ch = ts_tf.config.in_channels
        if x.dim() == 5 and x.shape[1] != ch and x.shape[2] == ch:         # AnyFlow: (B, F, C, H, W); Wan: (B, C, F, H, W)
            kw["hidden_states"] = x.transpose(1, 2)
        t = kw["timestep"]
        if torch.is_tensor(t) and t.dim() == 2:                           # AnyFlow: one time per frame, all equal here
            kw["timestep"] = t[:, 0]
        kw["return_dict"] = False
        st["call"] += 1
        c = st["call"]
        with torch.no_grad():
            ts_tf(**kw)
        for i in rs:
            r = dict(pid=st["pid"], call=c, block=i, t=float(torch.as_tensor(t).flatten()[0]), cos_ts=cos(rs[i], rt[i]))
            if i in st["prev_s"]:
                r.update(cos_s=cos(rs[i], st["prev_s"][i]), cos_t=cos(rt[i], st["prev_t"][i]))
            rows.append(r)
        st["prev_s"], st["prev_t"] = dict(rs), dict(rt)

    S.transformer.register_forward_hook(post, with_kwargs=True)
    for line in [json.loads(l) for l in open(args.prompts) if l.strip()][args.offset: args.offset + args.limit]:
        st.update(pid=line["id"], call=-1, prev_s={}, prev_t={})
        S.generate(line["prompt"], 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"student": args.student, "teacher": args.teacher, "rows": rows}, open(args.out, "w"))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
