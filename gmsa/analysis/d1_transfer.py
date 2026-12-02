"""D1 transfer table: for each (model, method) the measured speedup (speed runs, exclusive GPU) next to the quality
change (quality runs, 33 prompts): LPIPS / PSNR to the model's own unaccelerated output, and paired Δ (95% CI) of
aesthetic, DINO subject consistency and CLIP-T vs that output.

  python -m gmsa.analysis.d1_transfer --out runs/summaries/d1_transfer.md

Speedups use the matching speed run's DiT and e2e means over the base speed run of the same model; INT8 is compared
with the compiled bf16 model (eager INT8 is a harness artefact, see D2). Rows without a speed run show '–'.
"""
import argparse, json, os

import numpy as np

from gmsa.analysis.summarize import fmt_diff, load

MODELS = ("wan", "anyflow", "rcm", "anyflow_far", "self_forcing", "klein_base", "klein", "ltx_dev", "ltx")
SPEED_BASE = {"int8dq": "compiled", "compiled_int8dq": "compiled"}
SPEED_NAME = {"int8dq": "compiled_int8dq"}


def speed(model, name):
    p = os.path.join("runs", "p2", model, "speed", name, "speed.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))["summary"]
    return (d["dit"]["mean"], d["e2e"]["mean"]) if d.get("n_valid") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--kind", default="q", help="q (development prompts) or h (held-out prompts, several seeds)")
    args = ap.parse_args()
    lines = ["| model | run | n eval | NFE | DiT× | e2e× | LPIPS→own | PSNR→own | Δaesthetic | Δdino_cons | ΔCLIP-T |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        root = os.path.join("runs", "p2", m, args.kind)
        if not os.path.isdir(os.path.join(root, "base")):
            continue
        Sb, Mb = load(os.path.join(root, "base"))
        for name in sorted(os.listdir(root)):
            S, M = load(os.path.join(root, name))
            if not S or name == "base" or not all("time" in r for r in S.values()):
                continue
            keys = sorted(S)
            nfe = np.mean([(S[k].get("method") or {}).get("nfe_equiv", S[k]["n_denoise_calls"]) for k in keys])
            sp = speed(m, SPEED_NAME.get(name, name)) if args.kind == "q" else None
            sb = speed(m, SPEED_BASE.get(name, "base")) if args.kind == "q" else None
            dit_x = e2e_x = "–"
            if sp and sb:
                dit_x, e2e_x = f"{sb[0] / sp[0]:.2f}", f"{sb[1] / sp[1]:.2f}"
            mk = [k for k in keys if k in M]
            lp = [M[k]["base_lpips"] for k in mk if "base_lpips" in M[k]]
            ps = [M[k]["base_psnr"] for k in mk if "base_psnr" in M[k]]
            cells = [m, name, f"{len(lp)}/{len(keys)}", f"{nfe:.1f}", dit_x, e2e_x,
                     f"{np.mean(lp):.3f}" if lp else "–", f"{np.mean(ps):.1f}" if ps else "–"]
            for c in ("aesthetic", "dino_consistency", "clip_t"):
                pk = [k for k in mk if c in M[k] and k in Mb and c in Mb[k]]
                g = [k[0] for k in pk]
                cells.append(fmt_diff([M[k][c] for k in pk], [Mb[k][c] for k in pk],
                                      groups=g if len(set(g)) < len(g) else None)[0] if len(pk) > 1 else "–")
            lines.append("| " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
