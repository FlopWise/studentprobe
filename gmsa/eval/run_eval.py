"""Score a run directory: fidelity vs one or more reference runs (same prompt id / seed) and reference-free metrics.

  python -m gmsa.eval.run_eval --run runs/p2/wan/q/teacache_0.08 --ref base=runs/p2/wan/q/base50 \
      --prompts prompts/vbench_diag.jsonl [--motion]
Writes <run>/metrics.jsonl (resumable) and prints means.
"""
import argparse, json, os

import numpy as np

from gmsa.eval.metrics import Metrics, read_media


def media(run, pid, seed):
    for ext in (".mp4", ".png"):
        p = os.path.join(run, f"{pid}_s{seed}{ext}")
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", action="append", default=[], help="name=dir (fidelity reference), repeatable")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--no-free", action="store_true", help="skip reference-free metrics")
    ap.add_argument("--metrics-file", default="metrics.jsonl",
                    help="output file in the run dir (extra references go to their own file: no write races)")
    args = ap.parse_args()
    texts = {}
    for l in open(args.prompts):
        if l.strip():
            r = json.loads(l)
            texts[r["id"]] = r.get("short", r["prompt"])
    refs = dict(x.split("=", 1) for x in args.ref)
    out_path = os.path.join(args.run, args.metrics_file)
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l)
            done[(r["pid"], r["seed"])] = r
    M = Metrics(motion=args.motion)
    samples = [json.loads(l) for l in open(os.path.join(args.run, "samples.jsonl"))]
    for s in samples:
        key = (s["pid"], s["seed"])
        prev = done.get(key, {})
        need_refs = [n for n in refs if f"{n}_psnr" not in prev]
        need_free = (not args.no_free) and "aesthetic" not in prev
        if not need_refs and not need_free:
            continue
        p = media(args.run, *key)
        if p is None:
            continue
        a = read_media(p)
        row = dict(prev, pid=s["pid"], seed=s["seed"])
        for n in need_refs:
            rp = media(refs[n], *key)
            if rp is None:
                continue
            for k, v in M.fidelity(a, read_media(rp)).items():
                row[f"{n}_{k}"] = v
        if need_free:
            row.update(M.reference_free(a, texts[s["pid"]]))
        done[key] = row
        with open(out_path + ".tmp", "w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")
        os.replace(out_path + ".tmp", out_path)
    rows = list(done.values())
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, float)})
    print(args.run, len(rows), {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in keys})


if __name__ == "__main__":
    main()
