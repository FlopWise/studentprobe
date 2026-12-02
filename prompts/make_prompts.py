"""Build fixed prompt sets (committed; every method uses the same sets).

vbench_diag.jsonl : 66 prompts, 6 per VBench dimension file (11 files), sampled with a fixed seed;
                    'prompt' = GPT-enhanced long version (what Wan is given), 'short' = original VBench prompt.
vbench_tune.jsonl : 8 further prompts (disjoint) for hyper-parameter tuning only.
"""
import json, random

short = [l.rstrip("\n") for l in open("raw/vbench_all_dimension.txt")]
long_ = [l.rstrip("\n") for l in open("raw/vbench_all_dimension_longer.txt")]
assert len(long_) >= len(short) - 1
idx = {s: i for i, s in enumerate(short)}
dims = ["subject_consistency", "temporal_flickering", "object_class", "multiple_objects", "human_action", "color",
        "spatial_relationship", "scene", "temporal_style", "appearance_style", "overall_consistency"]
rng = random.Random(20261007)
used, diag, tune = set(), [], []
for d in dims:
    ps = [l.strip() for l in open(f"raw/dim_{d}.txt") if l.strip()]
    ps = [p for p in ps if p in idx and idx[p] < len(long_)]
    rng.shuffle(ps)
    k = 0
    for p in ps:
        if p in used:
            continue
        used.add(p)
        diag.append({"id": f"vb{len(diag):03d}", "dim": d, "prompt": long_[idx[p]], "short": p})
        k += 1
        if k == 6:
            break
rest = [p for p in short if p not in used and idx[p] < len(long_)]
rng.shuffle(rest)
for p in rest[:8]:
    tune.append({"id": f"vt{len(tune):02d}", "prompt": long_[idx[p]], "short": p})
for name, rows in (("vbench_diag", diag), ("vbench_tune", tune)):
    with open(f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))
assert not ({r["short"] for r in diag} & {r["short"] for r in tune})
