"""D25/D26 untouched prompt set (registered 2026-11-04): 33 VBench prompts never used in the project, 3 per VBench
dimension file (the 11 files of make_prompts.py), drawn with a fixed seed from prompts outside every committed set.
  cd prompts && python make_fresh33.py      → vbench_fresh33.jsonl (ids vn00–vn32)"""
import glob, json, random

short = [l.rstrip("\n") for l in open("raw/vbench_all_dimension.txt")]
long_ = [l.rstrip("\n") for l in open("raw/vbench_all_dimension_longer.txt")]
idx = {s: i for i, s in enumerate(short)}
dims = ["subject_consistency", "temporal_flickering", "object_class", "multiple_objects", "human_action", "color",
        "spatial_relationship", "scene", "temporal_style", "appearance_style", "overall_consistency"]
seen_short, seen_long = set(), set()
for f in glob.glob("*.jsonl"):
    if f == "vbench_fresh33.jsonl":
        continue
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            seen_short.add(r.get("short", "").strip())
            seen_long.add(r.get("prompt", "").strip())
rng = random.Random(20261104)
used, rows = set(), []
for d in dims:
    ps = [l.strip() for l in open(f"raw/dim_{d}.txt") if l.strip()]
    ps = [p for p in ps if p in idx and idx[p] < len(long_) and p not in seen_short and long_[idx[p]].strip() not in seen_long]
    rng.shuffle(ps)
    k = 0
    for p in ps:
        if p in used:
            continue
        used.add(p)
        rows.append({"id": f"vn{len(rows):02d}", "dim": d, "prompt": long_[idx[p]], "short": p})
        k += 1
        if k == 3:
            break
assert len(rows) == 33
assert not ({r["short"] for r in rows} & seen_short) and not ({r["prompt"].strip() for r in rows} & seen_long)
with open("vbench_fresh33.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "prompts; excluded", len(seen_short), "short and", len(seen_long), "long prompts already in a set")
