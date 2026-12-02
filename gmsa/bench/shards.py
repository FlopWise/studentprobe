"""Split long generation jobs into short prompt shards, and merge finished shards back.

  .venv/bin/python -m gmsa.bench.shards split --match '_wan_' --size 4     # rewrite pending jobs as shard jobs
  .venv/bin/python -m gmsa.bench.shards merge                              # merge every complete *.shards dir

split: a pending job whose command runs gmsa.bench.generate (quality mode) with --out D is replaced by jobs
"<ts>_sh_<name>_o<k>" running the same command with --offset k --limit size --out D.shards/o<k>; each shard keeps
the original job's mtime (queue order). The original job file is moved to runs/queue/sharded/. Prompts already in
D/samples.jsonl are not regenerated (their shards are skipped if fully covered).
Each shard writes its own directory: concurrent appends to one file from two hosts on the shared filesystem are not
safe. merge: once every shard of D.shards is complete, media files are moved into D, samples are appended (prompts
already in D are kept, not duplicated), D/config.json is written from shard o0 with offset 0 / limit None and the
shard list, and D.shards is renamed D.shards_merged (kept for the record).
"""
import argparse, glob, json, os, re, shlex, shutil, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
Q = os.path.join(ROOT, "runs", "queue")


def n_prompts(path, seeds="0"):
    return sum(1 for l in open(os.path.join(ROOT, path)) if l.strip()), len(str(seeds).split(","))


def done_keys(run):
    p = os.path.join(run, "samples.jsonl")
    return {(r["pid"], r["seed"]) for r in map(json.loads, open(p))} if os.path.exists(p) else set()


def split(match, size, dry=False):
    os.makedirs(os.path.join(Q, "sharded"), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(Q, "pending"))):
        if not re.search(match, f) or "_sh_" in f:
            continue
        path = os.path.join(Q, "pending", f)
        lines = open(path).read().splitlines()
        cmd = [l for l in lines if "gmsa.bench.generate" in l]
        if len(cmd) != 1 or "--speed" in cmd[0] or "--offset" in cmd[0] or "--limit" in cmd[0]:
            continue
        toks = shlex.split(cmd[0])
        out = toks[toks.index("--out") + 1]
        prompts = toks[toks.index("--prompts") + 1]
        seeds = toks[toks.index("--seeds") + 1] if "--seeds" in toks else "0"
        n, _ = n_prompts(prompts)
        rows = [json.loads(l)["id"] for l in open(os.path.join(ROOT, prompts)) if l.strip()]
        have = done_keys(os.path.join(ROOT, out))
        mt = os.path.getmtime(path)
        name = f.split("_", 1)[1][:-4]
        made = 0
        for k in range(0, n, size):
            need = [(p, int(s)) for p in rows[k:k + size] for s in seeds.split(",")]
            if all(x in have for x in need):
                continue
            new = list(toks)
            new[new.index("--out") + 1] = f"{out}.shards/o{k}"
            new += ["--offset", str(k), "--limit", str(size)]
            jf = os.path.join(Q, "pending", f"{f.split('_')[0]}_sh_{name}_o{k:03d}.job")
            if not dry:
                open(jf, "w").write("set -e\n" + shlex.join(new) + "\n")
                os.utime(jf, (mt, mt))
            made += 1
        print(("would split " if dry else "split ") + f + f" -> {made} shards of {size} ({out})")
        if not dry:
            shutil.move(path, os.path.join(Q, "sharded", f))


def shard_complete(d):
    try:
        a = json.load(open(os.path.join(d, "config.json")))["args"]
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    n, ns = n_prompts(a["prompts"], a.get("seeds", "0"))
    want = max(0, min(a["limit"], n - a["offset"])) * ns
    return len(done_keys(d)) >= want


def merge(dry=False):
    for sd in sorted(glob.glob(os.path.join(ROOT, "runs", "p2", "*", "*", "*.shards"))):
        target = sd[: -len(".shards")]
        shards = sorted(glob.glob(os.path.join(sd, "o*")))
        if not shards:
            continue
        a0 = json.load(open(os.path.join(shards[0], "config.json")))["args"] if os.path.exists(
            os.path.join(shards[0], "config.json")) else None
        if a0 is None:
            continue
        n, ns = n_prompts(a0["prompts"], a0.get("seeds", "0"))
        rows = [json.loads(l)["id"] for l in open(os.path.join(ROOT, a0["prompts"])) if l.strip()]
        size = a0["limit"]
        have = done_keys(target)
        expected = [k for k in range(0, n, size)
                    if not all((p, int(s)) in have for p in rows[k:k + size] for s in str(a0.get("seeds", "0")).split(","))]
        present = {int(os.path.basename(s)[1:]) for s in shards}
        if not set(expected) <= present or not all(shard_complete(os.path.join(sd, f"o{k}")) for k in expected):
            continue
        print(("would merge " if dry else "merge ") + sd + f" ({len(expected)} shards) -> {target}")
        if dry:
            continue
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "samples.jsonl"), "a") as out:
            for k in expected:
                d = os.path.join(sd, f"o{k}")
                for l in open(os.path.join(d, "samples.jsonl")):
                    r = json.loads(l)
                    if (r["pid"], r["seed"]) in have:
                        continue
                    for m in glob.glob(os.path.join(d, f"{r['pid']}_s{r['seed']}*")):
                        os.replace(m, os.path.join(target, os.path.basename(m)))
                    out.write(l if l.endswith("\n") else l + "\n")
                    have.add((r["pid"], r["seed"]))
        cfg = json.load(open(os.path.join(sd, f"o{expected[0]}", "config.json")))
        cfg["args"]["offset"], cfg["args"]["limit"] = 0, None
        cfg["merged_from_shards"] = [f"o{k}" for k in expected]
        if not os.path.exists(os.path.join(target, "config.json")):
            json.dump(cfg, open(os.path.join(target, "config.json"), "w"), indent=1, default=str)
        else:   # keep the original config, record the merge
            c = json.load(open(os.path.join(target, "config.json")))
            c["args"]["offset"], c["args"]["limit"] = 0, None
            c["merged_from_shards"] = cfg["merged_from_shards"]
            json.dump(c, open(os.path.join(target, "config.json"), "w"), indent=1, default=str)
        os.rename(sd, sd + "_merged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "merge"])
    ap.add_argument("--match", default="_wan_")
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    split(args.match, args.size, args.dry) if args.cmd == "split" else merge(args.dry)


if __name__ == "__main__":
    main()
