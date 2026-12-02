"""Server-side helper: queue an evaluation job for every finished quality run whose references are finished too.

  .venv/bin/python -m gmsa.bench.auto_eval --loop 300      # check every 5 min (CPU only; runs on the login shell)

A run directory runs/p2/<model>/<kind>/<name> (kind q, h = held-out prompts, t = tuning prompts, or div) is finished when samples.jsonl
holds one record per (prompt, seed) of its config. References: the model's own runs/p2/<model>/<kind>/base (fidelity
"base") and, for distilled / AR models, the teacher's base run of the same kind ("teacher", only if that run exists;
the A800 q teacher runs are gone, so B200 q runs without one are scored against their own base); div runs are scored
reference-free. A run is (re)queued when its metrics.jsonl lacks a requested reference or metric; evaluation is resumable, so re-queuing only fills gaps.
Eval jobs are given an old mtime so the GPU workers take them before (almost) all pending generation jobs.
"""
import argparse, glob, json, os, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUEUE = os.path.join(ROOT, "runs", "queue")
TEACHER = {"anyflow": "wan", "rcm": "wan", "anyflow_far": "wan", "self_forcing": "wan", "klein": "klein_base",
           "ltx": "ltx_dev"}
NEEDED_FREE = "aesthetic"


def n_expected(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    a = cfg["args"]
    n = sum(1 for l in open(os.path.join(ROOT, a["prompts"])) if l.strip())
    n = max(0, n - a.get("offset", 0))
    if a.get("limit"):
        n = min(n, a["limit"])
    return n * len(str(a.get("seeds", "0")).split(","))


def finished(run):
    try:
        if json.load(open(os.path.join(run, "config.json")))["args"].get("speed"):
            return False
        return sum(1 for _ in open(os.path.join(run, "samples.jsonl"))) >= n_expected(run)
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def queued_or_running(name):
    for d in ("pending", "running"):
        if any(name in f for f in os.listdir(os.path.join(QUEUE, d))):
            return True
    return False


def missing(run, refs):
    p = os.path.join(run, "metrics.jsonl")
    if not os.path.exists(p):
        return True
    rows = [json.loads(l) for l in open(p)]
    if len(rows) < n_expected(run):
        return True
    need = [f"{n}_psnr" for n in refs] + [NEEDED_FREE]
    return any(k not in r for r in rows for k in need)


def scan(dry=False, models=None, kinds=("q", "h", "t", "div")):
    out = []
    for run in sorted(glob.glob(os.path.join(ROOT, "runs", "p2", "*", "*", "*"))):
        model, kind, name = run.split(os.sep)[-3:]
        if kind not in kinds or (models and model not in models) or not finished(run):
            continue
        refs = {}
        if kind != "div" and name != "base":
            refs["base"] = os.path.join(ROOT, "runs", "p2", model, kind, "base")
        teacher = os.path.join(ROOT, "runs", "p2", TEACHER.get(model, ""), kind, "base")
        if kind != "div" and model in TEACHER and os.path.isdir(teacher):
            refs["teacher"] = teacher
        if not all(finished(r) for r in refs.values()):
            continue
        job = f"eval_{model}_{kind}_{name}"
        if queued_or_running(job) or not missing(run, refs):
            continue
        cfg = json.load(open(os.path.join(run, "config.json")))["args"]
        video = not model.startswith("klein")
        cmd = (f".venv/bin/python -m gmsa.eval.run_eval --run {os.path.relpath(run, ROOT)} "
               + " ".join(f"--ref {k}={os.path.relpath(v, ROOT)}" for k, v in refs.items())
               + f" --prompts {cfg['prompts']}" + (" --motion" if video else ""))
        out.append((job, cmd))
        if not dry:
            path = os.path.join(QUEUE, "pending", time.strftime("%m%d%H%M%S") + f"_{job}.job")
            with open(path, "w") as f:
                f.write("set -e\n" + cmd + "\n")
            subprocess.run(["touch", "-d", "2026-10-01 00:00:30", path], check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--kinds", help="comma list of run kinds to scan (default q,h,t,div)")
    ap.add_argument("--models", help="comma list; scan only these (runs mirrored from another account have no videos to evaluate)")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else None
    kinds = args.kinds.split(",") if args.kinds else ("q", "h", "t", "div")
    while True:
        from gmsa.bench.shards import merge
        merge(args.dry)                       # finished prompt shards are merged into their run first
        for job, cmd in scan(args.dry, models, kinds):
            print(time.strftime("%H:%M:%S"), "queued" if not args.dry else "would queue", job, flush=True)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
