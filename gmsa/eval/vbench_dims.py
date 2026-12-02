"""VBench quality dimensions per video, computed with the official VBench 0.1.5 code (D15).

Runs in the separate VBench env (scripts/server/vbench_env.sh), not the project env: VBench pins transformers 4.33.2
and numpy < 2. From the project dir after sourcing cluster_env.sh, with the env's python:

  $GMSA_VBENCH_ENV/bin/python -m gmsa.eval.vbench_dims \
      --run runs/p2/anyflow/h/base --run runs/p2/anyflow/h/skip3 [--limit 2] [--official-check]

Dimensions (VBench's own functions, called one video at a time):
- imaging_quality: MUSIQ (SPAQ weights) on every frame, longer side resized to 512 (VBench's default 'longer' mode),
  mean over frames, divided by 100 as VBench does for its reported score.
- motion_smoothness: AMT-S interpolates every odd frame from its even neighbours; (255 - MAE) / 255 against the real
  frames.
- temporal_flickering: (255 - mean absolute difference of consecutive frames) / 255. VBench applies it to static-scene
  prompts; on ours it also falls with motion, so it is read next to RAFT motion (gmsa.eval.metrics).
Writes <run>/vbench.jsonl (one row per video, resumable). --limit N scores only the videos of the first N prompts of the
run's prompt file. --official-check also runs VBench's own evaluate() in custom_input mode on the first run's scored
videos and fails if any per-video value differs from ours by more than 1e-4.
"""
import argparse, json, os, shutil, time

DIMS = ("imaging_quality", "motion_smoothness", "temporal_flickering")
MUSIQ_CKPT = ("pyiqa_model", "musiq_spaq_ckpt-358bb6af.pth")
AMT_CKPT = ("amt_model", "amt-s.pth")


def videos(run, limit=None):
    """(pid, seed, path) of the run's finished videos, optionally only those of the first `limit` prompts."""
    samples = [json.loads(l) for l in open(os.path.join(run, "samples.jsonl"))]
    if limit:
        cfg = json.load(open(os.path.join(run, "config.json")))["args"]
        pids = [json.loads(l)["id"] for l in open(cfg["prompts"]) if l.strip()][:limit]
        samples = [s for s in samples if s["pid"] in pids]
    out = []
    for s in samples:
        p = os.path.join(run, f"{s['pid']}_s{s['seed']}.mp4")
        if os.path.exists(p):
            out.append((s["pid"], s["seed"], p))
    return out


class Scorer:
    def __init__(self):
        import typing
        import torch
        import vbench
        # VBench was written for torch < 2.6; since 2.6 torch.load defaults to weights_only=True, and the AMT-S checkpoint
        # holds a typing.OrderedDict. Allow that one type rather than loading with weights_only=False.
        torch.serialization.add_safe_globals([typing.OrderedDict])
        from vbench.utils import CACHE_DIR
        from pyiqa.archs.musiq_arch import MUSIQ
        from vbench.motion_smoothness import MotionSmoothness
        self.device = torch.device("cuda")
        # as vbench.imaging_quality.compute_imaging_quality and vbench.utils.init_submodules
        self.musiq = MUSIQ(pretrained_model_path=os.path.join(CACHE_DIR, *MUSIQ_CKPT))
        self.musiq.to(self.device)
        self.musiq.training = False
        cfg = os.path.join(os.path.dirname(vbench.__file__), "third_party", "amt", "cfgs", "AMT-S.yaml")
        self.amt = MotionSmoothness(cfg, os.path.join(CACHE_DIR, *AMT_CKPT), self.device)

    def score(self, path):
        import torch
        from vbench.imaging_quality import technical_quality
        from vbench.temporal_flickering import cal_score
        with torch.no_grad():
            _, iq = technical_quality(self.musiq, [path], self.device)
        return {"imaging_quality": iq[0]["video_results"] / 100.0,
                "motion_smoothness": float(self.amt.motion_score(path)),
                "temporal_flickering": float(cal_score(path))}


def official_check(run, rows):
    """VBench's own evaluate() (custom_input) on the same videos; per-video values must match ours."""
    import torch
    import vbench
    from vbench import VBench
    work = os.path.join(run, "vbench_official")
    shutil.rmtree(work, ignore_errors=True)
    vids = os.path.join(work, "videos")
    os.makedirs(vids)
    for r in rows:
        os.symlink(os.path.abspath(os.path.join(run, f"{r['pid']}_s{r['seed']}.mp4")),
                   os.path.join(vids, f"{r['pid']}_s{r['seed']}.mp4"))
    info = os.path.join(os.path.dirname(vbench.__file__), "VBench_full_info.json")
    VBench(torch.device("cuda"), info, work).evaluate(videos_path=vids, name="check", dimension_list=list(DIMS),
                                                     mode="custom_input")
    res = json.load(open(os.path.join(work, "check_eval_results.json")))
    ours = {f"{r['pid']}_s{r['seed']}.mp4": r for r in rows}
    worst = 0.0
    for dim in DIMS:
        for v in res[dim][1]:
            x = v["video_results"] / (100.0 if dim == "imaging_quality" else 1.0)
            worst = max(worst, abs(x - ours[os.path.basename(v["video_path"])][dim]))
    print(f"official check on {run}: {len(rows)} videos, max |ours - official| = {worst:.2e}", flush=True)
    assert worst <= 1e-4, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--official-check", action="store_true")
    args = ap.parse_args()
    S = Scorer()
    for i, run in enumerate(args.run):
        out_path = os.path.join(run, "vbench.jsonl")
        done = {}
        if os.path.exists(out_path):
            for l in open(out_path):
                r = json.loads(l)
                done[(r["pid"], r["seed"])] = r
        todo = videos(run, args.limit)
        t0, n = time.time(), 0
        for pid, seed, p in todo:
            if (pid, seed) in done:
                continue
            done[(pid, seed)] = dict(pid=pid, seed=seed, **S.score(p))
            n += 1
            with open(out_path + ".tmp", "w") as f:
                for r in done.values():
                    f.write(json.dumps(r) + "\n")
            os.replace(out_path + ".tmp", out_path)
        rows = [done[(pid, seed)] for pid, seed, _ in todo if (pid, seed) in done]
        means = {d: round(sum(r[d] for r in rows) / len(rows), 4) for d in DIMS} if rows else {}
        print(run, f"{len(rows)} videos ({n} new, {(time.time() - t0) / max(n, 1):.1f} s each)", means, flush=True)
        if args.official_check and i == 0:
            official_check(run, rows)


if __name__ == "__main__":
    main()
