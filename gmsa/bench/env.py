"""Run metadata and GPU hygiene: every run records code version, software, hardware, and whether the GPU
was shared with another process while it ran (timed runs on a shared GPU are discarded)."""
import json, os, socket, subprocess, time

import torch


def git_rev():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "gmsa", "scripts"]) != 0
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def visible_gpu_uuid(device_index=0):
    """UUID of the physical GPU behind cuda:device_index (respects CUDA_VISIBLE_DEVICES)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    phys = vis.split(",")[device_index] if vis else str(device_index)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    for line in out.strip().splitlines():
        idx, uuid = [x.strip() for x in line.split(",")]
        if idx == phys.strip() or uuid == phys.strip():
            return uuid
    raise RuntimeError(f"GPU {phys} not found")


def other_processes(uuid):
    """PIDs (other than ours) with a compute context on this GPU."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    me = os.getpid()
    pids = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        u, p = [x.strip() for x in line.split(",")]
        if u == uuid and int(p) != me:
            pids.append(int(p))
    return pids


def run_meta(args=None):
    import diffusers, transformers
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "git": git_rev(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "args": vars(args) if args is not None and not isinstance(args, dict) else args,
    }


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


class Segments:
    """Wall-clock segments measured with device synchronisation at boundaries."""

    def __init__(self):
        self.t = {}

    def __call__(self, name):
        seg = self

        class _S:
            def __enter__(self):
                torch.cuda.synchronize()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                torch.cuda.synchronize()
                seg.t[name] = seg.t.get(name, 0.0) + time.perf_counter() - self.t0

        return _S()
