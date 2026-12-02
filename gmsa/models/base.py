"""Model-agnostic runner: sampling loop, schedulers, counters.

A concrete runner provides
  encode(prompt) -> cond dict, init_latents(seed), branches(x, t, i, cond) -> [(name, kwargs)],
  combine(outs, cond) -> velocity, embed(**kwargs) -> state, run_block(i, state), head(state) -> output,
  n_blocks, decode(latents).
Methods (gmsa/methods) decide how each branch output is obtained (full forward, cached, ...).
"""
import glob, os

import torch
from diffusers import (DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler,
                       UniPCMultistepScheduler)

HF_CACHE = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))   # set by scripts/server/cluster_env.sh


def find_snapshot(repo):
    """Local path of a downloaded HF snapshot (or a plain directory)."""
    if os.path.isdir(repo):
        return repo
    snaps = sorted(glob.glob(os.path.join(HF_CACHE, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"{repo} not in {HF_CACHE}")
    return snaps[-1]


class Counters:
    def __init__(self):
        self.reset()

    def reset(self):
        self.forwards = 0          # full transformer forwards (one per CFG branch)
        self.blocks = 0            # transformer blocks actually evaluated
        self.block_slots = 0       # blocks that a full forward would have evaluated
        self.steps = 0             # solver steps
        self.per_step = []         # per step: number of blocks evaluated (all branches)

    def as_dict(self, n_blocks):
        return {"steps": self.steps, "forwards": self.forwards,
                "block_evals": self.blocks, "block_slots": self.block_slots,
                "nfe_equiv": self.blocks / max(n_blocks, 1),
                "block_ratio": self.blocks / max(self.block_slots, 1),
                "per_step_blocks": self.per_step}


class Runner:
    kind = "image"
    default_steps = 50
    default_guidance = 1.0

    def __init__(self, device):
        self.device = torch.device(device)
        self.counters = Counters()

    # ---- defaults that most runners share ----
    def branches(self, x, t, i, cond):
        xin, tt = self.model_input(x, t)
        out = [("cond", {"x": xin, "t": tt, "ctx": cond["cond"]})]
        if cond.get("uncond") is not None and cond["guidance"] > 1.0:
            out.append(("uncond", {"x": xin, "t": tt, "ctx": cond["uncond"]}))
        return out

    def combine(self, outs, cond):
        if "uncond" not in outs:
            return outs["cond"]
        return outs["uncond"] + cond["guidance"] * (outs["cond"] - outs["uncond"])

    def run_block(self, i, st):
        st["h"] = self.block(i, st["h"], st)
        return st

    def full_forward(self, **kw):
        st = self.embed(**kw)
        for i in range(self.n_blocks):
            st = self.run_block(i, st)
        self.counters.forwards += 1
        self.counters.blocks += self.n_blocks
        return self.head(st["h"], st)

    # ---- schedulers ----
    def make_scheduler(self, solver=None, shift=None):
        cfg = dict(self.scheduler_config)
        solver = solver or "default"
        if solver == "default":
            cls = {"UniPCMultistepScheduler": UniPCMultistepScheduler,
                   "FlowMatchEulerDiscreteScheduler": FlowMatchEulerDiscreteScheduler,
                   "DPMSolverMultistepScheduler": DPMSolverMultistepScheduler}[cfg["_class_name"]]
            s = cls.from_config(cfg)
        elif solver == "unipc":
            s = UniPCMultistepScheduler.from_config(cfg) if cfg["_class_name"] == "UniPCMultistepScheduler" else \
                UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0)
        elif solver == "euler":
            s = FlowMatchEulerDiscreteScheduler(shift=cfg.get("flow_shift", cfg.get("shift", 1.0)))
        elif solver == "dpmpp2m":
            s = DPMSolverMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True,
                                            flow_shift=cfg.get("flow_shift", 3.0), algorithm_type="dpmsolver++",
                                            solver_order=2)
        else:
            raise ValueError(solver)
        if shift is not None:
            if hasattr(s.config, "flow_shift") and "flow_shift" in s.config:
                s.register_to_config(flow_shift=float(shift))
            if "shift" in s.config:
                s.register_to_config(shift=float(shift))
                s._shift = float(shift)
        return s

    # ---- the loop ----
    @torch.no_grad()
    def sample(self, latents, cond, method, steps=None, solver=None, shift=None, timesteps_override=None):
        steps = steps or self.default_steps
        sched = self.make_scheduler(solver, shift)
        if timesteps_override is not None:
            sched.set_timesteps(timesteps=timesteps_override, device=self.device)
        else:
            sched.set_timesteps(steps, device=self.device)
        if hasattr(sched, "set_begin_index"):
            sched.set_begin_index(0)
        self.counters.reset()
        self.last_sigmas = [float(s) for s in sched.sigmas]
        method.reset(self, sched)
        for i, t in enumerate(sched.timesteps):
            before = self.counters.blocks
            outs = {name: method.forward(self, name, i, t, kw) for name, kw in self.branches(latents, t, i, cond)}
            self.counters.block_slots += self.n_blocks * len(outs)
            v = self.combine(outs, cond)
            latents = sched.step(v, t, latents, return_dict=False)[0]
            self.counters.steps += 1
            self.counters.per_step.append(self.counters.blocks - before)
        return latents
