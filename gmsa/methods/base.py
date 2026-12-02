"""Method interface. A method decides how each CFG branch output is produced at step i."""


class Method:
    name = "baseline"

    def __init__(self, **cfg):
        self.cfg = cfg

    def reset(self, runner, scheduler):
        self.n_steps = len(scheduler.timesteps)
        self.timesteps = scheduler.timesteps

    def forward(self, runner, branch, i, t, kw):
        return runner.full_forward(**kw)

    def describe(self):
        return {"name": self.name, **self.cfg}


class Baseline(Method):
    name = "baseline"
