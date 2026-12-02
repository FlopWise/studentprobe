"""Perturbation-sensitivity probe (exploratory diagnostic D2, reports/phase4_prereg.md): inject a state error of fixed
relative size at one denoising step and measure how much of it survives to the output.

At step k (segment 0, cond branch) the transformer output v_k is replaced by v_k + δ, δ = c·n with n ~ N(0, I) from a
fixed seed. c is set so that the state error after the Euler step, |Δσ_k|·||δ||, equals eps·||x_k||. The output's
LPIPS to the unperturbed sample (same prompt and seed) then measures how strongly the rest of the trajectory and the
decoder amplify an error injected at k. Single-branch (CFG-free) pipelines only.

mode="out" (diagnostic D3; needs no sigma grid, so it also covers samplers without a flow-matching scheduler such as
rCM): δ is scaled to ||δ|| = rel·||v_k||, i.e. an output error of the relative size a stale cache entry would cause.
"""
import torch

from gmsa.methods import register
from gmsa.methods.stack import StackController


@register
class Perturb(StackController):
    name = "perturb"

    def __init__(self, step=1, eps=1e-2, seed=1234, mode="state", rel=0.1, **cfg):
        kw = dict(step=step, seed=seed, mode=mode, **cfg)
        kw.update(eps=eps) if mode == "state" else kw.update(rel=rel)
        super().__init__(**kw)
        self.k, self.eps, self.seed, self.mode_, self.rel = int(step), float(eps), int(seed), mode, float(rel)

    def attach(self, runner):
        super().attach(runner)
        assert not runner.spec.get("cfg_batched") and runner.guidance <= 1.0, "perturb: CFG-free pipelines only"
        for tf in getattr(runner, "transformers", [runner.transformer]):
            old = getattr(tf, "_gmsa_perturb_hook", None)
            if old is not None:
                old.remove()
            tf._gmsa_perturb_hook = tf.register_forward_hook(self._post, with_kwargs=True)

    def _post(self, mod, args, kwargs, out):
        # runs after the runner's own post hook, which already appended self.rec to the log (same dict object)
        if not self.active or self.seg != 0 or self.branch != 0 or self.step != self.k:
            return None
        v = out[0] if isinstance(out, tuple) else out.sample
        x = args[0] if args else kwargs.get("hidden_states")
        x = x.float() if torch.is_tensor(x) else None
        g = torch.Generator(device=v.device).manual_seed(self.seed)
        n = torch.randn(v.shape, generator=g, device=v.device, dtype=torch.float32)
        if self.mode_ == "out":
            dsig = None
            d = n * (self.rel * v.float().norm() / n.norm())
        else:
            if self.runner.spec.get("sampler") == "rcm":      # x_next = (1 - t_next) (x - t v) + t_next noise (D21)
                ts = self.runner.rcm_ts
                dsig = float((1 - ts[self.k + 1]) * ts[self.k])
            else:
                sig = self.runner.pipe.scheduler.sigmas
                dsig = abs(float(sig[self.k]) - float(sig[self.k + 1]))
            d = n * (self.eps * x.norm() / (dsig * n.norm()))
        self.rec.update(perturbed=True, dsig=dsig, x_norm=None if x is None else x.norm().item(),
                        v_norm=v.float().norm().item(),
                        d_norm=d.norm().item())
        v2 = (v.float() + d).to(v.dtype)
        return (v2,) + tuple(out[1:]) if isinstance(out, tuple) else type(out)(sample=v2)

    def summary(self):
        s = super().summary()
        s["perturbed"] = [r for r in self.log if r.get("perturbed")]
        return s
