"""Run several independent methods together (D5 stacking), e.g. a step cache (block-stack controller) with block-sparse
attention (attention dispatch patch):  --method compose --method-cfg '{"parts":[{"name":"teacache","thresh":0.08},
{"name":"sparse","density":0.2,"dense_steps":10}]}'. INT8 composes through --quant instead.
At most one block-stack controller may be included (it owns the block forwards)."""
from gmsa.methods import REGISTRY, register
from gmsa.methods.base import Method
from gmsa.methods.stack import StackController


@register
class Compose(Method):
    name = "compose"

    def __init__(self, parts=(), **cfg):
        super().__init__(parts=list(parts), **cfg)
        self.parts = [REGISTRY[p["name"]](**{k: v for k, v in p.items() if k != "name"}) for p in parts]
        assert sum(isinstance(p, StackController) for p in self.parts) <= 1, "one block-stack controller at most"

    def attach(self, runner):
        for p in self.parts:
            p.attach(runner)

    def begin_sample(self):
        for p in self.parts:
            p.begin_sample()

    def on_call(self, info, args, kwargs):
        for p in self.parts:
            p.on_call(info, args, kwargs)

    def on_call_end(self):
        for p in self.parts:
            p.on_call_end()

    def summary(self):
        subs = [p.summary() for p in self.parts]
        out = {"name": self.name, "parts": subs}
        for s in subs:                      # surface the stack controller's NFE accounting at the top level
            for k in ("nfe_equiv", "pattern", "block_evals"):
                if k in s:
                    out[k] = s[k]
        return out
