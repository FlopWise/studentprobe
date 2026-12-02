"""Registry of acceleration methods (all run through gmsa.bench.generate)."""
from gmsa.methods.base import Baseline, Method

REGISTRY = {"baseline": Baseline}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def build(name, **cfg):
    """Return a method instance; 'baseline' -> None (no controller attached, stock pipeline untouched)."""
    if name == "baseline":
        return None
    import gmsa.methods.stack  # noqa: F401  (registers stack-level methods)
    import gmsa.methods.sparse  # noqa: F401  (registers attention-level methods)
    import gmsa.methods.compose  # noqa: F401
    import gmsa.methods.perturb  # noqa: F401  (diagnostic D2)
    import gmsa.methods.fis  # noqa: F401  (D17)
    import gmsa.methods.selectors  # noqa: F401  (D20)
    import gmsa.methods.rectified  # noqa: F401  (D30)
    return REGISTRY[name](**cfg)
