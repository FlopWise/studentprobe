"""Block-stack controller: step-level caching / forecasting methods for any DiT whose forward iterates over a block
list (`transformer.blocks`: Wan2.1, AnyFlow, AnyFlow-FAR; `transformer_blocks`: LTX-Video; FLUX.2 and Z-Image via
their own adapters). Each block's `forward` is wrapped; at block 0 the method
decides whether this call computes the stack, skips it (reusing / predicting the stack residual) or computes only
the first block and then decides (First-Block-Cache).

Call context: every transformer call is assigned (segment, step, branch):
  - a new segment starts when the timestep increases (new trajectory: next sample or next AR chunk),
  - consecutive calls with the same timestep are CFG branches (0 = cond, 1 = uncond in WanPipeline),
  - KV-cache prefill calls of AR models (kv_cache_flag.is_cache_step) are passed through untouched.
State (residual caches, accumulators) is kept per (segment, branch).
"""
import numpy as np
import torch

from gmsa.methods import register
from gmsa.methods.base import Method


def _rel_l1(a, b):
    return ((a - b).abs().mean() / b.abs().mean().clamp_min(1e-12)).item()


class StackController(Method):
    name = "stack"

    def __init__(self, probe=False, **cfg):
        super().__init__(probe=probe, **cfg)
        self.probe = probe

    # ---- wiring ----
    def attach(self, runner):
        self.runner = runner
        tfs = getattr(runner, "transformers", [runner.transformer])
        self.ad = adapter_for(tfs[0])
        self.blocks = self.ad.blocks
        self.cur_temb = self.cur_tproj = None
        # Wan2.2's two experts have the same stack length and share this controller's state, so a skipped call of one
        # expert can reuse the residual of the other
        for tf in tfs:
            for i, b in enumerate(adapter_for(tf).blocks):
                # always wrap the pristine forward (re-attaching must not nest wrappers of an older controller)
                if not hasattr(b, "_gmsa_orig_forward"):
                    b._gmsa_orig_forward = b.forward
                b.forward = self._wrap(i, b._gmsa_orig_forward)
            if hasattr(tf, "condition_embedder"):
                old = getattr(tf, "_gmsa_cond_hook", None)
                if old is not None:
                    old.remove()
                tf._gmsa_cond_hook = tf.condition_embedder.register_forward_hook(self._cap_cond)

    def _cap_cond(self, mod, args, out):
        self.cur_temb, self.cur_tproj = out[0], out[1]

    def begin_sample(self):
        self.seg = -1
        self.last_t = None
        self.step = 0
        self.branch = 0
        self.state = {}
        self.log = []
        self.block_evals = 0
        self.active = False

    def on_call(self, info, args, kwargs):
        if info["prefill"] or info["t"] is None:
            self.active = False
            return
        self.active = True
        t = info["t"]
        if self.last_t is None or t > self.last_t + 1e-4:
            self.seg += 1
            self.step = 0
            self.branch = 0
        elif abs(t - self.last_t) <= 1e-4:
            self.branch += 1
        else:
            self.step += 1
            self.branch = 0
        self.last_t = t
        self.t = t
        self.mode = None
        self.rec = {"seg": self.seg, "step": self.step, "branch": self.branch, "t": round(t, 3)}

    def on_call_end(self):
        if self.active:
            self.rec["computed"] = self.mode in ("compute",)
            self.rec["mode"] = self.mode
            self.log.append(self.rec)

    def st(self):
        return self.state.setdefault((self.seg, self.branch), {})

    def _wrap(self, i, orig):
        last = len(self.blocks) - 1
        ad = self.ad

        def f(*a, **k):
            if not self.active:
                return orig(*a, **k)
            if i == 0:
                self.h_in = ad.state_in(a, k)
                self.mode = self.decide(self.h_in)
            if self.mode in ("skip", "skip_tail"):
                if i == last:
                    return ad.emit(self.skip_output(ad.state_in(a, k) if self.mode == "skip_tail" else self.h_in))
                return ad.identity(i, a, k)
            out = orig(*a, **k)
            self.block_evals += 1
            if i == 0 and self.mode == "first":
                self.h0 = ad.state_out(i, out)
                self.mode = self.decide_after_first(self.h_in, self.h0)
                if self.mode == "skip_tail" and last == 0:
                    return ad.emit(self.skip_output(self.h0))
            if i == last and self.mode == "compute":
                self.after_compute(self.h_in, ad.state_out(i, out))
            return out

        return f

    # ---- method interface (defaults = always compute, optional probing) ----
    def decide(self, h_in):
        return "compute"

    def decide_after_first(self, h_in, h0):
        return "compute"

    def skip_output(self, h):
        raise NotImplementedError

    def after_compute(self, h_in, h_out):
        if not self.probe:
            return
        s = self.st()
        r = (h_out - h_in).float()
        rn = r.norm(dim=-1)
        self.rec["res_norm"] = rn.mean().item()
        if s.get("r") is not None:
            pr = s["r"]
            self.rec["res_rel_l1"] = _rel_l1(r, pr)
            self.rec["res_cos"] = torch.nn.functional.cosine_similarity(r, pr, dim=-1).mean().item()
            self.rec["mag_ratio"] = (rn / pr.norm(dim=-1).clamp_min(1e-12)).mean().item()
        if self.cur_temb is not None:
            if s.get("temb") is not None:
                self.rec["temb_rel_l1"] = _rel_l1(self.cur_temb.float(), s["temb"])
                self.rec["tproj_rel_l1"] = _rel_l1(self.cur_tproj.float(), s["tproj"])
            s["temb"], s["tproj"] = self.cur_temb.float(), self.cur_tproj.float()
        self.rec["in_rel_l1"] = _rel_l1(h_in.float(), s["h_in"]) if s.get("h_in") is not None else None
        s["r"], s["h_in"] = r, h_in.float()

    def summary(self):
        n = len(self.blocks)
        calls = [r for r in self.log]
        return {"name": self.name, "cfg": self.cfg, "block_evals": self.block_evals,
                "nfe_equiv": self.block_evals / n, "n_calls": len(calls),
                "computed_calls": sum(1 for r in calls if r["computed"]),
                "pattern": "".join("F" if r["computed"] else "." for r in calls if r["branch"] == 0),
                "log": calls if (self.probe or self.cfg.get("keep_log")) else None}


# ---------------- architecture adapters ----------------
class _Single:
    """Stacks whose blocks map hidden_states -> hidden_states (first positional arg or kwarg)."""
    arg = "hidden_states"

    def __init__(self, blocks):
        self.blocks = blocks

    def _h(self, a, k):
        return a[0] if a else k[self.arg]

    def state_in(self, a, k):
        return self._h(a, k)

    def state_out(self, i, out):
        return out

    def identity(self, i, a, k):
        return self._h(a, k)

    def emit(self, state):
        return state


class _ZImage(_Single):
    arg = "x"


class _Flux2:
    """FLUX.2: double-stream blocks (hidden, encoder) -> (encoder, hidden), then single-stream blocks on the
    concatenation [encoder; hidden]. The stack state is the concatenated tensor."""

    def __init__(self, tf):
        self.nd = len(tf.transformer_blocks)
        self.blocks = list(tf.transformer_blocks) + list(tf.single_transformer_blocks)

    @staticmethod
    def _pair(a, k):
        hid = a[0] if len(a) > 0 else k["hidden_states"]
        enc = a[1] if len(a) > 1 else k.get("encoder_hidden_states")
        return hid, enc

    def state_in(self, a, k):
        hid, enc = self._pair(a, k)
        return hid if enc is None else torch.cat([enc, hid], dim=1)

    def state_out(self, i, out):
        if i < self.nd:
            enc, hid = out
            return torch.cat([enc, hid], dim=1)
        return out

    def identity(self, i, a, k):
        hid, enc = self._pair(a, k)
        return (enc, hid) if i < self.nd else hid

    def emit(self, state):
        return state


class _HunyuanVideo15:
    """HunyuanVideo-1.5: double-stream blocks only, (hidden, encoder) -> (hidden, encoder). The stack state is the
    concatenation [hidden; encoder]; the last block's output is split again for the forward's tuple unpacking."""

    def __init__(self, tf):
        self.blocks = list(tf.transformer_blocks)
        self.n_hidden = None

    @staticmethod
    def _pair(a, k):
        hid = a[0] if len(a) > 0 else k["hidden_states"]
        enc = a[1] if len(a) > 1 else k["encoder_hidden_states"]
        return hid, enc

    def state_in(self, a, k):
        hid, enc = self._pair(a, k)
        self.n_hidden = hid.shape[1]
        return torch.cat([hid, enc], dim=1)

    def state_out(self, i, out):
        return torch.cat(out, dim=1)

    def identity(self, i, a, k):
        return self._pair(a, k)

    def emit(self, state):
        return state[:, :self.n_hidden], state[:, self.n_hidden:]


def adapter_for(tf):
    if type(tf).__name__ == "HunyuanVideo15Transformer3DModel":
        return _HunyuanVideo15(tf)
    if hasattr(tf, "transformer_blocks") and hasattr(tf, "single_transformer_blocks"):
        return _Flux2(tf)
    if hasattr(tf, "layers") and not hasattr(tf, "blocks"):
        return _ZImage(list(tf.layers))
    if hasattr(tf, "transformer_blocks") and not hasattr(tf, "blocks"):     # LTX-Video
        return _Single(list(tf.transformer_blocks))
    return _Single(list(tf.blocks))


@register
class Probe(StackController):
    """Always computes; records residual / input / timestep-embedding statistics per call (mechanism probe)."""
    name = "probe"

    def __init__(self, **cfg):
        super().__init__(probe=True, **cfg)


class _ResidualReuse(StackController):
    """Shared: compute -> store stack residual; skip -> h_in + stored residual."""

    def skip_output(self, h):
        return h + self.st()["res"]

    def after_compute(self, h_in, h_out):
        self.st()["res"] = h_out - h_in
        super().after_compute(h_in, h_out)


WAN13B_TEACACHE = {
    False: dict(coef=[2.39676752e+03, -1.31110545e+03, 2.01331979e+02, -8.29855975e+00, 1.37887774e-01],
                ret_steps=1, cutoff_from_end=1),
    True: dict(coef=[-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
               ret_steps=5, cutoff_from_end=0),
}


@register
class TeaCache(_ResidualReuse):
    """Port of the official TeaCache4Wan2.1 rule (ali-vilab/TeaCache, teacache_generate.py).
    Indicator: relative L1 change of the timestep embedding (e if not use_ret_steps, e0 = time projection if
    use_ret_steps), rescaled by the model's fitted polynomial, accumulated until it exceeds `thresh`.
    The first `ret_steps` steps and the last `cutoff_from_end` steps of each branch are always computed.
    coef='wan1.3b' uses the official coefficients; coef='none' uses the raw relative L1 (identity rescale)."""
    name = "teacache"

    def __init__(self, thresh=0.08, use_ret_steps=False, coef="wan1.3b", gain=None, **cfg):
        super().__init__(thresh=thresh, use_ret_steps=use_ret_steps, coef=coef, gain=gain, **cfg)
        self.gain = gain       # D28: per-call output sensitivity measured on the student; the indicator is multiplied by it
        d = WAN13B_TEACACHE[bool(use_ret_steps)]
        self.ret_steps, self.cutoff_from_end = d["ret_steps"], d["cutoff_from_end"]
        if coef == "wan1.3b":
            self.poly = np.poly1d(d["coef"])
        elif coef == "none":
            self.poly = np.poly1d([1.0, 0.0])
        else:
            self.poly = np.poly1d(coef)
        self.thresh = thresh
        self.use_ret = bool(use_ret_steps)

    def decide(self, h_in):
        s = self.st()
        if self.cur_temb is None:
            raise RuntimeError("TeaCache port needs a Wan-family condition_embedder (timestep embedding)")
        mod = (self.cur_tproj if self.use_ret else self.cur_temb).float()
        n = self.runner.steps
        if self.step < self.ret_steps or self.step >= n - self.cutoff_from_end:
            calc = True
            s["acc"] = 0.0
        else:
            ind = float(self.poly(_rel_l1(mod, s["prev_mod"])))
            if self.gain is not None:
                self.rec["raw_ind"] = ind
                ind *= float(self.gain[self.step])
            s["acc"] = s.get("acc", 0.0) + ind
            self.rec["ind"] = ind
            if s["acc"] < self.thresh and s.get("res") is not None:
                calc = False
            else:
                calc = True
                s["acc"] = 0.0
        s["prev_mod"] = mod.clone()
        return "compute" if calc else "skip"


WAN13B_MAG_RATIOS = np.array([1.0] * 2 + [1.0124, 1.02213, 1.00166, 1.0041, 0.99791, 1.00061, 0.99682, 0.99762, 0.99634, 0.99685, 0.99567, 0.99586, 0.99416, 0.99422, 0.99578, 0.99575, 0.9957, 0.99563, 0.99511, 0.99506, 0.99535, 0.99531, 0.99552, 0.99549, 0.99541, 0.99539, 0.9954, 0.99536, 0.99489, 0.99485, 0.99518, 0.99514, 0.99484, 0.99478, 0.99481, 0.99479, 0.99415, 0.99413, 0.99419, 0.99416, 0.99396, 0.99393, 0.99388, 0.99386, 0.99349, 0.99349, 0.99309, 0.99304, 0.9927, 0.9927, 0.99228, 0.99226, 0.99171, 0.9917, 0.99137, 0.99135, 0.99068, 0.99063, 0.99005, 0.99003, 0.98944, 0.98942, 0.98849, 0.98849, 0.98758, 0.98757, 0.98644, 0.98643, 0.98504, 0.98503, 0.9836, 0.98359, 0.98202, 0.98201, 0.97977, 0.97978, 0.97717, 0.97718, 0.9741, 0.97411, 0.97003, 0.97002, 0.96538, 0.96541, 0.9593, 0.95933, 0.95086, 0.95089, 0.94013, 0.94019, 0.92402, 0.92414, 0.90241, 0.9026, 0.86821, 0.86868, 0.81838, 0.81939])


def _nearest_interp(src, n):
    if n == 1:
        return np.array([src[-1]])
    idx = np.round(np.arange(n) * (len(src) - 1) / (n - 1)).astype(int)
    return src[idx]


@register
class MagCache(_ResidualReuse):
    """Port of the official MagCache4Wan2.1 rule (Zehong-Ma/MagCache, magcache_generate.py).
    ratios='wan1.3b' = official calibrated magnitude ratios (interleaved cond/uncond, 50 steps; nearest
    interpolation for other step counts); or a list (per step, single branch) from our calibration."""
    name = "magcache"

    def __init__(self, thresh=0.12, K=2, retention=0.2, ratios="wan1.3b", **cfg):
        super().__init__(thresh=thresh, K=K, retention=retention,
                         ratios=ratios if isinstance(ratios, str) else "custom", **cfg)
        self.thresh, self.K, self.retention = thresh, K, retention
        self._ratios_src = ratios

    def _ratio(self, step, branch):
        n = self.runner.steps
        if isinstance(self._ratios_src, str):
            src = WAN13B_MAG_RATIOS
            per = src[branch::2] if branch < 2 else src[0::2]
        else:
            per = np.asarray(self._ratios_src, dtype=float)
        if len(per) != n:
            per = _nearest_interp(per, n)
        return float(per[step])

    def decide(self, h_in):
        s = self.st()
        n = self.runner.steps
        if self.step < int(n * self.retention) or s.get("res") is None:
            return "compute"
        s["ratio"] = s.get("ratio", 1.0) * self._ratio(self.step, self.branch)
        s["nsk"] = s.get("nsk", 0) + 1
        s["err"] = s.get("err", 0.0) + abs(1 - s["ratio"])
        self.rec["ind"] = s["err"]
        if s["err"] < self.thresh and s["nsk"] <= self.K:
            return "skip"
        s["err"], s["nsk"], s["ratio"] = 0.0, 0, 1.0
        return "compute"


@register
class FBCache(StackController):
    """First-Block Cache (ParaAttention / diffusers FirstBlockCache semantics): always run block 0; if the relative
    L1 change of its residual vs the last fully computed call is below `thresh`, skip the remaining blocks and add the
    cached residual of blocks 1..L-1."""
    name = "fbcache"

    def __init__(self, thresh=0.05, warmup=1, gain=None, **cfg):
        super().__init__(thresh=thresh, warmup=warmup, gain=gain, **cfg)
        self.thresh, self.warmup = thresh, warmup
        self.gain = gain       # D28: per-call output sensitivity measured on the student; the indicator is multiplied by it

    def decide(self, h_in):
        return "first"

    def decide_after_first(self, h_in, h0):
        s = self.st()
        r0 = h0 - h_in
        if self.step >= self.warmup and s.get("r0") is not None and s.get("tail") is not None:
            ind = _rel_l1(r0.float(), s["r0"].float())
            if self.gain is not None:
                self.rec["raw_ind"] = ind
                ind *= float(self.gain[self.step])
            self.rec["ind"] = ind
            if ind < self.thresh:
                return "skip_tail"
        s["r0"] = r0
        return "compute"

    def skip_output(self, h):
        return h + self.st()["tail"]

    def after_compute(self, h_in, h_out):
        self.st()["tail"] = h_out - self.h0
        super().after_compute(h_in, h_out)


@register
class TaylorStack(StackController):
    """TaylorSeer-style forecasting applied to the whole block-stack residual (cf. last-block forecasting in
    2508.02240): full compute at step s if s < warmup or (s-warmup) % N == 0 (and optionally the last step);
    otherwise the residual is extrapolated with an order-`order` Taylor expansion in the step index from the
    stored finite differences. order=0 is plain residual reuse with a fixed interval (FORA-like)."""
    name = "taylor"

    def __init__(self, N=3, order=1, warmup=2, last=True, compute_steps=None, **cfg):
        super().__init__(N=N, order=order, warmup=warmup, last=last, compute_steps=compute_steps, **cfg)
        self.N, self.order, self.warmup, self.last = N, order, warmup, last
        self.cs = None if compute_steps is None else set(compute_steps)

    def decide(self, h_in):
        s = self.st()
        n = self.runner.steps
        if self.cs is not None:
            full = self.step in self.cs or not s.get("derivs")
        else:
            full = (self.step < self.warmup or (self.step - self.warmup) % self.N == 0
                    or (self.last and self.step == n - 1) or not s.get("derivs"))
        return "compute" if full else "skip"

    def skip_output(self, h):
        s = self.st()
        dk = self.step - s["k"]
        pred = s["derivs"][0]
        fact = 1.0
        for i in range(1, len(s["derivs"])):
            fact *= i
            pred = pred + s["derivs"][i] * (dk ** i) / fact
        return h + pred

    def after_compute(self, h_in, h_out):
        s = self.st()
        r = h_out - h_in
        new = [r]
        if s.get("derivs") and self.order > 0:
            gap = self.step - s["k"]
            for i in range(min(self.order, len(s["derivs"]))):
                new.append((new[i] - s["derivs"][i]) / gap)
        s["derivs"], s["k"] = new, self.step
        super().after_compute(h_in, h_out)


@register
class Schedule(_ResidualReuse):
    """Fixed set of computed steps (per branch); all other steps reuse the last stack residual."""
    name = "schedule"

    def __init__(self, compute_steps=(), **cfg):
        super().__init__(compute_steps=list(compute_steps), **cfg)
        self.cs = set(compute_steps)

    def decide(self, h_in):
        return "compute" if (self.step in self.cs or self.st().get("res") is None) else "skip"
