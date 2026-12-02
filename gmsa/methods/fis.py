"""Frame-interleaved sparsity: FIS-DiT (Tang et al., arXiv 2605.11869), our reimplementation from the paper, whose authors list
no code (D17). In the stable middle blocks of every denoising step but the last, a block runs on anchor frames only; the
anchors' phase rotates with each sparse block, and the other frames are linearly interpolated from the nearest anchors:
  A_l = {f : (f - r_l) mod n = 0} | {0, F - 1},  r_l = q(l) mod n,  q(l) = sparse blocks before block l.
Wan2.2 A14B uses blocks 0, 38, 39 in full, as the paper states. The paper leaves these open, and we choose: the text tokens stay
whole (cross-attention runs on the anchor frames only), and both experts follow the same rule. n=1 keeps every frame and must
reproduce the unaccelerated output exactly.
The paper's notation allows two readings (D17 stage V). interp="output" follows eq. 10 literally, for a whole block: a skipped frame
becomes the interpolation of its neighbours' block outputs, losing its own features. interp="residual" takes the paper's "sub-modules"
with Wan's residual connections: a skipped frame keeps its own features and adds the interpolated residual of the block.

plan (D18) gives each call its own option: 1 = all frames, n >= 2 = frame sparsity with stride n, 0 = reuse the previous call's
stack residual. The default plan is the paper's: stride n on every step but the last.
"""
import torch

from gmsa.methods import register
from gmsa.methods.base import Method


def anchors(F, n, r):
    return sorted({f for f in range(F) if (f - r) % n == 0} | {0, F - 1})


def bracket(F, A):
    """For each frame: indices into A of its lower and upper anchors, and the upper anchor's weight."""
    lo, hi, w = [], [], []
    for f in range(F):
        i = max(j for j, a in enumerate(A) if a <= f)
        k = min(j for j, a in enumerate(A) if a >= f)
        lo.append(i)
        hi.append(k)
        w.append(0.0 if i == k else (f - A[i]) / (A[k] - A[i]))
    return lo, hi, w


def frame_fraction(F, n, sparse_blocks):
    """Mean fraction of frames a sparse block computes."""
    return sum(len(anchors(F, n, q % n)) for q in range(sparse_blocks)) / (sparse_blocks * F)


@register
class FrameInterleaved(Method):
    name = "fis"

    def __init__(self, n=3, head=1, tail=2, dense_last=1, interp="output", plan=None, **cfg):
        assert interp in ("output", "residual"), interp
        super().__init__(n=n, head=head, tail=tail, dense_last=dense_last, interp=interp, plan=plan, **cfg)
        self.n, self.head, self.tail, self.dense_last, self.interp = n, head, tail, dense_last, interp
        self.plan = plan
        self.slice_ones = plan is None and n == 1      # the identity check goes through the slicing path

    def attach(self, runner):
        self.runner = runner
        self.cache = {}
        T = runner.steps
        if self.plan is None:
            self.plan = [self.n] * (T - self.dense_last) + [1] * self.dense_last
        assert len(self.plan) == T and self.plan[0] != 0, self.plan
        self.keep_res = 0 in self.plan
        for tf in getattr(runner, "transformers", [runner.transformer]):
            self.patch, self.in_ch = tf.config.patch_size, tf.config.in_channels
            blocks = list(tf.blocks)
            self.last = len(blocks) - 1
            for l, b in enumerate(blocks):
                if not hasattr(b, "_gmsa_orig_forward"):
                    b._gmsa_orig_forward = b.forward
                b.forward = self._wrap(l, self.head <= l < len(blocks) - self.tail, b._gmsa_orig_forward)

    def begin_sample(self):
        self.step, self.last_t, self.active = -1, None, False
        self.F = self.m = None
        self.sparse_blocks = self.frames = 0
        self.res = None

    def on_call(self, info, args, kwargs):
        t = info["t"]
        self.active = not info["prefill"] and t is not None
        if not self.active:
            return
        self.step = 0 if self.last_t is None or t > self.last_t + 1e-4 else self.step + 1
        self.last_t = t
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        # Wan: (B, C, F, H, W); AnyFlow: (B, F, C, H, W)
        self.F = x.shape[2] // self.patch[0] if x.shape[1] == self.in_ch else x.shape[1] // self.patch[0]
        self.m = (x.shape[3] // self.patch[1]) * (x.shape[4] // self.patch[2])

    def on_call_end(self):
        pass

    def _phase(self, n, r, device, dtype):
        key = (self.F, self.m, n, r, device, dtype)
        if key not in self.cache:
            A = anchors(self.F, n, r)
            lo, hi, w = bracket(self.F, A)
            idx = (torch.tensor(A, device=device)[:, None] * self.m + torch.arange(self.m, device=device)).flatten()
            self.cache[key] = (len(A), idx, torch.tensor(lo, device=device), torch.tensor(hi, device=device),
                               torch.tensor(w, device=device, dtype=dtype)[None, :, None, None])
        return self.cache[key]

    def _take(self, x, idx, N):
        """The anchors' entries of anything indexed per token (rotary embeddings; AnyFlow's per-token temb)."""
        if isinstance(x, (tuple, list)):
            return type(x)(self._take(v, idx, N) for v in x)
        if isinstance(x, dict):                  # AnyFlow: {"query": ..., "key": ...}
            return {k: self._take(v, idx, N) for k, v in x.items()}
        if torch.is_tensor(x):
            for d in range(1, x.dim()):
                if x.shape[d] == N:
                    return x.index_select(d, idx)
        return x

    def _sparse(self, n, q, orig, h, enc, temb, rot, a, k):
        na, idx, lo, hi, w = self._phase(n, q % n, h.device, h.dtype)
        N = self.F * self.m
        y = orig(h[:, idx], enc, self._take(temb, idx, N), self._take(rot, idx, N), *a, **k)
        self.sparse_blocks += 1
        self.frames += na
        if na == self.F:
            return y
        B, _, D = y.shape
        if self.interp == "residual":
            y = (y - h[:, idx]).view(B, na, self.m, D)
            return h + (y[:, lo] * (1 - w) + y[:, hi] * w).reshape(B, N, D)
        y = y.view(B, na, self.m, D)
        return (y[:, lo] * (1 - w) + y[:, hi] * w).reshape(B, N, D)

    def _wrap(self, l, sparse_block, orig):
        q = l - self.head

        def f(hidden_states, encoder_hidden_states, temb, rotary_emb, *a, **k):
            if not self.active:
                return orig(hidden_states, encoder_hidden_states, temb, rotary_emb, *a, **k)
            n = self.plan[self.step]
            if l == 0:
                self.h_in = hidden_states
            if n == 0:
                return self.h_in + self.res if l == self.last else hidden_states
            if sparse_block and (n >= 2 or self.slice_ones):
                y = self._sparse(n, q, orig, hidden_states, encoder_hidden_states, temb, rotary_emb, a, k)
            else:
                y = orig(hidden_states, encoder_hidden_states, temb, rotary_emb, *a, **k)
            if l == self.last and self.keep_res:
                self.res = y - self.h_in
            return y
        return f

    def summary(self):
        return {"name": self.name, "cfg": self.cfg, "plan": self.plan, "sparse_blocks": self.sparse_blocks,
                "frame_frac": self.frames / max(self.sparse_blocks, 1) / max(self.F or 1, 1)}
