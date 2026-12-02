"""Teaser figure (Fig. 1): the paper's four main measurements, from the registered runs (run on the server; copy
runs/figs/fig_teaser.* to paper/fig/).

  python -m gmsa.analysis.make_teaser [--out runs/figs]     (cwd: the dir that holds runs/p2)

(a) D23: block-residual cosine on the states a student visits, teacher vs student and student vs its next call
    (33 held-out prompts, H100 NVL).
(b) D21b: LPIPS to the unperturbed output after a Gaussian state error of 0.1 of the state's norm at one call
    (4090: AnyFlow, rCM; A100: rCM-14B, Wan2.2, LTX).
(c) D20: drift of sparse-attention selectors and of one call fewer, at about equal speed (66 held-out videos, 4090).
(d) D19: latency split as released and with two calls, the tiny decoder and compile (PRO6000 BW).
"""
import argparse, glob, json, os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from gmsa.analysis.d17_gap import N_HELD, P, ci, own, run

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 6.5, "legend.fontsize": 5.6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"           # dataviz categorical slots 1-3 (validated, all pairs)
NAME = {"anyflow": "AnyFlow", "rcm": "rCM", "rcm14": "rCM-14B", "ltx": "LTX", "wan22_4s": "Wan2.2"}
CALLS = {"anyflow": 4, "rcm": 4, "rcm14": 4, "wan22_4s": 4, "ltx": 7}


def same_state(m):
    """per prompt, mean over calls after the first of cos(teacher, student) and cos(student, its next call)"""
    rows = []
    for p in sorted(glob.glob(os.path.join(P, "probes", "d23", f"same_{m}_o*.json"))):
        rows += json.load(open(p))["rows"]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["pid"]][r["call"]].append(r)
    ts, ss = [], []
    for calls in by.values():
        later = sorted(c for c in calls if c >= 1)
        ts.append(np.mean([np.mean([r["cos_ts"] for r in calls[c]]) for c in later]))
        ss.append(np.mean([np.mean([r["cos_s"] for r in calls[c]]) for c in later]))
    pids = list(by)
    assert len(pids) == 33, (m, len(pids))
    return ci(ts, pids), ci(ss, pids)


def panel_features(ax):
    models = ("anyflow", "rcm", "rcm14", "ltx")
    for i, m in enumerate(models):
        t, s = same_state(m)
        print(f"(a) {m}: teacher-student {t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}], student step {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]")
        ax.plot([s[0], t[0]], [i, i], color="0.82", lw=2.2, solid_capstyle="round", zorder=1)
        ax.scatter([t[0]], [i], s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter([s[0]], [i], s=22, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yticks(range(len(models)), [NAME[m] for m in models])
    ax.set_ylim(len(models) - 0.4, -1.5)
    ax.set_xlim(0.4, 1.0)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("cosine of block residuals")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=BLUE, label="teacher vs. student"),
                       Line2D([], [], ls="", marker="o", ms=4, color=ORANGE, label="student vs. its next call")],
              loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)


def panel_grid(ax):
    for m, n in CALLS.items():
        g = [own(run(m, "d21", f"k{k}_e0.1", 33))[0] for k in range(n)]
        print(f"(b) {m}: " + ", ".join(f"{v:.4f}" for v in g))
        hi = m == "ltx"
        ax.plot(np.linspace(0, 1, n), g, "o-", color=BLUE if hi else "0.62", lw=1.3 if hi else 0.9,
                ms=2.8 if hi else 2.2, zorder=3 if hi else 2)
    ax.set_yscale("log")
    ax.set_ylim(6e-4, 0.5)
    ax.set_xlim(-0.06, 1.42)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 1], ["first call", "last call"])
    ax.set_xlabel("call that receives the error", x=0.36)
    ax.set_ylabel("LPIPS to own output")
    ax.text(1.08, 0.0012, "LTX\n(7 calls)", va="center", fontsize=5.8, color="0.15", linespacing=0.95)
    ax.text(1.08, 0.022, "4-step\nstudents", va="center", fontsize=5.8, color="0.15", linespacing=0.95)


def panel_sparse(ax):
    sels = [("grid_drop", "one call fewer", BLUE, None), ("pooled", "pooled top-$k$", "0.72", None),
            ("oracle_block", "oracle blocks", "0.45", None), ("sap", "SVG2-style$^*$", AQUA, None)]
    w = 0.19
    for j, m in enumerate(("anyflow", "rcm")):
        for i, (r, lab, col, _) in enumerate(sels):
            R = run(m, "d20", r, N_HELD)
            v = own(R)
            print(f"(c) {m} {r}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
            x = j + (i - 1.5) * (w + 0.02)
            ax.bar(x, v[0], width=w, color=col, label=lab if j == 0 else None, zorder=2)
            ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color="0.15", lw=0.6, capsize=0, zorder=3)
    ax.set_xticks([0, 1], [NAME["anyflow"], NAME["rcm"]])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 0.5)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylabel("drift, LPIPS to own output")
    ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=0.9, handleheight=0.7, borderaxespad=0.0,
              labelspacing=0.25, handletextpad=0.3, columnspacing=0.6, bbox_to_anchor=(-0.02, 1.0))


def panel_system(ax):
    models = ("wan22_4s", "anyflow", "rcm", "rcm14")
    parts = [("dit", "DiT", BLUE), ("vae", "VAE", ORANGE), (("text", "other"), "other", "0.78")]
    yt, yl = [], []
    for i, m in enumerate(models):
        S = {r: json.load(open(os.path.join(P, m, "speed19", r, "speed.json")))["summary"] for r in ("base", "recipe")}
        e0 = S["base"]["e2e"]["mean"]
        for j, r in enumerate(("base", "recipe")):
            y = 2.6 * i + j
            left = 0.0
            for key, lab, col in parts:
                keys = key if isinstance(key, tuple) else (key,)
                v = sum(S[r][k]["mean"] for k in keys) / e0
                ax.barh(y, v, left=left, height=0.82, color=col, edgecolor="white", linewidth=0.5,
                        label=lab if (i, j) == (0, 0) else None)
                left += v
            if r == "recipe":
                sp = e0 / S[r]["e2e"]["mean"]
                print(f"(d) {m}: {sp:.2f}x, base VAE share {S['base']['vae']['mean'] / e0:.3f}")
                ax.text(left + 0.02, y, f"{sp:.1f}$\\times$", va="center", fontsize=6)
        yt += [2.6 * i, 2.6 * i + 1]
        yl += [NAME[m], "baseline"]
    ax.set_yticks(yt, yl)
    for t, lab in zip(ax.get_yticklabels(), yl):
        if lab == "baseline":
            t.set_fontsize(5.6)
            t.set_color("0.35")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.6 * len(models) - 0.9, -2.3)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    ax.set_xlabel("latency, % of released")
    ax.legend(loc="upper left", ncol=3, frameon=False, handlelength=0.9, handleheight=0.7, borderaxespad=0.0,
              columnspacing=0.6, handletextpad=0.3, bbox_to_anchor=(-0.02, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("runs", "figs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.72), gridspec_kw={"width_ratios": [1.0, 0.92, 0.95, 1.05]})
    heads = [("(a) Features", "close to the teacher's"), ("(b) Grid", "early errors are amplified"),
             ("(c) Sparse attention", "drift at equal speed (about 1.2$\\times$)"), ("(d) System", "the decoder caps DiT speedups")]
    for ax, f in zip(axes, (panel_features, panel_grid, panel_sparse, panel_system)):
        f(ax)
        ax.tick_params(length=2, width=0.6)
    fig.tight_layout(pad=0.25, w_pad=1.2, rect=(0, 0, 1, 0.82))
    r = fig.canvas.get_renderer()
    for ax, (h, sub) in zip(axes, heads):                       # headers start at each panel's left edge, labels included
        x0 = ax.get_tightbbox(r).transformed(fig.transFigure.inverted()).x0
        fig.text(x0, 0.995, h, fontsize=7.2, fontweight="bold", va="top")
        fig.text(x0, 0.91, sub, fontsize=6.5, va="top", color="0.25")
    fig.savefig(os.path.join(args.out, "fig_teaser.pdf"))
    fig.savefig(os.path.join(args.out, "fig_teaser.png"), dpi=250)

if __name__ == "__main__":
    main()
