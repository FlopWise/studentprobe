"""Figures 3-5 of the paper in the style of Figs. 1-2 (palette, headers, direct labels). Their raw inputs were lost
with the A800 servers, so they are drawn from what the original figures hold: points recovered from the vector PDFs
(gmsa/analysis/extract_fig_points.py -> paper/fig/data/*.json), bar heights from Table 3 of the paper (LPIPS of each
skip, bold aesthetic changes), and the frame images embedded in the original fig_frames.pdf (paper/fig/data/frames).
  python -m gmsa.analysis.restyle_figs      -> paper/fig/fig_coverage.pdf, fig_skipcost.pdf, fig_frames.pdf (+ .png)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 5.8,
                     "ytick.labelsize": 5.8, "axes.labelsize": 6.2, "xtick.major.size": 2, "ytick.major.size": 2,
                     "axes.edgecolor": "#5b636e", "xtick.color": "#3d444d", "ytick.color": "#3d444d"})
BLUE, ORANGE, AQUA, GREY, INK, LIGHT, BAR = "#2a78d6", "#eb6834", "#1baf7a", "#8a919c", "#1f2933", "#e9ecef", "#b9c4d0"
D = "paper/fig/data"


def header(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=6.8, fontweight="bold", color=INK, pad=8.5 if sub else 3)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 1.2), textcoords="offset points",
                    fontsize=5.6, color=GREY, va="bottom")


def grid(ax):
    ax.yaxis.grid(True, color=LIGHT, lw=0.6)
    ax.set_axisbelow(True)


def fig_coverage():
    d = json.load(open(f"{D}/fig_coverage_points.json"))
    titles, subs = ["Wan2.1", "LTX-Video", "FLUX.2-klein"], ["students AnyFlow, rCM", "held out", "image"]
    style = {"C0": dict(color=GREY, ls=(0, (2.5, 1.5)), marker="s", ms=2.2, lw=0.9),
             "C1": dict(color=BLUE, ls="-", marker="o", ms=2.4, lw=1.0),
             "C2": dict(color=AQUA, ls="-", marker="o", ms=2.4, lw=1.0)}
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.45), sharey=True)
    for ax, pan, title, sub in zip(axes, d["points"], titles, subs):
        for k in ("C0", "C1", "C2"):
            if k in pan:
                ts, cv = zip(*pan[k])
                ax.plot(ts, cv, **style[k])
        ax.invert_xaxis()
        header(ax, title, sub)
        ax.set_xlabel("noise level $t$")
        grid(ax)
    axes[0].set_ylabel("coverage @10% of keys")
    axes[0].annotate("students more\nconcentrated\nonly at pure noise", xy=(0.995, 0.84), xytext=(0.80, 0.745),
                     fontsize=5.0, color=INK, ha="center", va="center", linespacing=1.0,
                     arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
    handles = [Line2D([], [], **style["C0"]), Line2D([], [], **style["C1"]), Line2D([], [], **style["C2"])]
    fig.legend(handles, ["teacher", "student", "rCM"], loc="upper center", ncol=3, frameon=False,
               fontsize=5.6, bbox_to_anchor=(0.56, 1.0), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(pad=0.25, w_pad=0.5, rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/fig/fig_coverage.{ext}", dpi=300)


def fig_skipcost():
    fb = json.load(open(f"{D}/fig_skipcost_points.json"))["fbcache_signal_by_call"]
    # Table 3 of the paper: LPIPS of skipping call k and whether the aesthetic score falls significantly
    panels = [("AnyFlow", "4 calls", [.210, .078, .074], [0, 0, 1], .027),
              ("rCM", "4 calls, re-noising sampler", [.359, .283, .575], [0, 0, 1], .145),
              ("FLUX.2-klein", "4 calls, image", [.225, .106, .092], [0, 0, 0], None),
              ("LTX-Video", "7 calls, held out", [.276, .143, .132, .079, .024, .009], [0, 0, 0, 0, 0, 0], .075)]
    fig = plt.figure(figsize=(6.9, 1.7))
    gs = fig.add_gridspec(2, 4, width_ratios=[3, 3, 3, 6], height_ratios=[2.6, 1], hspace=0.14, wspace=0.22,
                          left=0.062, right=0.995, top=0.775, bottom=0.165)
    for j, ((name, sub, cost, drop, ref), sig) in enumerate(zip(panels, fb)):
        ax, bx = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        ks = list(range(1, len(cost) + 1))
        pick = ks[sig.index(min(sig))]                  # FBCache's threshold skips the lowest-signal call first
        for a in (ax, bx):
            a.axvspan(pick - 0.46, pick + 0.46, color=BLUE, alpha=0.11, lw=0, zorder=0)
            a.set_xlim(0.45, len(ks) + 0.55)
            a.set_xticks(ks)
        ax.bar(ks, cost, width=0.62, color=[ORANGE if q else BAR for q in drop], zorder=2)
        for k, c, q in zip(ks, cost, drop):
            if q:
                ax.text(k, c, "aes.↓", ha="center", va="bottom", fontsize=5.4, color=INK, fontweight="bold")
        if ref:
            ax.axhline(ref, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=3)
        ax.set_ylim(0, max(cost) * 1.24)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelbottom=False)
        header(ax, name, sub)
        grid(ax)
        bx.plot(ks, sig, "-", color=BLUE, lw=1.0, zorder=3)
        bx.plot(ks, sig, "o", color=BLUE, ms=2.6, zorder=4)
        bx.plot([pick], [min(sig)], "o", ms=4.2, mfc="white", mec=BLUE, mew=0.9, zorder=5)
        bx.set_ylim(0, max(sig) * 1.25)
        bx.yaxis.set_major_locator(MaxNLocator(2))
        bx.tick_params(axis="y", labelsize=5.0)
        bx.set_xlabel("skipped call $k$")
    fig.axes[0].set_ylabel("LPIPS")
    fig.axes[1].set_ylabel("FBCache")
    fig.align_ylabels(fig.axes[:2])
    handles = [Patch(color=BAR), Patch(color=ORANGE), Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2))),
               Line2D([], [], color=BLUE, marker="o", ms=2.6, lw=1.0), Patch(color=BLUE, alpha=0.18)]
    fig.legend(handles, ["fidelity cost of the skip", "lowers aesthetics (CI below 0)", "compile reference",
                         "FBCache decision signal", "call FBCache skips first"], loc="upper center", ncol=5,
               frameon=False, fontsize=5.8, bbox_to_anchor=(0.53, 1.0), columnspacing=1.5, handlelength=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/fig/fig_skipcost.{ext}", dpi=300)


def label_row(fig, xc, y, cond, tag, gap=0.05):
    """condition label, then Fig. 2's chip (white pill, coloured border and dot, ink text), centred as a pair at xc"""
    c = fig.text(xc, y, cond, ha="left", va="center", fontsize=6.2, color=INK)
    if not tag:
        c.set_ha("center")
        return
    t = fig.text(xc, y, "    " + tag[0], ha="left", va="center", fontsize=5.7, color=INK,
                 bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.45", fc="white", ec=tag[1], lw=0.6))
    fig.canvas.draw()
    W = fig.get_figwidth()
    wc = c.get_window_extent().width / fig.dpi / W
    pad = t.get_bbox_patch().get_window_extent().width / fig.dpi / W - t.get_window_extent().width / fig.dpi / W
    wt = t.get_bbox_patch().get_window_extent().width / fig.dpi / W
    x0 = xc - (wc + gap / W + wt) / 2
    c.set_x(x0)
    t.set_x(x0 + wc + gap / W + pad / 2)
    fig.add_artist(Line2D([t.get_position()[0] + 3.0 / 72 / W], [y], marker="o", ms=2.8, color=tag[1], lw=0, zorder=5,
                          transform=fig.transFigure))


def fig_frames():
    imgs = [plt.imread(f"{D}/frames/f-{i:03d}.png") for i in range(14)]
    cols = [("full", None), ("skip 1", ("quality =", GREY)), ("skip 6", ("≈ full", AQUA)), ("full", None),
            ("skip 3", ("aes. ↓", ORANGE)), ("full", None), ("skip 3", ("degraded", ORANGE))]
    w, sep, gap, x = 0.8625, 0.012, 0.09, 0.2                 # inches: image width, between images, between models
    rowh = max(a.shape[0] / a.shape[1] for a in imgs) * w    # tallest frame (LTX) sets the row height
    lefts = []
    for j in range(7):
        x += gap if j in (3, 5) else (sep if j else 0.0)
        lefts.append(x)
        x += w
    head = 0.31
    W, H = x + 0.01, 2 * rowh + sep + head + 0.005
    fig = plt.figure(figsize=(W, H))
    top = H - head
    for j, (cond, tag) in enumerate(cols):
        for i in range(2):
            a = imgs[7 * i + j]
            h = w * a.shape[0] / a.shape[1]
            y = top - (i + 1) * rowh - i * sep + (rowh - h) / 2
            ax = fig.add_axes([lefts[j] / W, y / H, w / W, h / H])
            ax.imshow(a)
            ax.axis("off")
        label_row(fig, (lefts[j] + w / 2) / W, (top + 0.08) / H, cond, tag)
    for model, j0, j1 in (("LTX-Video (held out)", 0, 2), ("AnyFlow", 3, 4), ("rCM", 5, 6)):
        fig.text((lefts[j0] + lefts[j1] + w) / 2 / W, (H - 0.115) / H, model, ha="center", va="baseline",
                 fontsize=7.4, fontweight="bold", color=INK)
        fig.add_artist(Line2D([lefts[j0] / W, (lefts[j1] + w) / W], [(H - 0.16) / H] * 2, color=GREY, lw=0.6))
    for i, lab in enumerate(("25%", "75%")):
        fig.text(0.1 / W, (top - (i + 0.5) * rowh - i * sep) / H, lab, ha="center", va="center", fontsize=6.0,
                 color=GREY, rotation=90)
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/fig/fig_frames.{ext}", dpi=300)


def main():
    fig_coverage()
    fig_skipcost()
    fig_frames()


if __name__ == "__main__":
    main()
