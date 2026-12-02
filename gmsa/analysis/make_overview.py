"""StudentProbe overview diagram for §3 (one column, vector PDF). No measured data: the trajectory, bars and gauges are
schematic and only show what each stage of StudentProbe looks at; every quantitative claim is in the paper's sections.
  python -m gmsa.analysis.make_overview     -> paper/fig/fig_overview.pdf, .png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.size": 6, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
BLUE, ORANGE, AQUA, GREY, INK, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#8a919c", "#1f2933", "#f4f5f7"


def panel(ax, y, h, num, title, ref):
    ax.add_patch(FancyBboxPatch((0.6, y), 98.8, h, boxstyle="round,pad=0,rounding_size=1.4", lw=0, fc=LIGHT))
    ax.text(3.2, y + h - 2.6, num, fontsize=6.6, fontweight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.2", fc=INK, ec="none"))
    t = ax.text(6.0, y + h - 2.6, title, fontsize=6.6, fontweight="bold", color=INK, va="center")
    ax.annotate(ref, xy=(1, 0.5), xycoords=t, xytext=(3, 0), textcoords="offset points", fontsize=5.6, color=GREY,
                va="center")


def arrow(ax, p0, p1, color=INK, lw=0.7, ms=5, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def chip(ax, x, y, w, text, color):
    ax.add_patch(FancyBboxPatch((x, y - 1.9), w, 3.8, boxstyle="round,pad=0,rounding_size=1.0", lw=0.7, ec=color,
                                fc="white"))
    ax.add_patch(Circle((x + 2.2, y), 0.9, color=color))
    ax.text(x + 4.0, y, text, fontsize=5.6, color=INK, va="center")


def main():
    fig = plt.figure(figsize=(3.3, 2.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # ---- 1: the student's few wide steps against the teacher's many small ones, on the same states
    panel(ax, 35.5, 28, "1", "Compare each student with its own teacher", "§3–4")
    x0, x1 = 13.0, 58.0
    tx = lambda t: x0 + (1000 - t) / 1000 * (x1 - x0)
    yt, ys = 54.5, 45.5
    ax.text(x0 - 1.8, yt, "teacher", fontsize=5.6, color=GREY, ha="right", va="center")
    ax.text(x0 - 1.8, ys, "student", fontsize=5.6, color=BLUE, ha="right", va="center")
    for k in range(31):
        ax.add_patch(Circle((x0 + k * (x1 - x0) / 30, yt), 0.42, color=GREY))
    calls = [1000, 940, 833, 620]
    for a, b in zip(calls + [0], (calls + [0])[1:]):
        arrow(ax, (tx(a) + 1.25, ys), (tx(b) - (1.25 if b else 1.7), ys), color=BLUE, lw=0.8, ms=4.5,
              rad=-0.45 if a == 620 else -0.35)
    for t in calls:
        ax.add_patch(Circle((tx(t), ys), 1.25, fc="white", ec=BLUE, lw=0.9))
        ax.plot([tx(t), tx(t)], [ys + 1.4, yt - 0.7], color=GREY, lw=0.5, ls=(0, (1.5, 1.2)))
    ax.add_patch(Rectangle((tx(0) - 1.5, ys - 1.5), 3.0, 3.0, fc=BLUE, ec=BLUE))
    ax.text((tx(833) + tx(620)) / 2, (yt + ys) / 2 + 1.0, "same\nstates", fontsize=5.0, color=GREY, ha="center",
            va="center", style="italic", linespacing=1.0)
    arrow(ax, (x0, 39.6), (x1 + 1.5, 39.6), color=GREY, lw=0.5, ms=3.5)
    ax.text(x0, 37.6, "noise", fontsize=5.0, color=GREY, va="center")
    ax.text(x1 + 1.5, 37.6, "clean", fontsize=5.0, color=GREY, va="center", ha="right")
    chip(ax, 64.0, 55.0, 34.4, "features ≈ teacher's", AQUA)
    chip(ax, 64.0, 49.5, 34.4, "wide steps amplify errors", ORANGE)
    chip(ax, 64.0, 44.0, 34.4, "decoder, kernel cap gain", ORANGE)
    ax.text(81.2, 38.8, "caches mis-rank, sparsity loses", fontsize=5.0, color=GREY, ha="center", va="center",
            style="italic")

    # ---- 2: three measurements on a new student
    panel(ax, 12.5, 21.5, "2", "Probe a new student in minutes", "§5.4")
    yb = 22.5
    # latency split: stacked bar
    for x, w, c, lab in ((4.0, 15.5, BLUE, "DiT"), (19.5, 9.0, ORANGE, "VAE"), (28.5, 2.5, GREY, "")):
        ax.add_patch(Rectangle((x, yb - 1.6), w, 3.2, fc=c, ec="white", lw=0.6))
        if lab:
            ax.text(x + w / 2, yb, lab, fontsize=5.0, color="white", ha="center", va="center", fontweight="bold")
    ax.text(17.5, 15.4, "latency split\n→ speedup bound", fontsize=5.4, color=INK, ha="center", va="center",
            linespacing=1.1)
    # skip sweep: drift per skipped call, lowest chosen
    for i, (hgt, c) in enumerate(((6.4, GREY), (2.4, AQUA), (2.9, GREY))):
        ax.add_patch(Rectangle((41.0 + 5.2 * i, yb - 2.4), 3.6, hgt, fc=c, ec="none"))
        ax.text(42.8 + 5.2 * i, yb - 3.7, str(i + 1), fontsize=4.6, color=GREY, ha="center", va="center")
    ax.text(48.0, yb + 1.4, "✓", fontsize=6.5, color=AQUA, ha="center", va="bottom", fontweight="bold")
    ax.text(50.0, 15.4, "8-prompt skip sweep\n→ where to skip", fontsize=5.4, color=INK, ha="center", va="center",
            linespacing=1.1)
    # kernel: dense vs sparse time at the student's shape
    ax.add_patch(Rectangle((70.0, yb + 0.6), 22.0, 2.2, fc=GREY, ec="none"))
    ax.add_patch(Rectangle((70.0, yb - 2.6), 14.0, 2.2, fc=BLUE, ec="none"))
    ax.text(68.8, yb + 1.7, "dense", fontsize=4.8, color=GREY, ha="right", va="center")
    ax.text(68.8, yb - 1.5, "sparse", fontsize=4.8, color=BLUE, ha="right", va="center")
    ax.text(85.2, yb - 1.5, "?", fontsize=6.2, color=BLUE, va="center", fontweight="bold")
    ax.text(81.0, 15.4, "kernel at its shape\n→ does sparsity pay", fontsize=5.4, color=INK, ha="center", va="center",
            linespacing=1.1)

    # ---- 3: the guided baseline
    panel(ax, 0.6, 10.2, "3", "Guided baseline", "§6")
    ax.text(6.0, 3.2, "two calls + light decoder + compile", fontsize=5.4, color=INK, va="center")
    ax.add_patch(Rectangle((56.0, 5.6), 7.0, 2.6, fc=GREY, ec="none"))
    ax.text(64.0, 6.9, "1× released", fontsize=5.0, color=GREY, va="center")
    ax.add_patch(Rectangle((56.0, 1.6), 25.0, 2.8, fc=BLUE, ec="none"))
    ax.text(82.0, 3.0, "2.5–3.5×", fontsize=6.6, color=BLUE, va="center", fontweight="bold")

    for ext in ("pdf", "png"):
        fig.savefig(f"paper/fig/fig_overview.{ext}", dpi=300)


if __name__ == "__main__":
    main()
