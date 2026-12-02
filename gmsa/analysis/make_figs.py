"""Paper figures from the raw probe / run / latency files (run on the server; copy runs/figs/*.pdf to paper/fig/).

  python -m gmsa.analysis.make_figs [--out runs/figs]

fig_skipcost: skip cost by position for four students, with FBCache's decision signal (first-block change).
fig_coverage: oracle attention coverage at 10% of the keys vs noise level, teacher vs students, three families.
fig_latency:  latency split of all eight models (latency probe, PyTorch default numerics); e2e labels from the
              timing runs, as in Tab. 4.
"""
import argparse, json, os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gmsa.analysis.d3_diag import MODELS, P, first_block_change, lp
from gmsa.analysis.p4_predictions import jload

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6})
FLOOR = {"anyflow": 0.027, "rcm": 0.145, "ltx": 0.075}
NAME = {"anyflow": "AnyFlow", "rcm": "rCM", "klein": "FLUX.2-klein", "ltx": "LTX-Video (held out)"}


def quality_drop(model, run, key="aesthetic", n_boot=2000, seed=0):
    """paired Δ of a reference-free metric vs the model's own base; True if the 95% CI is below 0"""
    B = {r["pid"]: r for r in map(json.loads, open(os.path.join(P, model, "q", "base", "metrics.jsonl")))}
    R = {r["pid"]: r for r in map(json.loads, open(os.path.join(P, model, "q", run, "metrics.jsonl")))}
    d = np.array([R[i][key] - B[i][key] for i in sorted(set(B) & set(R)) if key in R[i] and key in B[i]])
    rng = np.random.default_rng(seed)
    hi = np.percentile([rng.choice(d, len(d)).mean() for _ in range(n_boot)], 97.5)
    return hi < 0


def fig_skipcost(out):
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.7), gridspec_kw={"width_ratios": [3, 3, 3, 6]})
    for ax, (m, (ks, runs, _, n)) in zip(axes, MODELS.items()):
        cost = [lp(m, runs[k], n) for k in ks]
        fb = first_block_change(jload(f"{P}/probes/{m}.json"))
        drop = [quality_drop(m, runs[k]) for k in ks]
        ax.bar(range(len(ks)), cost, color=["#C44E52" if q else "#4C72B0" for q in drop], width=0.6,
               label="fidelity cost (LPIPS)")
        for i, q in enumerate(drop):
            if q:
                ax.text(i, cost[i], "aes.$\\downarrow$", ha="center", va="bottom", fontsize=5.5, color="#C44E52")
        if m in FLOOR:
            ax.axhline(FLOOR[m], color="0.4", ls="--", lw=0.7, label="compile ref.")
        ax2 = ax.twinx()
        ys = [fb.get(k) for k in ks]
        ax2.plot(range(len(ks)), ys, "o-", color="#DD8452", ms=3, lw=1,
                 label="FBCache decision signal (first-block change)")
        ax2.set_ylim(0, max(ys) * 1.15)                 # both axes start at 0: no exaggerated swings
        ax2.tick_params(axis="y", colors="#DD8452", length=2)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlabel("skipped call $k$")
        ax.set_title(NAME[m])
        ax.tick_params(length=2)
        if m == "anyflow":
            ax.set_ylabel("fidelity cost (LPIPS)")
        ax.set_ylim(0, max(cost) * 1.2)
        if m == "ltx":
            ax2.set_ylabel("first-block change", color="#DD8452")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_skipcost.pdf"))
    fig.savefig(os.path.join(out, "fig_skipcost.png"), dpi=200)


def coverage(probe, key="cov@0.1", scale=1000.0):
    acc = defaultdict(list)
    for r in probe["attn"]:
        if key in r and r.get("seg", 0) == 0:
            acc[r["t"] / scale].append(float(np.mean(r[key])))
    ts = sorted(acc, reverse=True)
    return ts, [float(np.mean(acc[t])) for t in ts]


def fig_coverage(out):
    panels = [("Wan2.1", [("wan", "teacher (50)", 1000), ("anyflow", "AnyFlow (4)", 1000), ("rcm", "rCM (4)", 1000)]),
              ("LTX (held out)", [("ltx_dev_matched", "dev (30)", 1000), ("ltx", "distilled (7)", 1000)]),
              ("FLUX.2-klein", [("klein_base_matched", "base (50)", 1), ("klein", "distilled (4)", 1)])]
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.45), sharey=True)
    for ax, (title, series) in zip(axes, panels):
        for i, (f, lab, sc) in enumerate(series):
            p = jload(f"{P}/probes/{f}.json")
            if not p:
                continue
            ts, cv = coverage(p, scale=sc)
            ax.plot(ts, cv, "o-" if i else "s--", ms=2.5, lw=0.9, label=lab)
        ax.invert_xaxis()
        ax.set_title(title, fontsize=6.5)
        ax.set_xlabel("noise level $t$")
        ax.tick_params(length=2)
        ax.legend(frameon=False, loc="lower right", fontsize=5)
    axes[0].set_ylabel("oracle coverage @10%")
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.savefig(os.path.join(out, "fig_coverage.pdf"))
    fig.savefig(os.path.join(out, "fig_coverage.png"), dpi=200)


def fig_latency(out):
    models = [("wan", "Wan teacher (50)"), ("anyflow", "AnyFlow (4)"), ("rcm", "rCM (4)"),
              ("self_forcing", "Self-Forcing (AR)"), ("klein_base", "klein base (50)"), ("klein", "klein (4)"),
              ("ltx_dev", "LTX dev (30)"), ("ltx", "LTX distilled (7)")]
    parts = [("attn_self", "DiT self-attention", "#4C72B0"), ("attn_cross", "DiT cross-attention", "#8172B3"),
             ("dit_rest", "DiT other", "#64B5CD"), ("vae", "VAE decode", "#DD8452"),
             ("text", "text encoder", "#55A868"), ("other", "other", "0.75")]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for i, (m, lab) in enumerate(models):
        d = jload(f"{P}/latency/{m}.json")
        if not d:
            continue
        left = 0.0
        for key, plab, col in parts:
            w = max(d["share"].get(key, 0.0), 0.0)
            ax.barh(i, w, left=left, color=col, height=0.65, label=plab if i == 0 else None)
            left += w
        # end-to-end time from the timing runs, as in Tab. 4 (the probe's own e2e differs by up to 4% on klein)
        sp = jload(f"{P}/{m}/speed/{'base_tf32d' if m == 'wan' else 'base'}/speed.json")
        e2e = sp["summary"]["e2e"]["mean"]
        ax.text(1.01, i, (f"{e2e:.0f}" if e2e >= 100 else f"{e2e:.1f}" if e2e >= 10 else f"{e2e:.2f}") + " s",
                va="center", fontsize=5.5)
    ax.set_yticks(range(len(models)), [l for _, l in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of end-to-end latency")
    ax.tick_params(length=2)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.28), fontsize=5.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_latency.pdf"))
    fig.savefig(os.path.join(out, "fig_latency.png"), dpi=200)


def fig_frames(out, frac=(0.25, 0.75)):
    """middle-of-clip frames: LTX base / skip call 1 / skip call 6; AnyFlow and rCM base / skip call 3. The prompt is
    the one whose LTX skip-1 fidelity cost is closest to the median (a typical, not a cherry-picked, example)."""
    from gmsa.eval.metrics import read_media
    R = {r["pid"]: r["base_lpips"] for r in map(json.loads, open(f"{P}/ltx/q/reuse_s1/metrics.jsonl"))}
    med = float(np.median(list(R.values())))
    pid = min(R, key=lambda i: abs(R[i] - med))
    cols = [("ltx", "base", "LTX: full"), ("ltx", "reuse_s1", "LTX: skip 1"), ("ltx", "reuse_s6", "LTX: skip 6"),
            ("anyflow", "base", "AnyFlow: full"), ("anyflow", "reuse_012", "AnyFlow: skip 3"),
            ("rcm", "base", "rCM: full"), ("rcm", "reuse_012", "rCM: skip 3")]
    fig, axes = plt.subplots(len(frac), len(cols), figsize=(6.9, 1.55))
    for j, (m, r, title) in enumerate(cols):
        v = read_media(f"{P}/{m}/q/{r}/{pid}_s0.mp4")
        for i, f in enumerate(frac):
            ax = axes[i, j]
            ax.imshow(v[int(f * (len(v) - 1))])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=6.5)
    fig.tight_layout(pad=0.1, w_pad=0.15, h_pad=0.15)
    fig.savefig(os.path.join(out, "fig_frames.pdf"), dpi=300)
    fig.savefig(os.path.join(out, "fig_frames.png"), dpi=200)
    return pid


def fig_supp_anyflow(out, qs=(0.1, 0.5, 0.9), frac=0.5, crop=0.4):
    """Supplement: what AnyFlow's skip-3 aesthetic drop looks like. Rows are the dev prompts at the 10th, 50th and
    90th percentile of the paired skip-3 aesthetic change (chosen by rank, not by appearance). Columns: full / skip 2
    / skip 3, whole middle frame and a centre crop (crop = side fraction)."""
    from gmsa.eval.metrics import read_media
    load = lambda r: {x["pid"]: x for x in map(json.loads, open(f"{P}/anyflow/q/{r}/metrics.jsonl"))}
    B, S2, S3 = load("base"), load("reuse_013"), load("reuse_012")
    d3 = {i: S3[i]["aesthetic"] - B[i]["aesthetic"] for i in B if i in S3}
    order = sorted(d3, key=d3.get)
    pids = [order[int(round(q * (len(order) - 1)))] for q in qs]
    cols = [("base", "full"), ("reuse_013", "skip 2"), ("reuse_012", "skip 3")]
    fig, axes = plt.subplots(len(pids), 2 * len(cols), figsize=(6.9, 0.72 * len(pids) + 0.22))
    for i, pid in enumerate(pids):
        for j, (r, title) in enumerate(cols):
            v = read_media(f"{P}/anyflow/q/{r}/{pid}_s0.mp4")
            fr = v[int(frac * (len(v) - 1))]
            h, w = fr.shape[:2]
            ch, cw = int(h * crop), int(w * crop)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            for c, img in enumerate((fr, fr[y0:y0 + ch, x0:x0 + cw])):
                ax = axes[i, 2 * j + c]
                ax.imshow(img)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if i == 0:
                    ax.set_title(title + (" (crop)" if c else ""), fontsize=6.5)
        s2 = S2[pid]["aesthetic"] - B[pid]["aesthetic"]
        axes[i, 0].set_ylabel(f"{pid}\nskip 3: {d3[pid]:+.2f}\nskip 2: {s2:+.2f}", fontsize=5.5)
    fig.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.2)
    fig.savefig(os.path.join(out, "fig_supp_anyflow.pdf"), dpi=300)
    fig.savefig(os.path.join(out, "fig_supp_anyflow.png"), dpi=200)
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/figs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_skipcost(args.out)
    fig_coverage(args.out)
    fig_latency(args.out)
    print("frames prompt", fig_frames(args.out))
    print("supp AnyFlow prompts", fig_supp_anyflow(args.out))
    print("figures in", args.out)


if __name__ == "__main__":
    main()
