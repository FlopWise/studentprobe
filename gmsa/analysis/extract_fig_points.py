"""Recover the plotted points of figures whose raw inputs were lost with the A800 servers (10-29), from the vector PDFs
that gmsa/analysis/make_figs.py wrote from those inputs. Marker centres give the data points; tick marks and their
labels give the linear map from page coordinates to data values (per panel for x, per axis for y).
  python -m gmsa.analysis.extract_fig_points   -> paper/fig/data/fig_coverage_points.json, fig_skipcost_points.json
"""
import json, os, re

import fitz

COLORS = {(0.122, 0.467, 0.706): "C0", (1.0, 0.498, 0.055): "C1", (0.173, 0.627, 0.173): "C2",
          (0.867, 0.518, 0.322): "fb"}


def ckey(c):
    return COLORS.get(tuple(round(v, 3) for v in c or ()), None)


def spans(pg):
    out = []
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip().replace("−", "-")
                if re.fullmatch(r"-?\d+(\.\d+)?", t):
                    x0, y0, x1, y1 = s["bbox"]
                    out.append((float(t), (x0 + x1) / 2, (y0 + y1) / 2, s["color"]))
    return out


def ticks(pg):
    """short black strokes: (orientation, position along the axis, fixed coordinate)"""
    out = []
    for d in pg.get_drawings():
        if d.get("type") not in ("s", "fs") or len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        p, q = d["items"][0][1], d["items"][0][2]
        if abs(p.x - q.x) < 0.05 and 1.0 < abs(p.y - q.y) < 4.5:
            out.append(("x", p.x, max(p.y, q.y)))
        elif abs(p.y - q.y) < 0.05 and 1.0 < abs(p.x - q.x) < 4.5:
            out.append(("y", p.y, p.x))
    return out


def legend_boxes(pg):
    """bboxes of non-numeric text spans to the right of which a legend marker sits"""
    out = []
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if t and not re.fullmatch(r"-?[\d.]+", t.replace("\u2212", "-")) and "(" in t:
                    out.append(s["bbox"])
    return out


def not_legend(mk, boxes):
    return [m for m in mk if not any(bx[0] - 14 <= m[1] <= bx[0] and bx[1] - 1 <= m[2] <= bx[3] + 1 for bx in boxes)]


def fit(pairs):
    (p0, v0), (p1, v1) = pairs[0], pairs[-1]
    a = (v1 - v0) / (p1 - p0)
    return lambda p: v0 + a * (p - p0)


def markers(pg):
    pts = []
    for d in pg.get_drawings():
        if d.get("type") == "fs" and ckey(d.get("fill")) and any(it[0] in ("re", "c", "qu") for it in d["items"]):
            r = d["rect"]
            if r.width < 6 and r.height < 6:
                pts.append((ckey(d["fill"]), (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return pts


def coverage(path):
    pg = fitz.open(path)[0]
    sp, tk = spans(pg), ticks(pg)
    mk = not_legend(markers(pg), legend_boxes(pg))
    # x ticks: label directly under each tick; the noise axis is inverted, so a new panel starts where the value jumps up
    xt = sorted((x, min((s for s in sp if abs(s[1] - x) < 6 and s[2] > y), key=lambda s: s[2])[0])
                for o, x, y in tk if o == "x" and any(abs(s[1] - x) < 6 and s[2] > y for s in sp))
    panels, cur = [], [xt[0]]
    for a in xt[1:]:
        (cur.append(a) if a[1] < cur[-1][1] else (panels.append(cur), cur := [a]))
    panels.append(cur)
    yt = sorted({(round(y, 2), min((s for s in sp if abs(s[2] - y) < 4 and s[1] < x), key=lambda s: x - s[1])[0])
                 for o, y, x in tk if o == "y" and any(abs(s[2] - y) < 4 and s[1] < x for s in sp)})
    fy = fit(yt)
    out = []
    for pan in panels:
        fx = fit(pan)
        lo, hi = pan[0][0] - 6, pan[-1][0] + 14
        ser = {}
        for c, x, y in mk:
            if lo <= x <= hi:
                ser.setdefault(c, []).append((round(fx(x), 4), round(fy(y), 4)))
        out.append({k: sorted(v, reverse=True) for k, v in ser.items()})
    return out


def skipcost(path):
    pg = fitz.open(path)[0]
    sp, tk = spans(pg), ticks(pg)
    fb = [(x, y) for c, x, y in markers(pg) if c == "fb" and y > 15]       # the legend marker sits above the panels
    # the FBCache line's right axes: tick labels drawn in its colour, right of each panel
    lab = [s for s in sp if abs(s[3] - 0xDD8452) < 0x101010]
    yt = [(o, y, x) for o, y, x in tk if o == "y"]
    res = []
    xs = sorted(fb)
    groups, cur = [], [xs[0]]
    for a in xs[1:]:
        (cur.append(a) if a[0] - cur[-1][0] < 30 else (groups.append(cur), cur := [a]))
    groups.append(cur)
    for g in groups:
        right = min((x for o, y, x in yt if x > g[-1][0]), default=None)
        ax = sorted((y, min((s for s in lab if abs(s[2] - y) < 4 and s[1] > x), key=lambda s: s[1] - x)[0])
                    for o, y, x in yt if right is not None and abs(x - right) < 1.0
                    and any(abs(s[2] - y) < 4 and s[1] > x for s in lab))
        fy = fit(ax) if len(ax) >= 2 else None
        res.append([round(fy(y), 4) if fy else None for x, y in g])
    return res


def main():
    os.makedirs("paper/fig/data", exist_ok=True)
    cov = coverage("paper/fig/fig_coverage.pdf")
    json.dump({"source": "paper/fig/fig_coverage.pdf (make_figs.py, A800 probes, lost 10-29)",
               "panels": ["Wan2.1", "LTX (held out)", "FLUX.2-klein"], "series": ["C0 teacher", "C1 student", "C2 rCM"],
               "points": cov}, open("paper/fig/data/fig_coverage_points.json", "w"), indent=1)
    sk = skipcost("paper/fig/fig_skipcost.pdf")
    json.dump({"source": "paper/fig/fig_skipcost.pdf (make_figs.py, A800 probes, lost 10-29)",
               "panels": ["AnyFlow", "rCM", "FLUX.2-klein", "LTX-Video (held out)"],
               "fbcache_signal_by_call": sk}, open("paper/fig/data/fig_skipcost_points.json", "w"), indent=1)
    print(json.dumps(cov, indent=0)[:1500]); print(sk)


if __name__ == "__main__":
    main()
