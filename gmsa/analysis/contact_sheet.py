"""Contact sheet for visual inspection: rows = runs, columns = frames of one (prompt, seed).

  python -m gmsa.analysis.contact_sheet --pid vb000 --runs runs/p2/wan/q/base runs/p2/anyflow/q/base --out x.png
"""
import argparse, os

import numpy as np
from PIL import Image, ImageDraw

from gmsa.eval.metrics import read_media


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", default="0,20,40,60,80")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fidx = [int(x) for x in args.frames.split(",")]
    rows = []
    for run in args.runs:
        p = next((os.path.join(run, f"{args.pid}_s{args.seed}{e}") for e in (".mp4", ".png")
                  if os.path.exists(os.path.join(run, f"{args.pid}_s{args.seed}{e}"))), None)
        if p is None:
            continue
        a = read_media(p)
        tiles = [Image.fromarray(a[min(i, len(a) - 1)]) for i in fidx]
        h = int(tiles[0].height * args.width / tiles[0].width)
        tiles = [t.resize((args.width, h)) for t in tiles]
        row = Image.new("RGB", (args.width * len(tiles), h + 18), "white")
        for j, t in enumerate(tiles):
            row.paste(t, (j * args.width, 18))
        ImageDraw.Draw(row).text((4, 2), "/".join(run.rstrip("/").split("/")[-3:]), fill="black")
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sheet.save(args.out)
    print(args.out, sheet.size)


if __name__ == "__main__":
    main()
