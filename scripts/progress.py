"""Progress of a running CM1 storm: a small picture sheet plus the numbers so far, with warnings.

    python3 scripts/progress.py <trimmed nc dir> <out_prefix> "<title>" <minute>

Draws the last six key moments (every 15 minutes) up to <minute>; reads one frame in five minutes for the numbers.
Warnings (they never stop the storm): DYING = strongest updraft of the last 20 min below 20 m/s and below half the best
so far; EDGE = the echo's core (50 dBZ, or the strongest rotation) has come within 8 km of the box's side.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

from cm1_preview import draw, read


def main():
    run_dir, out, title, now = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    files = sorted(glob.glob(os.path.join(run_dir, "cm1out_0*.nc")))
    by_minute = {}
    for f in files:
        by_minute[int(os.path.basename(f)[7:13]) - 1] = f      # file 1 = t = 0, one file per minute
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows, warn, pictures = [], [], []
    keys = [m for m in range(15, now + 1, 15) if m in by_minute][-6:]
    for m in sorted(k for k in by_minute if k <= now and (k % 5 == 0 or k in keys)):
        d = read(by_minute[m])
        x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
        side = None
        core = d["cref"] >= 50
        if core.any():
            j, i = np.where(core)
            side = min(x[-1] - x[i].mean(), x[i].mean() - x[0], y[-1] - y[j].mean(), y[j].mean() - y[0])
        if d["uh"].max() >= 150:
            j, i = np.unravel_index(np.argmax(d["uh"]), d["uh"].shape)
            r = min(x[-1] - x[i], x[i] - x[0], y[-1] - y[j], y[j] - y[0])
            side = r if side is None else min(side, r)
        rows.append((m, float(d["cref"].max()), d["wmax"], float(d["uh"].max()), side))
        if m in keys:
            fig = draw(d, title)
            fig.canvas.draw()
            pictures.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"))
            fig.clf()
    last = [r for r in rows if r[0] > now - 20]
    if now >= 45 and last and max(r[2] for r in last) < min(20, .5 * max(r[2] for r in rows)):
        warn.append("DYING: strongest updraft of the last 20 min %.0f m/s, best so far %.0f" % (max(r[2] for r in last), max(r[2] for r in rows)))
    if rows and rows[-1][4] is not None and rows[-1][4] < 8:
        warn.append("EDGE: the core is %.0f km from the side of the box" % rows[-1][4])
    if pictures:
        w, h = pictures[0].size
        sheet = Image.new("RGB", (w * min(3, len(pictures)), h * ((len(pictures) + 2) // 3)), "#0b0d10")
        for n, p in enumerate(pictures):
            sheet.paste(p, (n % 3 * w, n // 3 * h))
        sheet.save(out + ".png")
    with open(out + ".tmp", "w") as fh:
        fh.write(f"{title} at minute {now}: {'; '.join(warn) or 'no warning'}\nminute dBZ updraft_ms rotation_m2s2 km_to_side\n")
        for r in rows:
            fh.write("%d %.0f %.0f %.0f %s\n" % (*r[:4], "-" if r[4] is None else "%.0f" % r[4]))
    os.replace(out + ".tmp", out + ".txt")      # last: the waiting step looks for this name
    print(open(out + ".txt").readline().strip())


if __name__ == "__main__":
    main()
