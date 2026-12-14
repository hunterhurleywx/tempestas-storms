"""Preview a CM1 run: animated GIF + key-frame sheet + per-minute stats CSV.

Runs inside WSL (needs python3-netcdf4, numpy, matplotlib, pillow):
    python3 tools/cm1_preview.py <run_dir> <out_prefix> "<title>" [step_minutes]

Top panel: composite reflectivity (dBZ) seen from above, with updraft-helicity contours
(rotating updrafts / mesocyclones). Bottom panel: side view (max across y) of total condensate.
The grid moves with the storm (umove/vmove), so positions are storm-relative.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from netCDF4 import Dataset  # noqa: E402
from PIL import Image  # noqa: E402

# NWS-style reflectivity table (5 dBZ bins from 5 to 75)
DBZ_LEVELS = list(range(5, 80, 5))
DBZ_COLORS = ["#04e9e7", "#019ff4", "#0300f4", "#02fd02", "#01c501", "#008e00", "#fdf802",
              "#e5bc00", "#fd9500", "#fd0000", "#d40000", "#bc0000", "#f800fd", "#9854c6"]
DBZ_CMAP = ListedColormap(DBZ_COLORS)
DBZ_CMAP.set_under("#111418")
DBZ_NORM = BoundaryNorm(DBZ_LEVELS, DBZ_CMAP.N)


def frames(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "cm1out_0*.nc")))
    if not files:
        sys.exit(f"no cm1out_*.nc in {run_dir}")
    return files


def read(path):
    with Dataset(path) as nc:
        t = float(nc["time"][0])
        x = nc["xh"][:]; y = nc["yh"][:]; z = nc["zh"][:]
        cref = nc["cref"][0] if "cref" in nc.variables else nc["dbz"][0].max(axis=0)
        uh = nc["uh"][0] if "uh" in nc.variables else np.zeros_like(cref)
        cond = sum(nc[v][0] for v in ("qc", "qr", "qi", "qs", "qg") if v in nc.variables)
        w = nc["winterp"][0] if "winterp" in nc.variables else nc["w"][0]
        zv = nc["zvort"][0] if "zvort" in nc.variables else None
        return dict(t=t, x=x, y=y, z=z, cref=np.asarray(cref), uh=np.asarray(uh),
                    side=np.asarray(cond).max(axis=1), wmax=float(np.max(w)),
                    zvmax=float(np.max(zv)) if zv is not None else float("nan"))


def draw(d, title, fig=None):
    fig = fig or plt.figure(figsize=(8, 8.4), dpi=90, facecolor="#0b0d10")
    fig.clf()
    ax1 = fig.add_axes([0.08, 0.40, 0.84, 0.52])
    ax2 = fig.add_axes([0.08, 0.06, 0.84, 0.26])
    for ax in (ax1, ax2):
        ax.set_facecolor("#111418")
        ax.tick_params(colors="#9aa4b2", labelsize=8)
        for s in ax.spines.values():
            s.set_color("#333a44")
    ax1.pcolormesh(d["x"], d["y"], d["cref"], cmap=DBZ_CMAP, norm=DBZ_NORM, shading="auto")
    if np.max(d["uh"]) >= 75:
        ax1.contour(d["x"], d["y"], d["uh"], levels=[75, 150, 300], colors=["#ffffff", "#ff66ff", "#ff2222"],
                    linewidths=[0.8, 1.0, 1.4])
    ax1.set_aspect("equal")
    ax1.set_title(f"{title}   t = {d['t'] / 60:5.0f} min   composite dBZ + updraft helicity",
                  color="#e6e9ee", fontsize=9, loc="left")
    ax1.set_xlabel("x (km, storm-following)", color="#9aa4b2", fontsize=8)
    lq = np.log10(np.maximum(d["side"], 1e-6))
    ax2.pcolormesh(d["x"], d["z"], lq, cmap="bone", vmin=-5.5, vmax=-1.8, shading="auto")
    ax2.set_ylim(0, 16)
    ax2.set_title(f"side view: total condensate (max across y)   max w {d['wmax']:4.0f} m/s",
                  color="#e6e9ee", fontsize=9, loc="left")
    ax2.set_ylabel("z (km)", color="#9aa4b2", fontsize=8)
    return fig


def main():
    run_dir, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    files = frames(run_dir)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    stats, gif, keys = [], [], {}
    key_minutes = {30, 60, 90, 120, 150, 180}
    fig = None
    for i, f in enumerate(files):
        d = read(f)
        minute = int(round(d["t"] / 60))
        stats.append([minute, round(float(d["cref"].max()), 1), round(d["wmax"], 1),
                      round(float(d["uh"].max()), 0), round(d["zvmax"], 4)])
        if minute % step == 0 or minute in key_minutes:
            fig = draw(d, title, fig)
            fig.canvas.draw()
            img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
            if minute % step == 0:
                gif.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
            if minute in key_minutes:
                keys[minute] = img
    with open(out + "_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["minute", "max_cref_dBZ", "max_w_ms", "max_uh_m2s2", "max_zvort_s-1"])
        w.writerows(stats)
    gif[0].save(out + ".gif", save_all=True, append_images=gif[1:], duration=120, loop=0, optimize=True)
    if keys:
        ks = [keys[k] for k in sorted(keys)]
        wd, ht = ks[0].size
        cols = 3
        rows = (len(ks) + cols - 1) // cols
        sheet = Image.new("RGB", (wd * cols, ht * rows), "#0b0d10")
        for n, im in enumerate(ks):
            sheet.paste(im, ((n % cols) * wd, (n // cols) * ht))
        sheet.save(out + "_keyframes.png")
    peak = max(stats, key=lambda r: r[3])
    print(f"{title}: {len(files)} frames; peak UH {peak[3]:.0f} m2/s2 at {peak[0]} min; "
          f"max dBZ {max(r[1] for r in stats):.0f}; max w {max(r[2] for r in stats):.0f} m/s")


if __name__ == "__main__":
    main()
