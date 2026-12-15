"""Level II radar loops at tornado time, for storm-mode review (supercell vs QLCS).

For each tornado (CSV: ef, n, spc_id, first_utc, lat, lon, end_lat, end_lon, state, path_mi): pick the nearest WSR-88D
20-200 km from the tornado start (closest one otherwise), list its volumes in the public Unidata Level II bucket (the
source the HHwx Radar Archive uses), take those from t0-21 min to t0+6 min, and render the lowest reflectivity and
velocity sweeps in a 150 x 150 km window centred on the tornado start (white circle; track as a white line).
Outputs per tornado:
  strip/<tag>.png : 3 times (about t0-15, t0-7, t0) x (reflectivity, velocity), for the classifier to look at
  loop/<tag>.gif  : every volume in the window, reflectivity | velocity side by side, for Hunter
usage: python3 tornado_l2.py CASES.csv SITES.json OUT_DIR [--chunk=K/N]
"""
import csv, io, json, math, os, re, sys, time, urllib.parse, urllib.request, warnings
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyart
from PIL import Image

BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com"
HALF_KM = 75.0


def km(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1.0, h)))


def get(url, tries=3):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "l2-mode-check/1.0"}), timeout=120).read()
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def volumes(site, t0):
    out = []
    for day in {(t0 - timedelta(minutes=25)).date(), (t0 + timedelta(minutes=10)).date()}:
        pre = f"{day:%Y/%m/%d}/{site}/"
        token = ""
        while True:
            x = get(f"{BUCKET}/?list-type=2&prefix={pre}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else ""))
            if x is None:
                break
            s = x.decode()
            for key in re.findall(r"<Key>([^<]+)</Key>", s):
                m = re.search(r"(\d{8})_(\d{6})", key)
                if not m or key.endswith("_MDM") or key.endswith(".tar"):
                    continue
                t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
                if t0 - timedelta(minutes=21) <= t <= t0 + timedelta(minutes=6):
                    out.append((t, key))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", s)
            if not m:
                break
            token = m.group(1)
    return sorted(set(out))


def sweeps(radar):
    """lowest sweep with reflectivity, lowest sweep with velocity"""
    ref = vel = None
    for i in range(radar.nsweeps):
        sl = radar.get_slice(i)
        el = float(np.round(radar.fixed_angle["data"][i], 1))
        if el > 1.6:
            continue
        if ref is None and "reflectivity" in radar.fields and np.ma.count(radar.fields["reflectivity"]["data"][sl]) > 1000:
            ref = i
        if vel is None and "velocity" in radar.fields and np.ma.count(radar.fields["velocity"]["data"][sl]) > 1000:
            vel = i
    return ref, vel


def xy(site, ll):
    c = math.cos(math.radians(site[0]))
    return (ll[1] - site[1]) * 111.2 * c, (ll[0] - site[0]) * 111.2


def cmap(name):
    for n in (name, "pyart_" + name):
        if n in matplotlib.colormaps:
            return n
    return "turbo" if name == "NWSRef" else "RdBu_r"


def panel(ax, radar, sw, field, site, p0, p1, title):
    d = pyart.graph.RadarDisplay(radar)
    if field == "reflectivity":
        d.plot_ppi(field, sw, ax=ax, vmin=-10, vmax=75, cmap=cmap("NWSRef"), colorbar_flag=False, title_flag=False,
                   axislabels_flag=False)
    else:
        d.plot_ppi(field, sw, ax=ax, vmin=-35, vmax=35, cmap=cmap("NWSVel"), colorbar_flag=False, title_flag=False,
                   axislabels_flag=False)
    x0, y0 = xy(site, p0)
    x1, y1 = xy(site, p1)
    ax.plot([x0, x1], [y0, y1], color="white", lw=1.6)
    ax.plot([x0], [y0], marker="o", ms=11, mfc="none", mec="white", mew=2)
    ax.set_xlim(x0 - HALF_KM, x0 + HALF_KM)
    ax.set_ylim(y0 - HALF_KM, y0 + HALF_KM)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#111")
    ax.set_title(title, fontsize=9, color="white")


def main():
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    sites = [s for s in json.load(open(sys.argv[2])) if s["id"].startswith("K")]
    outd = sys.argv[3]
    for a in sys.argv[4:]:
        if a.startswith("--chunk="):
            k, n = map(int, a.split("=", 1)[1].split("/"))
            rows = rows[k::n]
    for sub in ("strip", "loop"):
        os.makedirs(os.path.join(outd, sub), exist_ok=True)
    log = open(os.path.join(outd, "l2_log.tsv"), "a", encoding="utf-8")
    for r in rows:
        tag = f"ef{r['ef']}_{int(r['n']):02d}"
        t0 = datetime.strptime(r["first_utc"], "%Y-%m-%d %H:%M")
        p0 = (float(r["lat"]), float(r["lon"]))
        p1 = (float(r.get("end_lat") or p0[0]), float(r.get("end_lon") or p0[1]))
        ranked = sorted(sites, key=lambda s: km((s["lat"], s["lon"]), p0))
        good = [s for s in ranked if 20 <= km((s["lat"], s["lon"]), p0) <= 200]
        cands = (good[:2] + ranked[:1]) if good else ranked[:2]
        vols, site = [], None
        for s in cands:
            vols = volumes(s["id"], t0)
            if len(vols) >= 2:
                site = s
                break
        if not site:
            log.write(f"{tag}\tNO VOLUMES\n")
            print(tag, "no volumes", flush=True)
            continue
        sll = (site["lat"], site["lon"])
        frames = []
        for t, key in vols:
            raw = get(f"{BUCKET}/{key}")
            if raw is None:
                continue
            try:
                radar = pyart.io.read_nexrad_archive(io.BytesIO(raw))
            except Exception as e:
                log.write(f"{tag}\t{key}\tREAD {e}\n")
                continue
            rs, vs = sweeps(radar)
            if rs is None:
                continue
            frames.append((t, radar, rs, vs))
        if not frames:
            log.write(f"{tag}\tNO FRAMES\n")
            continue
        dist = km(sll, p0)
        head = f"EF{r['ef']} #{r['n']}  {r['first_utc']}Z {r.get('state', '')}  {site['id']} ({dist:.0f} km)"
        # loop
        gif = []
        for t, radar, rs, vs in frames:
            fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), dpi=80, facecolor="#111")
            dt = int((t - t0).total_seconds() // 60)
            panel(axs[0], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z ({dt:+d} min) reflectivity")
            if vs is not None:
                panel(axs[1], radar, vs, "velocity", sll, p0, p1, "velocity")
            else:
                axs[1].axis("off")
            fig.suptitle(head, color="white", fontsize=10)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="#111")
            plt.close(fig)
            gif.append(Image.open(io.BytesIO(buf.getvalue())).convert("P", palette=Image.ADAPTIVE, colors=128))
        gif[0].save(os.path.join(outd, "loop", tag + ".gif"), save_all=True, append_images=gif[1:], duration=700, loop=0)
        # strip: 3 times
        want = [t0 - timedelta(minutes=15), t0 - timedelta(minutes=7), t0]
        pick = []
        for w in want:
            f = min(frames, key=lambda f: abs((f[0] - w).total_seconds()))
            if f not in pick:
                pick.append(f)
        fig, axs = plt.subplots(2, len(pick), figsize=(3.3 * len(pick), 6.8), dpi=80, facecolor="#111", squeeze=False)
        for j, (t, radar, rs, vs) in enumerate(pick):
            dt = int((t - t0).total_seconds() // 60)
            panel(axs[0][j], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z ({dt:+d}) refl")
            if vs is not None:
                panel(axs[1][j], radar, vs, "velocity", sll, p0, p1, f"{t:%H:%M}Z velocity")
            else:
                axs[1][j].axis("off")
        fig.suptitle(head, color="white", fontsize=11)
        fig.savefig(os.path.join(outd, "strip", tag + ".png"), facecolor="#111")
        plt.close(fig)
        log.write(f"{tag}\tOK\t{site['id']}\t{dist:.0f} km\t{len(frames)} volumes\n")
        print(tag, site["id"], f"{dist:.0f} km", len(frames), "volumes", flush=True)


if __name__ == "__main__":
    main()
