"""Level II radar loops at tornado time, for storm-mode review (supercell vs QLCS).

Velocity is processed like the HHwx Radar Archive (main website/radar_desktop worker): the archive's own region-growing
dealiaser "Ra" (run verbatim through node, scripts/ra_dealias.js), then the "NWS fold transfer" where the RPG's dealiased
0.5 deg product 154 (N0G) is in the Unidata Level III bucket (2022+): k = round((nws - ours) / 2Vn) per gate, applied
only when the cut matches modulo 2Vn on >= 90% of gates. Colours: the archive's default ref.pal / vel.pal (velocity in mph).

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
L3 = "https://unidata-nexrad-level3.s3.amazonaws.com"
HERE = os.path.dirname(os.path.abspath(__file__))
PAL_DIR = os.path.join(HERE, "..", "cases", "palettes")
MPH = 2.23694


def pal_cmap(path, n=1024):
    """GR-style .pal (color: v r g b [r2 g2 b2], color4 with alpha) -> (ListedColormap, vmin, vmax)"""
    from matplotlib.colors import ListedColormap
    ent = []
    for line in open(path, encoding="utf-8", errors="replace"):
        l = line.strip()
        m = re.match(r"(color4?):\s*(.*)", l, re.I)
        if not m:
            continue
        nums = [float(x) for x in m.group(2).split()]
        k = 4 if m.group(1).lower() == "color4" else 3
        c1 = nums[1:1 + k]
        c2 = nums[1 + k:1 + 2 * k] if len(nums) >= 1 + 2 * k else None
        if k == 3:
            c1 = c1 + [255]
            c2 = c2 + [255] if c2 else None
        ent.append((nums[0], c1, c2))
    ent.sort(key=lambda e: e[0])
    vmin, vmax = ent[0][0], ent[-1][0]
    cols = []
    for x in np.linspace(vmin, vmax, n):
        i = max(j for j, e in enumerate(ent) if e[0] <= x + 1e-9)
        v, c1, c2 = ent[i]
        if i + 1 < len(ent):
            v2 = ent[i + 1][0]
            end = c2 if c2 else ent[i + 1][1]
            f = (x - v) / (v2 - v) if v2 > v else 0
            c = [a + (b - a) * f for a, b in zip(c1, end)]
        else:
            c = c1
        cols.append([min(max(ch / 255, 0), 1) for ch in c])
    return ListedColormap(cols), vmin, vmax


REF_CMAP = pal_cmap(os.path.join(PAL_DIR, "ref.pal"))
VEL_CMAP = pal_cmap(os.path.join(PAL_DIR, "vel.pal"))


def ra_dealias(v, nyq):
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.f32"), os.path.join(td, "out.f32")
        v.astype(np.float32).tofile(a)
        subprocess.run(["node", os.path.join(HERE, "ra_dealias.js"), a, b, str(v.shape[0]), str(v.shape[1]), str(nyq)],
                       check=True, capture_output=True)
        return np.fromfile(b, dtype=np.float32).reshape(v.shape)


def n0g_fold_transfer(v, nyq, az, rng, site3, t):
    """HHwx nwsRefine for the 0.5 deg cut: returns (v, 'N0G' or '')"""
    from metpy.io import Level3File
    keys = []
    for day in {(t - timedelta(seconds=180)).date(), (t + timedelta(seconds=60)).date()}:
        x = get(f"{L3}/?list-type=2&prefix={site3}_N0G_{day:%Y_%m_%d}")
        if x:
            keys += re.findall(r"<Key>([^<]+)</Key>", x.decode())
    kt = lambda k: datetime(*map(int, k.split("_")[-6:]))
    keys = [k for k in keys if t - timedelta(seconds=180) <= kt(k) <= t + timedelta(seconds=60)]
    keys.sort(key=lambda k: abs((kt(k) - (t - timedelta(seconds=20))).total_seconds()))
    best, ref = 0.0, None
    two = 2 * nyq
    for key in keys[:4]:
        raw = get(f"{L3}/{key}")
        if not raw:
            continue
        try:
            f = Level3File(io.BytesIO(raw))
            blk = f.sym_block[0][0]
            starts = np.mod(np.array(blk["start_az"], float), 360)
            vals = np.array(f.map_data(blk["data"]), dtype=float)
        except Exception:
            continue
        order = np.argsort(starts)
        ss, vv = starts[order], vals[order]
        ri = (np.searchsorted(ss, np.mod(az, 360), side="right") - 1) % len(ss)
        cols = np.floor(rng / 250.0).astype(int)
        ok = (cols >= 0) & (cols < vv.shape[1])
        for scale in (1.0, 0.514444, 0.44704):          # m/s, knots, mph -> m/s (unit not assumed)
            g = np.full(v.shape, np.nan)
            g[:, ok] = vv[ri][:, cols[ok]] * scale
            both = ~np.isnan(v) & ~np.isnan(g)
            if both.sum() < 1000:
                continue
            d = np.abs(np.mod(v[both] - g[both] + nyq, two) - nyq)
            m = float(np.mean(d < 2))
            if m > best:
                best, ref = m, g
        if best >= 0.98:
            break
    if ref is not None and best >= 0.9:
        both = ~np.isnan(v) & ~np.isnan(ref)
        v = v.copy()
        v[both] = v[both] + two * np.round((ref[both] - v[both]) / two)
        return v, "N0G"
    return v, ""


def hhwx_velocity(radar, vs, site_id):
    """dealias the velocity sweep in place (HHwx method) and convert to mph; returns a short tag"""
    sl = radar.get_slice(vs)
    v = np.ma.filled(radar.fields["velocity"]["data"][sl].astype(float), np.nan)
    try:
        nyq = float(np.nanmean(radar.instrument_parameters["nyquist_velocity"]["data"][sl]))
    except Exception:
        nyq = 0.0
    tag = ""
    if nyq > 0:
        v = ra_dealias(v, nyq).astype(float)
        tag = "Ra"
        t = datetime.strptime(radar.time["units"].split()[-1][:19], "%Y-%m-%dT%H:%M:%S") + timedelta(
            seconds=float(radar.time["data"][sl][0]))
        if t.year >= 2022 and abs(float(radar.fixed_angle["data"][vs]) - 0.5) < 0.15:
            v, n0g = n0g_fold_transfer(v, nyq, radar.azimuth["data"][sl], radar.range["data"], site_id[1:], t)
            tag += "+" + n0g if n0g else ""
    radar.fields["velocity"]["data"][sl] = np.ma.masked_invalid(v * MPH)
    return tag
HIRES = os.environ.get("L2_HIRES") == "1"            # zoomable review frames instead of strips/GIFs
ZOOM = os.environ.get("L2_ZOOM") == "1"              # 4-row strips: context refl/vel (150 km) + close-up refl/vel (50 km)
ZOOM_HALF = 25.0
HALF_KM = 100.0 if HIRES else 75.0
WIN_BACK, WIN_FWD = (30, 10) if HIRES else (21, 6)    # minutes around the tornado start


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
    for day in {(t0 - timedelta(minutes=WIN_BACK + 4)).date(), (t0 + timedelta(minutes=WIN_FWD + 4)).date()}:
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
                if t0 - timedelta(minutes=WIN_BACK) <= t <= t0 + timedelta(minutes=WIN_FWD):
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


def mark(ax, x0, y0, x1, y1, half):
    """open crosshair: 4 ticks pointing at the start from GAP..GAP+TICK km (centre left clear); dashed track from the gap"""
    gap, tick = max(0.07 * half, 2.5), max(0.07 * half, 2.5)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([x0 + dx * gap, x0 + dx * (gap + tick)], [y0 + dy * gap, y0 + dy * (gap + tick)], color="white", lw=1.6)
    L = math.hypot(x1 - x0, y1 - y0)
    if L > gap * 1.5:
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        ax.plot([x0 + ux * gap * 1.5, x1], [y0 + uy * gap * 1.5, y1], color="white", lw=1.0, ls=(0, (4, 3)), alpha=0.85)


def panel(ax, radar, sw, field, site, p0, p1, title, half=None):
    half = half or HALF_KM
    d = pyart.graph.RadarDisplay(radar)
    cm, lo, hi = REF_CMAP if field == "reflectivity" else VEL_CMAP
    d.plot_ppi(field, sw, ax=ax, vmin=lo, vmax=hi, cmap=cm, colorbar_flag=False, title_flag=False, axislabels_flag=False)
    x0, y0 = xy(site, p0)
    x1, y1 = xy(site, p1)
    mark(ax, x0, y0, x1, y1, half)
    ax.set_xlim(x0 - half, x0 + half)
    ax.set_ylim(y0 - half, y0 + half)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#111")
    if title:
        ax.set_title(title, fontsize=9, color="white")


def hires_case(r, tag, t0, p0, p1, site, sll, vols, outd, log):
    """1200 px reflectivity + velocity panels per volume (WebP) + meta.json, for the zoomable review viewer"""
    d = os.path.join(outd, "frames", tag)
    os.makedirs(d, exist_ok=True)
    meta = {"tag": tag, "ef": int(r["ef"]), "n": int(r["n"]), "utc": r["first_utc"], "state": r.get("state", ""),
            "path_mi": float(r.get("path_mi") or 0), "site": site["id"], "dist_km": round(km(sll, p0)),
            "half_km": HALF_KM, "frames": []}
    for i, (t, key) in enumerate(vols):
        raw = get(f"{BUCKET}/{key}")
        if raw is None:
            continue
        if raw[:2] == b"\x1f\x8b":
            import gzip
            raw = gzip.decompress(raw)
        try:
            radar = pyart.io.read_nexrad_archive(io.BytesIO(raw))
        except Exception as e:
            log.write(f"{tag}\t{key}\tREAD {e}\n")
            continue
        rs, vs = sweeps(radar)
        if rs is None:
            continue
        vt = ""
        if vs is not None:
            try:
                vt = hhwx_velocity(radar, vs, site["id"])
            except Exception as e:
                log.write(f"{tag}\t{key}\tVEL {e}\n")
        names = {}
        for field, sw in (("reflectivity", rs), ("velocity", vs)):
            if sw is None:
                continue
            fig = plt.figure(figsize=(8, 8), dpi=150, facecolor="#111")
            ax = fig.add_axes([0, 0, 1, 1])
            panel(ax, radar, sw, field, sll, p0, p1, "")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="#111")
            plt.close(fig)
            fn = f"{len(meta['frames']):02d}_{'ref' if field == 'reflectivity' else 'vel'}.webp"
            Image.open(io.BytesIO(buf.getvalue())).convert("RGB").save(os.path.join(d, fn), "WEBP", quality=80, method=4)
            names[field] = fn
        meta["frames"].append({"utc": t.strftime("%H:%M:%S"), "dt_min": round((t - t0).total_seconds() / 60, 1),
                               "elev_ref": float(radar.fixed_angle["data"][rs]),
                               "elev_vel": float(radar.fixed_angle["data"][vs]) if vs is not None else None,
                               "vel": vt, "ref_img": names.get("reflectivity"), "vel_img": names.get("velocity")})
        del radar
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    log.write(f"{tag}\tOK\t{site['id']}\t{meta['dist_km']} km\t{len(meta['frames'])} volumes (hires)\n")
    print(tag, site["id"], meta["dist_km"], "km", len(meta["frames"]), "volumes (hires)", flush=True)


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
        if HIRES:
            hires_case(r, tag, t0, p0, p1, site, sll, vols, outd, log)
            continue
        frames = []
        for t, key in vols:
            raw = get(f"{BUCKET}/{key}")
            if raw is None:
                continue
            if raw[:2] == b"\x1f\x8b":                    # older volumes are gzip-wrapped (.gz)
                import gzip
                raw = gzip.decompress(raw)
            try:
                radar = pyart.io.read_nexrad_archive(io.BytesIO(raw))
            except Exception as e:
                log.write(f"{tag}\t{key}\tREAD {e}\n")
                continue
            rs, vs = sweeps(radar)
            if rs is None:
                continue
            vtag = ""
            if vs is not None:
                try:
                    vtag = hhwx_velocity(radar, vs, site["id"])
                except Exception as e:
                    log.write(f"{tag}\t{key}\tVEL {e}\n")
            frames.append((t, radar, rs, vs, vtag))
        if not frames:
            log.write(f"{tag}\tNO FRAMES\n")
            continue
        dist = km(sll, p0)
        head = f"EF{r['ef']} #{r['n']}  {r['first_utc']}Z {r.get('state', '')}  {site['id']} ({dist:.0f} km)"
        # loop
        gif = []
        for t, radar, rs, vs, vt in ([] if ZOOM else frames):
            fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), dpi=80, facecolor="#111")
            dt = int((t - t0).total_seconds() // 60)
            panel(axs[0], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z ({dt:+d} min) reflectivity")
            if vs is not None:
                panel(axs[1], radar, vs, "velocity", sll, p0, p1, f"velocity mph ({vt})")
            else:
                axs[1].axis("off")
            fig.suptitle(head, color="white", fontsize=10)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="#111")
            plt.close(fig)
            gif.append(Image.open(io.BytesIO(buf.getvalue())).convert("P", palette=Image.ADAPTIVE, colors=128))
        if gif:
            gif[0].save(os.path.join(outd, "loop", tag + ".gif"), save_all=True, append_images=gif[1:], duration=700, loop=0)
        # strip: 3 times
        want = [t0 - timedelta(minutes=15), t0 - timedelta(minutes=7), t0]
        pick = []
        for w in want:
            f = min(frames, key=lambda f: abs((f[0] - w).total_seconds()))
            if f not in pick:
                pick.append(f)
        if ZOOM:
            fig, axs = plt.subplots(4, len(pick), figsize=(3.6 * len(pick), 14.6), dpi=100, facecolor="#111", squeeze=False)
            for j, (t, radar, rs, vs, vt) in enumerate(pick):
                dt = int((t - t0).total_seconds() // 60)
                panel(axs[0][j], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z ({dt:+d}) refl 150 km")
                panel(axs[2][j], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z refl CLOSE-UP 50 km", ZOOM_HALF)
                if vs is not None:
                    panel(axs[1][j], radar, vs, "velocity", sll, p0, p1, f"{t:%H:%M}Z vel mph ({vt}) 150 km")
                    panel(axs[3][j], radar, vs, "velocity", sll, p0, p1, f"{t:%H:%M}Z vel CLOSE-UP 50 km", ZOOM_HALF)
                else:
                    axs[1][j].axis("off")
                    axs[3][j].axis("off")
        else:
            fig, axs = plt.subplots(2, len(pick), figsize=(3.3 * len(pick), 6.8), dpi=80, facecolor="#111", squeeze=False)
            for j, (t, radar, rs, vs, vt) in enumerate(pick):
                dt = int((t - t0).total_seconds() // 60)
                panel(axs[0][j], radar, rs, "reflectivity", sll, p0, p1, f"{t:%H:%M}Z ({dt:+d}) refl")
                if vs is not None:
                    panel(axs[1][j], radar, vs, "velocity", sll, p0, p1, f"{t:%H:%M}Z vel mph ({vt})")
                else:
                    axs[1][j].axis("off")
        fig.suptitle(head, color="white", fontsize=11)
        fig.savefig(os.path.join(outd, "strip", tag + ".png"), facecolor="#111")
        plt.close(fig)
        log.write(f"{tag}\tOK\t{site['id']}\t{dist:.0f} km\t{len(frames)} volumes\n")
        print(tag, site["id"], f"{dist:.0f} km", len(frames), "volumes", flush=True)


if __name__ == "__main__":
    main()
