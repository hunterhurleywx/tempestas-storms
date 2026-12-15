"""Storm mode at tornado time from Iowa State's national reflectivity mosaic (n0q, 5-min, 0.005 deg, 2012+).

For each tornado (CSV: spc_id, tier, first_utc, lat, lon, path_mi; optional end lat/lon), fetch the mosaic closest to the
tornado start, take the biggest >= 40 dBZ echo within 10 km of the start point (no gap-joining), and measure it:
  length = extent along its major axis (km), width = extent across it, aspect = length / width.
  QLCS      : length >= 100 km and aspect >= 3 (line), or length >= 150 km / area >= 8000 km2 (bow echo, MCS)
  cluster   : length 50-150 km, not QLCS            (cells in a cluster / broken line: supercell possible)
  discrete  : length < 50 km                        (isolated cell)
  check     : no echo within 10 km of the tornado, or length 80-130 km with aspect 2.5-3.5
Writes mode.csv and a 360 px crop per tornado (about 200 x 200 km, tornado start marked) for the contact sheets.

usage: python3 tornado_mode.py CASES.csv OUT_DIR [--chunk=K/N]
"""
import csv, io, math, os, sys, time, urllib.request
from datetime import datetime, timedelta
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

LON0, LAT0, RES = -126.0, 50.0, 0.005
DBZ_CORE = int(os.environ.get("MODE_DBZ", 50)) * 2 + 65   # n0q: dBZ = index * 0.5 - 32.5; cores = 50 dBZ by default
HALF_LAT, HALF_LON = 3.0, 4.0                 # analysis window (deg) so long lines are not cut off
CROP_LAT, CROP_LON = 0.9, 1.2                 # picture window (deg)


def fetch(t):
    for k in range(0, 4):                     # nearest 5-min file, then step back if missing
        tt = t - timedelta(minutes=5 * k)
        url = (f"https://mesonet.agron.iastate.edu/archive/data/{tt:%Y/%m/%d}/GIS/uscomp/n0q_{tt:%Y%m%d%H%M}.png")
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "storm-mode-check/1.0"})
                data = urllib.request.urlopen(req, timeout=120).read()
                return Image.open(io.BytesIO(data)), tt
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(3 * (attempt + 1))
            except Exception:
                time.sleep(3 * (attempt + 1))
    return None, None


def px(lat, lon):
    return int(round((LAT0 - lat) / RES)), int(round((lon - LON0) / RES))


def classify(img, lat, lon):
    a = np.array(img)
    r0, c0 = px(lat + HALF_LAT, lon - HALF_LON)
    r1, c1 = px(lat - HALF_LAT, lon + HALF_LON)
    r0, c0 = max(r0, 0), max(c0, 0)
    sub = a[r0:r1, c0:c1]
    mask = sub >= DBZ_CORE                                  # no gap-joining: separate cells stay separate
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    tr, tc = px(lat, lon)
    tr, tc = tr - r0, tc - c0
    kx = RES * 111.2 * math.cos(math.radians(lat))
    ky = RES * 111.2
    rad = int(10 / ky)                                   # the biggest echo within 10 km of the tornado start
    win = lab[max(tr - rad, 0):tr + rad + 1, max(tc - rad, 0):tc + rad + 1]
    ids = np.unique(win[win > 0])
    obj, dist = 0, 0.0
    if len(ids):
        sizes = ndimage.sum(np.ones_like(lab), lab, ids)
        obj = int(ids[int(np.argmax(sizes))])
        rr, cc = np.nonzero(win == obj)
        dist = float(np.min(np.hypot((rr - min(rad, tr)) * ky, (cc - min(rad, tc)) * kx)))
    if obj == 0:
        return dict(mode="check", reason="no 40 dBZ echo within 10 km", length_km=0, width_km=0, aspect=0, area_km2=0, dist_km=0)
    rr, cc = np.nonzero(lab == obj)
    X = np.c_[cc * kx, rr * ky]
    X = X - X.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov(X.T))
    p1, p2 = X @ evec[:, 1], X @ evec[:, 0]
    L, Wd = float(p1.max() - p1.min()), float(max(p2.max() - p2.min(), 1.0))
    asp, area = L / Wd, len(rr) * kx * ky
    QL, QA = float(os.environ.get("MODE_QL", 100)), float(os.environ.get("MODE_QAREA", 4000))
    if (L >= QL and asp >= 3) or L >= 1.5 * QL or area >= QA:
        mode = "QLCS"                                    # line, bow echo or MCS
    elif L >= 50:
        mode = "cluster"
    else:
        mode = "discrete"
    reason = ""
    if 80 <= L <= 130 and 2.5 <= asp <= 3.5:
        reason = f"borderline ({mode})"
        mode = "check"
    return dict(mode=mode, reason=reason, length_km=round(L), width_km=round(Wd), aspect=round(asp, 1),
                area_km2=round(area), dist_km=round(dist, 1))


def crop(img, lat, lon, lat1, lon1, title, path):
    r0, c0 = px(lat + CROP_LAT, lon - CROP_LON)
    r1, c1 = px(lat - CROP_LAT, lon + CROP_LON)
    sub = img.crop((max(c0, 0), max(r0, 0), c1, r1)).convert("RGB")
    bg = Image.new("RGB", sub.size, (24, 24, 28))
    a = np.array(img.crop((max(c0, 0), max(r0, 0), c1, r1)))
    rgb = np.where((a > 40)[..., None], np.array(sub), np.array(bg))   # hide < ~-12 dBZ noise
    im = Image.fromarray(rgb.astype(np.uint8)).resize((360, int(360 * sub.size[1] / sub.size[0])))
    d = ImageDraw.Draw(im)
    sx, sy = im.size[0] / sub.size[0], im.size[1] / sub.size[1]
    tr, tc = px(lat, lon)
    x, y = (tc - max(c0, 0)) * sx, (tr - max(r0, 0)) * sy
    if lat1 is not None:
        er, ec = px(lat1, lon1)
        d.line([(x, y), ((ec - max(c0, 0)) * sx, (er - max(r0, 0)) * sy)], fill=(255, 255, 255), width=2)
    d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 255, 255), width=2)
    out = Image.new("RGB", (im.size[0], im.size[1] + 34), (0, 0, 0))
    out.paste(im, (0, 34))
    dd = ImageDraw.Draw(out)
    for i, line in enumerate(title.split("\n")[:2]):
        dd.text((4, 2 + 15 * i), line, fill=(255, 255, 255))
    out.save(path, optimize=True)


def main():
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    outd = sys.argv[2]
    for a in sys.argv[3:]:
        if a.startswith("--chunk="):
            k, n = map(int, a.split("=", 1)[1].split("/"))
            rows = rows[k::n]
    os.makedirs(os.path.join(outd, "crops"), exist_ok=True)
    res = []
    for r in rows:
        t0 = datetime.strptime(r["first_utc"], "%Y-%m-%d %H:%M")
        tq = (t0 + timedelta(minutes=2)).replace(second=0)
        tq = tq - timedelta(minutes=tq.minute % 5)
        img, tt = fetch(tq)
        lat, lon = float(r["lat"]), float(r["lon"])
        if img is None:
            res.append({**r, "mode_radar": "check", "reason": "no mosaic", "mosaic_utc": ""})
            continue
        m = classify(img, lat, lon)
        lat1 = float(r["end_lat"]) if r.get("end_lat") else None
        lon1 = float(r["end_lon"]) if r.get("end_lon") else None
        title = (f"{r['tier']} {r['first_utc']}Z {r.get('state', '')}  path {float(r.get('path_mi') or 0):.1f} mi\n"
                 f"radar: {m['mode']} {m['reason']}  L {m['length_km']} km  asp {m['aspect']}")
        crop(img, lat, lon, lat1, lon1, title, os.path.join(outd, "crops", f"{r['tier']}_{r['spc_id']}.png"))
        res.append({**r, "mode_radar": m["mode"], "reason": m["reason"], "mosaic_utc": tt.strftime("%Y-%m-%d %H:%M"),
                    "length_km": m["length_km"], "width_km": m["width_km"], "aspect": m["aspect"], "area_km2": m["area_km2"],
                    "echo_dist_km": m["dist_km"]})
        print(f"{r['tier']} {r['first_utc']} {r.get('state', '')}: {m['mode']} {m['reason']} L={m['length_km']} asp={m['aspect']}", flush=True)
        time.sleep(0.3)
    keys = list(dict.fromkeys(k for x in res for k in x))
    with open(os.path.join(outd, "mode.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main()
