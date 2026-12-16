"""Find real storms (>= 50 dBZ cores) in the Tempestas region on random afternoons, from Iowa State's national n0q
mosaic, for the 'null storm' sample (storms with no reports; reports are filtered out afterwards on the PC).

usage: python3 null_storms.py OUT.csv N_TIMES SEED [--chunk=K/N]
Writes: utc, lat, lon, area_km2, max_dbz (up to 3 largest cores per image).
"""
import csv, io, math, random, sys, time, urllib.request
from datetime import datetime, timedelta
import numpy as np
from PIL import Image
from scipy import ndimage

LON0, LAT0, RES = -126.0, 50.0, 0.005
S, N, W, E = 36.5, 43.5, -100.0, -86.0
CORE = 165                                   # n0q index for 50 dBZ (dBZ = idx*0.5 - 32.5)


def times(n, seed):
    rnd = random.Random(seed)
    months = [3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 9, 10]
    out = set()
    while len(out) < n:
        y, m = rnd.randint(2016, 2026), rnd.choice(months)
        if y == 2026 and m > 11:
            continue
        d = rnd.randint(1, 28)
        h = rnd.choice([20, 21, 22, 23, 24])
        out.add(datetime(y, m, d) + timedelta(hours=h))
    return sorted(out)


def fetch(t):
    url = f"https://mesonet.agron.iastate.edu/archive/data/{t:%Y/%m/%d}/GIS/uscomp/n0q_{t:%Y%m%d%H%M}.png"
    for a in range(3):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "null-storm-sample/1.0"}), timeout=120).read()
            return np.array(Image.open(io.BytesIO(data)))
        except Exception:
            time.sleep(3 * (a + 1))
    return None


def main():
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    T = times(n, seed)
    for a in sys.argv[4:]:
        if a.startswith("--chunk="):
            k, m = map(int, a.split("=", 1)[1].split("/"))
            T = T[k::m]
    r0, r1 = int((LAT0 - N) / RES), int((LAT0 - S) / RES)
    c0, c1 = int((W - LON0) / RES), int((E - LON0) / RES)
    rows = []
    for t in T:
        a = fetch(t)
        if a is None:
            continue
        sub = a[r0:r1, c0:c1]
        lab, nobj = ndimage.label(sub >= CORE)
        if not nobj:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, nobj + 1))
        for i in np.argsort(sizes)[::-1][:3]:
            if sizes[i] < 40:
                break
            rr, cc = np.nonzero(lab == i + 1)
            lat = LAT0 - (r0 + rr.mean()) * RES
            lon = LON0 + (c0 + cc.mean()) * RES
            km2 = sizes[i] * (RES * 111.2) ** 2 * math.cos(math.radians(lat))
            rows.append({"utc": t.strftime("%Y-%m-%d %H:%M"), "lat": round(lat, 3), "lon": round(lon, 3),
                         "area_km2": round(km2), "max_dbz": float(sub[rr, cc].max()) * 0.5 - 32.5})
        time.sleep(0.3)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["utc", "lat", "lon", "area_km2", "max_dbz"])
        w.writeheader()
        w.writerows(rows)
    print(len(T), "images,", len(rows), "storm cores")


if __name__ == "__main__":
    main()
