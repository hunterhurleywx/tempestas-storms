"""Point soundings from RAP 13 km (grid 130) analyses, written in Tempestas's .snd format.

Source order per hour: NOAA's AWS copy (noaa-rap-pds, ~2021 on), then NCEI THREDDS model-rap130anl,
then model-rap130anl-old (2016 -> ~2020; the source Chase Archive uses). Each hourly file is fetched
once and shared by every case that needs that hour.

Profile: surface (PRES/HGT surface, 2 m T and Td, 10 m wind) then every isobaric level above the
surface (25 hPa spacing), heights MSL, Td from RH, winds rotated from grid-relative to earth-relative.

usage: python3 rap_soundings.py CASES.csv OUT_DIR [--offsets=-1,0,1] [--only=N] [--chunk=K/N]
  CASES.csv needs: day, sounding_utc (YYYYMMDD_HH), lat, lon, and optional kind/state/max_hail_in/max_gust_mph.
"""
import csv, math, os, sys, time, urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np
import pygrib

LOV, LATIN = -95.0, 25.0                    # grid 130 Lambert conformal
CONE = math.sin(math.radians(LATIN))


def urls(t):
    d, h = t.strftime("%Y%m%d"), t.strftime("%H")
    ym = t.strftime("%Y%m")
    yield f"https://noaa-rap-pds.s3.amazonaws.com/rap.{d}/rap.t{h}z.awp130pgrbf00.grib2"
    for m in ("model-rap130anl", "model-rap130anl-old"):
        yield f"https://www.ncei.noaa.gov/thredds/fileServer/{m}/{ym}/{d}/rap_130_{d}_{h}00_000.grb2"


def fetch(t, path):
    for u in urls(t):
        for attempt in range(3):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "rap-point-soundings/1.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                if os.path.getsize(path) > 1_000_000:
                    return u
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(5 * (attempt + 1))
            except Exception:
                time.sleep(5 * (attempt + 1))
    return None


def td_from_rh(t_c, rh):
    rh = np.clip(rh, 1, 100)
    a, b = 17.625, 243.04
    g = np.log(rh / 100) + a * t_c / (b + t_c)
    return b * g / (a - g)


def profiles(path, points):
    """points: list of (lat, lon). Returns list of (p, z, t, td, u, v) arrays."""
    g = pygrib.open(path)
    lats, lons = g.message(1).latlons()
    idx = []
    for la, lo in points:
        d = (lats - la) ** 2 + ((lons - (lo % 360 if lons.max() > 180 else lo)) * math.cos(math.radians(la))) ** 2
        idx.append(np.unravel_index(np.argmin(d), d.shape))
    iso = defaultdict(dict)
    sfc = {}
    rel = False
    for m in g:
        sn, lt, lv = m.shortName, m.typeOfLevel, m.level
        if lt == "isobaricInhPa" and sn in ("t", "r", "u", "v", "gh"):
            iso[lv][sn] = m.values
            if sn == "u":
                rel = bool(m["uvRelativeToGrid"])
        elif lt == "surface" and sn in ("sp", "orog"):
            sfc[sn] = m.values
        elif lt == "heightAboveGround" and ((sn in ("2t", "2d") and lv == 2) or (sn in ("10u", "10v") and lv == 10)):
            sfc[sn] = m.values
    g.close()
    levs = sorted((k for k, v in iso.items() if len(v) == 5), reverse=True)
    out = []
    for (la, lo), (j, i) in zip(points, idx):
        ang = CONE * math.radians(((lo - LOV) + 180) % 360 - 180) if rel else 0.0
        ca, sa = math.cos(ang), math.sin(ang)
        rot = lambda u, v: (ca * u + sa * v, -sa * u + ca * v)
        ps = sfc["sp"][j, i] / 100.0
        u10, v10 = rot(sfc["10u"][j, i], sfc["10v"][j, i])
        rows = [(ps, sfc["orog"][j, i], sfc["2t"][j, i] - 273.15, sfc["2d"][j, i] - 273.15, u10, v10)]
        for p in levs:
            if p >= ps - 1:
                continue
            L = iso[p]
            t = L["t"][j, i] - 273.15
            u, v = rot(L["u"][j, i], L["v"][j, i])
            rows.append((float(p), L["gh"][j, i], t, float(td_from_rh(t, L["r"][j, i])), u, v))
        out.append(np.array(rows, dtype=float))
    return out


def main():
    cases = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    outd = sys.argv[2]
    offs = [-1, 0, 1]
    only, chunk = None, None
    for a in sys.argv[3:]:
        if a.startswith("--chunk="):
            k, n = a.split("=", 1)[1].split("/")
            chunk = (int(k), int(n))
        if a.startswith("--offsets="):
            offs = [int(x) for x in a.split("=", 1)[1].split(",")]
        if a.startswith("--only="):
            only = int(a.split("=", 1)[1])
    if only:
        cases = cases[:only]
    if chunk:
        cases = cases[chunk[0]::chunk[1]]
    os.makedirs(outd, exist_ok=True)
    need = defaultdict(list)                                     # hour -> [(case, offset)]
    for c in cases:
        t0 = datetime.strptime(c["sounding_utc"], "%Y%m%d_%H")
        for o in offs:
            need[t0 + timedelta(hours=o)].append((c, o))
    log = open(os.path.join(outd, "_log.tsv"), "a", encoding="utf-8")
    ok = bad = 0
    for t in sorted(need):
        tmp = os.path.join(outd, "_tmp.grib2")
        t1 = time.time()
        src = fetch(t, tmp)
        if not src:
            for c, o in need[t]:
                log.write(f"{c['day']}\t{t:%Y%m%d_%H}\tMISSING\n")
                bad += 1
            continue
        try:
            profs = profiles(tmp, [(float(c["lat"]), float(c["lon"])) for c, _ in need[t]])
        except Exception as e:
            for c, o in need[t]:
                log.write(f"{c['day']}\t{t:%Y%m%d_%H}\tPARSE {e}\n")
                bad += 1
            continue
        for (c, o), prof in zip(need[t], profs):
            name = f"{c['day'].replace('-', '')}_{c.get('state', 'xx').lower()}_{t:%H}z"
            with open(os.path.join(outd, name + ".snd"), "w", encoding="utf-8", newline="\n") as f:
                f.write(f"# day: {c['day']}\n# valid: {t:%Y%m%d_%H}00 UTC (offset {o:+d} h from pre-storm hour)\n")
                f.write(f"# point: {c['lat']}, {c['lon']}\n# kind: {c.get('kind', '')}  max_hail_in: {c.get('max_hail_in', '')}"
                        f"  max_gust_mph: {c.get('max_gust_mph', '')}\n# source: {src}\n")
                f.write(f"name {name}\nlevels\n")
                for r in prof:
                    f.write("{:.3f} {:.2f} {:.3f} {:.3f} {:.3f} {:.3f}\n".format(*r))
            log.write(f"{c['day']}\t{t:%Y%m%d_%H}\tOK\t{len(prof)} levels\t{src.split('/')[2]}\n")
            ok += 1
        print(f"{t:%Y-%m-%d %H}z: {len(need[t])} soundings in {time.time() - t1:.0f}s from {src.split('/')[2]}", flush=True)
        os.remove(tmp)
    print(f"done: {ok} soundings, {bad} failed")


if __name__ == "__main__":
    main()
