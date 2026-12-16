"""Pre-storm inflow soundings from RAP 13 km (grid 130) analyses, in Tempestas's .snd format.

Per case (CSV row: day, sounding_utc = main pre-storm hour, lat/lon = first report):
  1. Main hour (sounding_utc, 40-99 min before the first report): profile at the first report, from which
     the storm motion is estimated (Bunkers right-mover, 0-6 km).
  2. Inflow point: on rings 25 / 37.5 / 50 km around the first report, keep the points AHEAD of the storm
     motion (within 90 deg of it) and pick the one with the highest surface theta-e (warmest, most moist
     air = un-modified inflow, not rain-cooled outflow).
  3. Write that same point at offsets -1 (trend), 0 (main) and +1 (the report-time hour by Hunter's rounding).

Source per hour: NOAA AWS (noaa-rap-pds, ~2021 on), else NCEI THREDDS model-rap130anl, else -old (2016-~2020,
the source Chase Archive uses). Each hourly file is downloaded once and shared by all cases.
Profile: surface (PRES/HGT, 2 m T/Td, 10 m wind) then every isobaric level above the surface (25 hPa),
heights MSL, Td from RH, winds rotated grid -> earth.

usage: python3 rap_soundings.py CASES.csv OUT_DIR [--only=N] [--chunk=K/N]
"""
import csv, math, os, sys, time, urllib.request, urllib.error
from datetime import datetime, timedelta
import numpy as np
import pygrib

LOV, LATIN = -95.0, 25.0
CONE = math.sin(math.radians(LATIN))
RINGS_KM, N_AZ = (25.0, 37.5, 50.0), 16
OFFSETS = {-1: "m2h", 0: "main", 1: "report"}
if os.environ.get("SND_OFFSETS"):                     # e.g. SND_OFFSETS=0 -> main hour only
    OFFSETS = {int(o): OFFSETS[int(o)] for o in os.environ["SND_OFFSETS"].split(",")}


def urls(t):
    d, h, ym = t.strftime("%Y%m%d"), t.strftime("%H"), t.strftime("%Y%m")
    yield f"https://noaa-rap-pds.s3.amazonaws.com/rap.{d}/rap.t{h}z.awp130pgrbf00.grib2"
    for m in ("model-rap130anl", "model-rap130anl-old"):
        yield f"https://www.ncei.noaa.gov/thredds/fileServer/{m}/{ym}/{d}/rap_130_{d}_{h}00_000.grb2"
    # before RAP (May 2012): RUC 13 km analyses, same grid 130 (GRIB2 from 2012-02-10, GRIB1 before)
    for ext in ("grb2", "grb"):
        yield f"https://www.ncei.noaa.gov/thredds/fileServer/model-ruc130anl/{ym}/{d}/ruc2anl_130_{d}_{h}00_000.{ext}"


class Hour:
    """One RAP analysis hour: downloaded once, fields kept in memory while in use."""
    cache = {}

    @classmethod
    def get(cls, t, tmpdir):
        if t not in cls.cache:
            cls.cache[t] = cls(t, tmpdir)
        return cls.cache[t]

    def __init__(self, t, tmpdir):
        self.t, self.src, self.ok = t, None, False
        path = os.path.join(tmpdir, f"rap_{t:%Y%m%d%H}.grib2")
        for u in urls(t):
            for attempt in range(3):
                try:
                    req = urllib.request.Request(u, headers={"User-Agent": "rap-point-soundings/1.0"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as f:
                        while b := r.read(1 << 20):
                            f.write(b)
                    if os.path.getsize(path) > 1_000_000:
                        self.src = u
                        break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        break
                    time.sleep(5 * (attempt + 1))
                except Exception:
                    time.sleep(5 * (attempt + 1))
            if self.src:
                break
        if not self.src:
            return
        g = pygrib.open(path)
        self.lats, self.lons = g.message(1).latlons()
        self.lons = np.where(self.lons > 180, self.lons - 360, self.lons)
        self.iso, self.sfc, self.rel, self.x80, self.ext = {}, {}, False, {}, {}
        for m in g:
            sn, lt, lv = m.shortName, m.typeOfLevel, m.level
            nm = (m.name or "").lower()
            try:
                if lt == "heightAboveGround" and lv == 80 and sn in ("t", "q", "pres", "u", "v"):
                    self.x80[sn] = m.values
                elif "helicity" in nm and lt == "heightAboveGroundLayer":
                    self.ext["hlcy%02d" % (int(m.topLevel) // 1000)] = m.values
                elif "storm motion" in nm and "u-component" in nm:
                    self.ext["ustm"] = m.values
                elif "storm motion" in nm and "v-component" in nm:
                    self.ext["vstm"] = m.values
                elif lt == "isothermZero" and sn in ("gh", "hgt", "z"):
                    self.ext["fzl_msl"] = m.values
                elif "precipitable water" in nm:
                    self.ext["pwat"] = m.values
            except Exception:
                pass
            if lt == "isobaricInhPa" and sn in ("t", "r", "u", "v", "gh"):
                self.iso.setdefault(lv, {})[sn] = m.values
                if sn == "u":
                    self.rel = bool(m["uvRelativeToGrid"])
            elif lt == "surface" and sn in ("sp", "orog"):
                self.sfc[sn] = m.values
            elif lt == "heightAboveGround" and ((sn in ("2t", "2d") and lv == 2) or (sn in ("10u", "10v") and lv == 10)):
                self.sfc[sn] = m.values
        g.close()
        os.remove(path)
        self.levs = sorted((k for k, v in self.iso.items() if len(v) == 5), reverse=True)
        self.ok = True

    def ij(self, la, lo):
        d = (self.lats - la) ** 2 + ((self.lons - lo) * math.cos(math.radians(la))) ** 2
        return np.unravel_index(np.argmin(d), d.shape)

    def rot(self, lo):
        a = CONE * math.radians(((lo - LOV) + 180) % 360 - 180) if self.rel else 0.0
        return math.cos(a), math.sin(a)

    def profile(self, la, lo):
        j, i = self.ij(la, lo)
        ca, sa = self.rot(lo)
        R = lambda u, v: (ca * u + sa * v, -sa * u + ca * v)
        ps = self.sfc["sp"][j, i] / 100.0
        rows = [(ps, self.sfc["orog"][j, i], self.sfc["2t"][j, i] - 273.15, self.sfc["2d"][j, i] - 273.15,
                 *R(self.sfc["10u"][j, i], self.sfc["10v"][j, i]))]
        if len(self.x80) == 5:                          # model 80 m level: better near-ground shear / helicity
            p80, t80 = self.x80["pres"][j, i] / 100.0, self.x80["t"][j, i] - 273.15
            q = self.x80["q"][j, i]
            e = max(q * p80 / (0.622 + 0.378 * q), 1e-3)
            td80 = 243.5 * math.log(e / 6.112) / (17.67 - math.log(e / 6.112))
            if p80 < ps - 0.5:
                rows.append((p80, self.sfc["orog"][j, i] + 80.0, t80, min(td80, t80), *R(self.x80["u"][j, i], self.x80["v"][j, i])))
        for p in self.levs:
            if p >= ps - 1 or (len(rows) > 1 and p >= rows[-1][0] - 1):
                continue
            L = self.iso[p]
            t = L["t"][j, i] - 273.15
            rows.append((float(p), L["gh"][j, i], t, td_from_rh(t, L["r"][j, i]), *R(L["u"][j, i], L["v"][j, i])))
        return np.array(rows, dtype=float), (float(self.lats[j, i]), float(self.lons[j, i]))

    def extras(self, la, lo):
        """model-computed fields at the point: 0-1/0-3 km helicity, storm motion (earth-relative), 0C height AGL, PW"""
        j, i = self.ij(la, lo)
        ca, sa = self.rot(lo)
        out = {}
        for k in ("hlcy01", "hlcy03", "pwat"):
            if k in self.ext:
                out[k] = round(float(self.ext[k][j, i]), 1)
        if "ustm" in self.ext and "vstm" in self.ext:
            u, v = self.ext["ustm"][j, i], self.ext["vstm"][j, i]
            out["ustm"], out["vstm"] = round(float(ca * u + sa * v), 2), round(float(-sa * u + ca * v), 2)
        if "fzl_msl" in self.ext:
            out["fzl_agl"] = round(float(self.ext["fzl_msl"][j, i] - self.sfc["orog"][j, i]))
        return out

    def theta_e_sfc(self, la, lo):
        j, i = self.ij(la, lo)
        return theta_e(self.sfc["sp"][j, i] / 100.0, self.sfc["2t"][j, i] - 273.15, self.sfc["2d"][j, i] - 273.15)


def td_from_rh(t_c, rh):
    rh = min(max(float(rh), 1.0), 100.0)
    a, b = 17.625, 243.04
    g = math.log(rh / 100) + a * t_c / (b + t_c)
    return b * g / (a - g)


def theta_e(p, t_c, td_c):
    """Bolton (1980) equivalent potential temperature, K."""
    T, Td = t_c + 273.15, td_c + 273.15
    e = 6.112 * math.exp(17.67 * td_c / (td_c + 243.5))
    r = 0.622 * e / (p - e)
    tl = 1 / (1 / (Td - 56) + math.log(T / Td) / 800) + 56
    return T * (1000 / p) ** (0.2854 * (1 - 0.28 * r)) * math.exp((3.376 / tl - 0.00254) * r * 1000 * (1 + 0.81 * r))


def bunkers_rm(prof):
    """Bunkers right-mover (m/s) from a .snd-style profile: 0-6 km mean wind + 7.5 m/s right of the shear."""
    z = prof[:, 1] - prof[:, 1][0]
    u, v = prof[:, 4], prof[:, 5]
    zz = np.arange(0, 6001, 250.0)
    ui, vi = np.interp(zz, z, u), np.interp(zz, z, v)
    mu, mv = ui.mean(), vi.mean()
    su = ui[(zz >= 5500)].mean() - ui[zz <= 500].mean()
    sv = vi[(zz >= 5500)].mean() - vi[zz <= 500].mean()
    s = math.hypot(su, sv) or 1.0
    return mu + 7.5 * sv / s, mv - 7.5 * su / s


def ring(la, lo):
    for r in RINGS_KM:
        for k in range(N_AZ):
            az = 2 * math.pi * k / N_AZ
            yield (la + r * math.cos(az) / 111.2, lo + r * math.sin(az) / (111.2 * math.cos(math.radians(la))), r, az)


def write(path, name, c, t, o, prof, pt, src, info, ext=None):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# day: {c['day']}\n# valid: {t:%Y%m%d_%H}00 UTC ({OFFSETS[o]}: offset {o:+d} h from the pre-storm hour)\n")
        f.write(f"# first report: {c.get('first_utc', '')} at {c['lat']}, {c['lon']}\n# point: {pt[0]:.3f}, {pt[1]:.3f} ({info})\n")
        f.write(f"# kind: {c.get('kind', '')}  max_hail_in: {c.get('max_hail_in', '')}  max_gust_mph: {c.get('max_gust_mph', '')}\n")
        if ext:
            f.write("# rapx: " + "; ".join(f"{k}={v}" for k, v in ext.items()) + "\n")
        f.write(f"# source: {src}\nname {name}\nlevels\n")
        for r in prof:
            f.write("{:.3f} {:.2f} {:.3f} {:.3f} {:.3f} {:.3f}\n".format(*r))


def main():
    cases = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    outd = sys.argv[2]
    only = chunk = None
    for a in sys.argv[3:]:
        if a.startswith("--only="):
            only = int(a.split("=", 1)[1])
        if a.startswith("--chunk="):
            k, n = a.split("=", 1)[1].split("/")
            chunk = (int(k), int(n))
    if only:
        cases = cases[:only]
    if chunk:
        cases = cases[chunk[0]::chunk[1]]
    os.makedirs(outd, exist_ok=True)
    tmp = os.path.join(outd, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    log = open(os.path.join(outd, "_log.tsv"), "a", encoding="utf-8")
    ok = bad = 0
    cases.sort(key=lambda c: c["sounding_utc"])
    for c in cases:
        t0 = datetime.strptime(c["sounding_utc"], "%Y%m%d_%H")
        la, lo = float(c["lat"]), float(c["lon"])
        h0 = Hour.get(t0, tmp)
        if not h0.ok:                                   # archive gap: pick the inflow point from a neighbouring hour
            for alt in (t0 - timedelta(hours=1), t0 + timedelta(hours=1)):
                h0 = Hour.get(alt, tmp)
                if h0.ok:
                    log.write(f"{c['day']}\t{t0:%Y%m%d_%H}\tmain hour missing, inflow point from {alt:%H}z\n")
                    break
        if not h0.ok:
            log.write(f"{c['day']}\t{t0:%Y%m%d_%H}\tMISSING main and neighbours\n")
            bad += 3
            continue
        p_rep, _ = h0.profile(la, lo)
        um, vm = bunkers_rm(p_rep)
        sp = math.hypot(um, vm) or 1.0
        best = None
        for pla, plo, r, az in ring(la, lo):
            east, north = math.sin(az), math.cos(az)            # unit vector from the report to the ring point
            if (east * um + north * vm) / sp <= 0:                # keep only points ahead of the storm motion
                continue
            te = h0.theta_e_sfc(pla, plo)
            if best is None or te > best[0]:
                best = (te, pla, plo, r, az)
        te_rep = h0.theta_e_sfc(la, lo)
        te, pla, plo, r, az = best
        info = (f"inflow point {r:.1f} km at {math.degrees(az):.0f} deg from the first report; storm motion "
                f"{(math.degrees(math.atan2(um, vm)) % 360):.0f} deg {sp:.1f} m/s; sfc theta-e {te:.1f} K vs {te_rep:.1f} K at report")
        for o in OFFSETS:
            t = t0 + timedelta(hours=o)
            h = Hour.get(t, tmp)
            if not h.ok:
                log.write(f"{c['day']}\t{t:%Y%m%d_%H}\tMISSING\n")
                bad += 1
                continue
            prof, pt = h.profile(pla, plo)
            name = (c.get('name') or f"{c['day'].replace('-', '')}_{c.get('state', 'xx').lower()}") + f"_{OFFSETS[o]}"
            write(os.path.join(outd, name + ".snd"), name, c, t, o, prof, pt, h.src, info, h.extras(pla, plo))
            log.write(f"{c['day']}\t{t:%Y%m%d_%H}\tOK\t{OFFSETS[o]}\t{len(prof)} levels\t{h.src.split('/')[2]}\t{info}\n")
            ok += 1
        print(f"{c['day']} {c.get('state', '')}: inflow {r:.0f} km @ {math.degrees(az):.0f} deg, "
              f"theta-e {te:.1f} vs {te_rep:.1f} K", flush=True)
        for t in [k for k in Hour.cache if k < t0 - timedelta(hours=1)]:   # cases are time-sorted: free old hours
            del Hour.cache[t]
    print(f"done: {ok} soundings, {bad} failed")


if __name__ == "__main__":
    main()
