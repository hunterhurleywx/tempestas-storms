"""Bake a CM1 storm run into a Tempestas storm pack (.tstorm), the compact format the mod plays back.

    python tools/bake_storm.py <frames_dir_or_r2_prefix> <out.tstorm> --name NAME [--every 1] [--grid-stride 1]
           [--type tornadic] [--fingerprint-from src/main/resources/assets/tempestas/storms/library_index.tsv]

<frames> is either a local folder of trimmed CM1 frames (cm1out_000001.nc ...) or "r2:<prefix>/<storm>"
(needs R2_KEY / R2_SECRET / R2_ENDPOINT / R2_BUCKET in the environment; frames are streamed one at a time).

FORMAT (little-endian), version 1
  "TSTM" | u16 version | u32 headerLen | header (UTF-8 key=value lines, java.util.Properties syntax)
  | index: per frame, per chunk (3-D fields in header order, then one 2-D chunk): u64 offset, u32 length
  | chunks
3-D chunk = deflate( brick bitmask (ceil(nBricks/8) bytes, LSB first) + kept 16^3 bricks (x fastest) ).
    Bricks are numbered x fastest, then y, then z over the field's own grid padded to multiples of 16.
2-D chunk = deflate( each 2-D field as nx*ny bytes, x fastest ), fields in header order.
Winds (u, v, sfc_u, sfc_v) are storm-relative: add motion.u / motion.v for ground-relative wind.
Encodings: log8  v = 0 if q < qmin else round(255 * ln(q/qmin) / ln(qmax/qmin)), clamped to 1..255
           lin8  v = round(127.5 + 127.5 * x / limit), clamped 0..255; empty value 128 (dead-band applied first)
           dbz8  v = 0 if dBZ < 0 else round(dBZ * 3), clamped 1..255   (0.33 dBZ steps up to 85 dBZ)
"""
import argparse
import glob
import io
import os
import struct
import sys
import zlib
import lzma

import numpy as np
from netCDF4 import Dataset

B = 16


def log8(q, qmin, qmax):
    v = np.round(255 * np.log(np.maximum(q, qmin) / qmin) / np.log(qmax / qmin))
    v = np.clip(v, 1, 255).astype(np.uint8)
    v[q < qmin] = 0
    return v


def lin8(x, limit, deadband):
    x = np.where(np.abs(x) < deadband, 0.0, x)
    v = np.clip(np.round(127.5 + 127.5 * x / limit), 0, 255).astype(np.uint8)
    v[x == 0.0] = 128
    return v


def dbz8(d):
    v = np.clip(np.round(d * 3), 1, 255).astype(np.uint8)
    v[d < 0] = 0
    return v


CODEC = "xz"   # chunk codec: "xz" (~20% smaller; mod reads it since 2026-12-17) or "zlib"


def compress(data):
    if CODEC == "xz":
        return lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)
    return zlib.compress(data, 6)


def brick_chunk(v, empty):
    nz, ny, nx = v.shape
    v = np.pad(v, ((0, (-nz) % B), (0, (-ny) % B), (0, (-nx) % B)), constant_values=empty)
    bz, by, bx = v.shape[0] // B, v.shape[1] // B, v.shape[2] // B
    blocks = v.reshape(bz, B, by, B, bx, B).transpose(0, 2, 4, 1, 3, 5).reshape(bz * by * bx, B, B, B)
    keep = ~(blocks == empty).reshape(len(blocks), -1).all(axis=1)
    mask = np.packbits(keep, bitorder="little").tobytes()
    return compress(mask + blocks[keep].tobytes()), int(keep.sum()), len(keep)


def pool_ceil(a, s):
    """Average-pool a 3-D field by s in every axis to ceil(n/s) cells (edge-padded), the grid the reader expects."""
    pads = [(0, (-d) % s) for d in a.shape]
    a = np.pad(a, pads, mode="edge")
    z, y, x = (d // s for d in a.shape)
    return a.reshape(z, s, y, s, x, s).mean(axis=(1, 3, 5))


def downsample(a, s):
    """Average-pool by s in x and y (and z for 3-D) so a 500 m run can feed a 1 km 'standard' pack."""
    if s == 1:
        return a
    if a.ndim == 3:
        nz, ny, nx = (d - d % s for d in a.shape)
        a = a[:nz, :ny, :nx]
        return a.reshape(nz // s, s, ny // s, s, nx // s, s).mean(axis=(1, 3, 5))
    ny, nx = (d - d % s for d in a.shape)
    a = a[:ny, :nx]
    return a.reshape(ny // s, s, nx // s, s).mean(axis=(1, 3))


class Regrid:
    """Linear interpolation of a stretched CM1 grid onto a uniform one (the pack format assumes even spacing).

    Separable: each axis gets an index pair and a weight once; every field then costs two gathers per axis.
    Horizontal: uniform `dx` over a centred crop `xlen` (km-scale stretched edges are dropped or coarsely sampled);
    vertical: uniform `dz` from the first level up to `ztop`. Source coordinates in metres.
    """

    def __init__(self, xh, yh, zh, dx, dz, xlen, ztop):
        def axis(src, start, n, step):
            tgt = start + step * (np.arange(n) + 0.5)
            j = np.clip(np.searchsorted(src, tgt) - 1, 0, len(src) - 2)
            w = np.clip((tgt - src[j]) / (src[j + 1] - src[j]), 0.0, 1.0).astype(np.float32)
            return j, w
        cx, cy = 0.5 * (xh[0] + xh[-1]), 0.5 * (yh[0] + yh[-1])
        xlen = min(xlen, xh[-1] - xh[0], yh[-1] - yh[0])
        self.nx = self.ny = int(xlen // dx)
        self.nz = int((min(ztop, zh[-1]) - 0.0) // dz)
        self.ix = axis(xh, cx - 0.5 * self.nx * dx, self.nx, dx)
        self.iy = axis(yh, cy - 0.5 * self.ny * dx, self.ny, dx)
        self.iz = axis(zh, 0.0, self.nz, dz)
        self.dx, self.dz = dx, dz

    @staticmethod
    def _lerp(a, j, w, ax):
        a0, a1 = np.take(a, j, axis=ax), np.take(a, j + 1, axis=ax)
        shape = [1] * a.ndim; shape[ax] = len(w)
        w = w.reshape(shape)
        return a0 * (1 - w) + a1 * w

    def __call__(self, a):
        if a.ndim == 3:
            a = self._lerp(a, *self.iz, 0)
        a = self._lerp(a, *self.iy, a.ndim - 2)
        return self._lerp(a, *self.ix, a.ndim - 1).astype(np.float32)


FIELDS3D = [  # name, builder(nc)->array, encoding, params, resolution stride (1 = full, 2 = half)
    # cloud = droplets + cloud ice only. Snow is falling precipitation (mm-sized flakes, ~20x less light blocked per
    # kg than cloud ice): kept separate so the renderer can draw it as see-through fall streaks, not solid cloud
    ("cloud", lambda g: g("qc") + g("qi"), "log8", {"qmin": 5e-6, "qmax": 2e-2}, 1),
    # snow, hail: half resolution (2026-12-17 shrink test: no visible change; they shade, the cloud field shapes)
    ("snow", lambda g: g("qs"), "log8", {"qmin": 5e-6, "qmax": 2e-2}, 2),
    ("rain", lambda g: g("qr"), "log8", {"qmin": 1e-5, "qmax": 2e-2}, 1),
    ("hail", lambda g: g("qg"), "log8", {"qmin": 2e-5, "qmax": 2e-2}, 2),
    ("w", lambda g: g("winterp"), "lin8", {"limit": 60.0, "deadband": 1.0}, 2),
    ("zvort", lambda g: g("zvort"), "lin8", {"limit": 0.05, "deadband": 0.004}, 2),
    # storm-relative winds (add motion.u/v for ground-relative) and temperature perturbation:
    # radar velocity, RFD / outflow winds, cold pools and gust fronts
    # quarter resolution (2 km at hd): smooth fields, gameplay winds/cold pools; the full-res surface layer is in 2-D
    ("u", lambda g: g("uinterp"), "lin8", {"limit": 60.0, "deadband": 0.25}, 4),
    ("v", lambda g: g("vinterp"), "lin8", {"limit": 60.0, "deadband": 0.25}, 4),
    ("thpert", lambda g: g("thpert"), "lin8", {"limit": 15.0, "deadband": 0.1}, 4),
    # 3-D radar reflectivity (CM1's own): echo tops, radar elevation scans, hail cores aloft
    ("dbz", lambda g: g("dbz"), "dbz8", {}, 2),
]
FIELDS2D = [  # name, variable, encoding, params
    ("cref", "cref", "dbz8", {}),
    ("uh", "uh", "lin8", {"limit": 2000.0, "deadband": 25.0}),
    ("rainrate", "prate", "log8", {"qmin": 1e-5, "qmax": 0.05}),
    # lowest model level at full resolution: surface winds (storm-relative) and cold pool
    ("sfc_u", ("uinterp", 0), "lin8", {"limit": 60.0, "deadband": 0.25}),
    ("sfc_v", ("vinterp", 0), "lin8", {"limit": 60.0, "deadband": 0.25}),
    ("sfc_thpert", ("thpert", 0), "lin8", {"limit": 15.0, "deadband": 0.1}),
]
# added only when the run wrote them (template supercell_nudge_tall_qv, 2026-12-19): surface moisture and the
# surface parcel's LCL, for physics-driven inflow-tail types (the cool forward-flank air's condensation height)
OPTIONAL2D = [
    ("sfc_qv", ("qv", 0), "log8", {"qmin": 1e-3, "qmax": 3e-2}),
    ("lcl", "lcl", "lin8", {"limit": 5000.0, "deadband": 0.0}),
]


def encode(arr, enc, p):
    if enc == "log8":
        return log8(arr, p["qmin"], p["qmax"])
    if enc == "lin8":
        return lin8(arr, p["limit"], p["deadband"])
    return dbz8(arr)


class Frames:
    def __init__(self, src):
        self.r2 = src.startswith("r2:")
        if self.r2:
            import boto3
            self.s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                                   aws_access_key_id=os.environ["R2_KEY"], aws_secret_access_key=os.environ["R2_SECRET"])
            self.bucket = os.environ["R2_BUCKET"]
            self.prefix = src[3:].rstrip("/") + "/nc/"
            keys, token = [], None
            while True:
                kw = {"Bucket": self.bucket, "Prefix": self.prefix}
                if token:
                    kw["ContinuationToken"] = token
                resp = self.s3.list_objects_v2(**kw)
                keys += [o["Key"] for o in resp.get("Contents", []) if o["Key"].endswith(".nc")]
                if not resp.get("IsTruncated"):
                    break
                token = resp["NextContinuationToken"]
            self.items = sorted(keys)
        else:
            self.items = sorted(glob.glob(os.path.join(src, "cm1out_0*.nc")))

    def open(self, item):
        if self.r2:
            buf = io.BytesIO()
            self.s3.download_fileobj(self.bucket, item, buf)
            return Dataset("inmem.nc", memory=buf.getvalue())
        return Dataset(item)


def fingerprint_line(index_path, name):
    if not index_path or not os.path.exists(index_path):
        return None, None
    lines = [l.rstrip("\n").split("\t") for l in open(index_path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    header, rows = lines[0], lines[1:]
    # strip the run-variant suffix (resolution / domain tests) to find the storm's environment row
    base = name.rsplit("_", 1)[0] if name.endswith(("_n", "_hr", "_750", "_tall", "_s200", "_s100")) else name
    for r in rows:
        if r[0] == base:
            return header[2:], r
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--name", required=True)
    ap.add_argument("--type", default="")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth minute")
    ap.add_argument("--grid-stride", type=int, default=1, help="average-pool the grid by this factor")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--codec", default="xz", choices=["xz", "zlib"], help="chunk compression")
    ap.add_argument("--regrid", default="auto", help="stretched-grid runs: DX,DZ,XLEN,ZTOP in metres, e.g. 250,150,50000,20000 "
                    "(uniform DX over a centred XLEN crop, uniform DZ up to ZTOP); 'auto' = on if the grid is stretched")
    ap.add_argument("--fingerprint-from", default="src/main/resources/assets/tempestas/storms/library_index.tsv")
    a = ap.parse_args()
    global CODEC
    CODEC = a.codec

    fr = Frames(a.src)
    items = fr.items[::a.every]
    if a.max_frames:
        items = items[:a.max_frames]
    if not items:
        sys.exit("no frames found")

    s = a.grid_stride
    rg = None
    with fr.open(items[0]) as nc:
        xh, zh = np.asarray(nc["xh"][:]), np.asarray(nc["zh"][:])
        yh = np.asarray(nc["yh"][:])
        nx0, ny0, nz0 = len(xh), len(yh), len(zh)
        dx = float(xh[1] - xh[0]) * 1000 * s
        dz = float(zh[1] - zh[0]) * 1000 * s
        umove = float(nc["umove"][0]) if "umove" in nc.variables else 0.0
        vmove = float(nc["vmove"][0]) if "vmove" in nc.variables else 0.0
        f2 = FIELDS2D + [o for o in OPTIONAL2D if (o[1][0] if isinstance(o[1], tuple) else o[1]) in nc.variables]
    stretched = np.ptp(np.diff(xh)) > 1e-3 or np.ptp(np.diff(zh)) > 1e-3
    if a.regrid == "auto" and stretched:
        # hd: 250 m / 150 m over the central 50 km; the std pack (--grid-stride 2) gets 500 m / 300 m instead
        a.regrid = f"{250 * s},{150 * s},50000,20000"
        s = 1
    if a.regrid and a.regrid != "auto":
        if s != 1:
            sys.exit("--regrid and --grid-stride cannot be combined")
        rdx, rdz, rlen, rtop = (float(v) for v in a.regrid.split(","))
        rg = Regrid(xh * 1000, yh * 1000, zh * 1000, rdx, rdz, rlen, rtop)
        nx, ny, nz, dx, dz = rg.nx, rg.ny, rg.nz, rdx, rdz
        print(f"regrid: {nx0}x{ny0}x{nz0} stretched -> {nx}x{ny}x{nz} uniform @ {dx:.0f} m / {dz:.0f} m")
    elif stretched:
        sys.exit("stretched grid: pass --regrid DX,DZ,XLEN,ZTOP (or auto)")
    else:
        nx, ny, nz = nx0 // s, ny0 // s, nz0 // s

    hdr = {"format": "tstorm", "version": "1", "name": a.name, "type": a.type, "source": a.src,
           "grid.nx": nx, "grid.ny": ny, "grid.nz": nz, "grid.dx_m": f"{dx:.1f}", "grid.dz_m": f"{dz:.1f}",
           "grid.z0_m": f"{dz / 2:.1f}", "motion.u": f"{umove:.3f}", "motion.v": f"{vmove:.3f}",
           "brick": B, "frames.count": len(items), "fields3d.count": len(FIELDS3D), "fields2d.count": len(f2)}
    hdr["chunk.codec"] = CODEC
    for i, (n, _, enc, p, st) in enumerate(FIELDS3D):
        hdr[f"f3.{i}.name"] = n; hdr[f"f3.{i}.encoding"] = enc; hdr[f"f3.{i}.stride"] = st
        hdr[f"f3.{i}.empty"] = 128 if enc == "lin8" else 0
        for k, v in p.items():
            hdr[f"f3.{i}.{k}"] = v
    for i, (n, _, enc, p) in enumerate(f2):
        hdr[f"f2.{i}.name"] = n; hdr[f"f2.{i}.encoding"] = enc
        for k, v in p.items():
            hdr[f"f2.{i}.{k}"] = v
    cols, row = fingerprint_line(a.fingerprint_from, a.name)
    if row:
        for c, v in zip(cols, row[2:]):
            hdr[f"env.{c}"] = v
        hdr["type"] = a.type or row[1]

    nchunks = len(FIELDS3D) + 1
    minutes = []
    with open(a.out, "wb") as f:
        # header gets rewritten at the end (frame minutes); reserve generous space
        def header_bytes():
            h = dict(hdr); h["frames.minutes"] = ",".join(str(m) for m in minutes)
            return "".join(f"{k}={v}\n" for k, v in h.items()).encode("utf-8")
        reserve = len(header_bytes()) + 8 * len(items) + 1024
        f.write(b"TSTM" + struct.pack("<HI", 1, reserve) + b"\0" * reserve)
        index_pos = f.tell()
        f.write(b"\0" * (12 * nchunks * len(items)))
        index = []
        kept_total = bricks_total = 0
        for k, item in enumerate(items):
            with fr.open(item) as nc:
                minutes.append(int(round(float(nc["time"][0]) / 60)))
                g = (lambda n: rg(np.asarray(nc[n][0], np.float32))) if rg else (lambda n: np.asarray(nc[n][0], np.float32))
                for (n, build, enc, p, st) in FIELDS3D:
                    arr = downsample(build(g), s)
                    if st > 1:
                        arr = pool_ceil(arr, st)
                    chunk, kept, tot = brick_chunk(encode(arr, enc, p), 128 if enc == "lin8" else 0)
                    kept_total += kept; bricks_total += tot
                    index.append((f.tell(), len(chunk))); f.write(chunk)
                def plane(var):
                    return g(var[0])[var[1]] if isinstance(var, tuple) else g(var)
                # (with --regrid, 2-D planes are taken from the already-regridded 3-D field, or regridded here)
                def plane2(var):
                    if isinstance(var, tuple):
                        return g(var[0])[var[1]]
                    v = np.asarray(nc[var][0], np.float32)
                    return rg(v) if rg else v
                planes = [encode(downsample(plane2(var), s), enc, p).tobytes() for (_, var, enc, p) in f2]
                chunk = compress(b"".join(planes))
                index.append((f.tell(), len(chunk))); f.write(chunk)
            if k % 10 == 0 or k == len(items) - 1:
                print(f"  frame {k + 1}/{len(items)} (t={minutes[-1]} min)  {f.tell() / 1e6:.1f} MB", flush=True)
        f.seek(index_pos)
        for off, ln in index:
            f.write(struct.pack("<QI", off, ln))
        hb = header_bytes()
        assert len(hb) <= reserve, "header reserve too small"
        f.seek(4 + 6)
        f.write(hb + b"\0" * (reserve - len(hb)))
        size = f.seek(0, 2)
    print(f"wrote {a.out}: {len(items)} frames, {nx}x{ny}x{nz} @ {dx:.0f} m, {size / 1e6:.1f} MB "
          f"({kept_total}/{bricks_total} 3-D bricks kept)")


if __name__ == "__main__":
    main()
