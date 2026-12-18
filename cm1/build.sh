#!/bin/bash
# Build CM1 (NCAR, MIT license) with gfortran + OpenMP + netCDF output.
# Pinned to the commit Tempestas was validated with. Output: build/ (cm1.exe + runtime data files).
set -euo pipefail
CM1_COMMIT=38ea3449b33e9e8547419ef6959f2df8d1a75c63
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-build}"

rm -rf cm1-src && mkdir cm1-src && cd cm1-src
git init -q && git remote add origin https://github.com/NCAR/CM1.git
git fetch -q --depth 1 origin "$CM1_COMMIT" && git checkout -q FETCH_HEAD
# Tempestas source patches (cm1/patches/NN-*.patch, see cm1/patches/README.md), applied in name
# order. Any patch that does not apply cleanly stops the build.
shopt -s nullglob
for p in "$HERE"/patches/[0-9]*.patch; do
  if git apply --check "$p" && git apply "$p"; then
    echo "applied CM1 patch $(basename "$p")"
  else
    echo "ERROR: CM1 patch $(basename "$p") does not apply to $CM1_COMMIT" >&2
    exit 1
  fi
done
shopt -u nullglob
# Same Makefile tweaks as the local build: netCDF paths from nf-config, libraries after objects,
# and -DOPENMP passed to the preprocessor.
cp "$HERE/Makefile.patched" src/Makefile
# MAKE_JOBS limits parallel compile jobs (default: all cores).
(cd src && make -j"${MAKE_JOBS:-$(nproc)}" FC=gfortran USE_OPENMP=true USE_NETCDF=true > build.log 2>&1) \
  || { tail -40 src/build.log; exit 1; }
cd ..
mkdir -p "$OUT"
cp cm1-src/run/cm1.exe cm1-src/run/LANDUSE.TBL "$OUT"/
cp -r cm1-src/run/RRTMG_LW_DATA cm1-src/run/RRTMG_SW_DATA "$OUT"/ 2>/dev/null || true
echo "built $(ls -la "$OUT"/cm1.exe)"
