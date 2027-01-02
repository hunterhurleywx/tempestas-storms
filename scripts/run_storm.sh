#!/bin/bash
# Run one CM1 storm, verify a storm actually formed, render a preview and trim the output.
# On the way: a progress sheet every 15 or 30 minutes (PROGRESS="15 30 ..."), and a storm can be called off alone:
# a file stop/<name> on the branch "stop" ends it (exit 4).
#   bash scripts/run_storm.sh "<name> <umove> <vmove> <nx> <ny> <template> <irandp>" <cm1-build-dir> <out-dir>
# Fails (exit 3) early if no storm has formed 30 simulated minutes in (max w < 10 m/s).
set -uo pipefail
read -r NAME UM VM NX NY TPL RP <<< "$1"
BUILD="$(realpath "$2")"; OUT="$(realpath -m "$3")"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$PWD/run_$NAME"
CHECK_MIN=30           # simulated minutes until the check; lines (templates line_*, qlcs_*) organise slower
case "$TPL" in line_*|qlcs_*) CHECK_MIN=60;; esac
TAP=$(awk -F= '/^ *tapfrq *=/{gsub(/[ ,]/,"",$2); print $2}' "$REPO/cm1/templates/$TPL.namelist")
CHECK_FILE=$(python3 -c "print(int($CHECK_MIN*60/float('${TAP:-60}'))+1)")   # file 1 = t = 0; one file per minute: 31 = 30 min
MIN_W=10               # m/s

rm -rf "$RUN" && mkdir -p "$RUN" "$OUT/$NAME/nc"
cp -r "$BUILD"/. "$RUN"/
cp "$REPO/cases/$NAME.input_sounding" "$RUN/input_sounding"
sed -e 's/^\( *isnd *= *\)[0-9]*/\17/' \
    -e "s/^\( *umove *= *\)[-0-9.]*/\1$UM/" -e "s/^\( *vmove *= *\)[-0-9.]*/\1$VM/" \
    -e "s/^\( *nx *= *\)[0-9]*/\1$NX/" -e "s/^\( *ny *= *\)[0-9]*/\1$NY/" \
    -e "s/^\( *irandp *= *\)[0-9]*/\1$RP/" \
    "$REPO/cm1/templates/$TPL.namelist" > "$RUN/namelist.input"

case "$TPL" in
  line_*) KEEP="time,xh,yh,zh,xf,yf,zf,umove,vmove,thpert,qc,qr,qi,qs,qg,dbz,uinterp,vinterp,winterp,cref,rain,prate,sws,svs,sps";;   # tests: the lean set
  qlcs_*) KEEP="time,xh,yh,zh,xf,yf,zf,umove,vmove,thpert,qv,lcl,qc,qr,qi,qs,qg,dbz,uinterp,vinterp,winterp,zvort,cref,uh,rain,prate,cpc,cph,sws,svs,sps,srs,sgs,sus,shs";;   # (a big domain: without the number concentrations, which the bake does not use)
  *) KEEP="time,xh,yh,zh,xf,yf,zf,umove,vmove,thpert,qv,lcl,qc,qr,qi,qs,qg,nci,ncs,ncr,ncg,dbz,uinterp,vinterp,winterp,zvort,cref,uh,rain,prate,cpc,cph,sws,svs,sps,srs,sgs,sus,shs";;
esac
NCDIR="$OUT/$NAME/nc"
trim() {  # trim one raw frame into $NCDIR (keep game fields, deflate 5 + shuffle), then delete the raw file
  local f=$1 vars
  vars=$(ncdump -h "$f" | awk -v keep=",$KEEP," '/^\t[a-z].*\(/{split($2,a,"("); if (index(keep, ","a[1]",")) print a[1]}' | paste -sd, -)
  nccopy -d5 -s -V "$vars" "$f" "$NCDIR/$f" && rm -f "$f"
}
trim_complete() {  # every frame except the newest one, which CM1 may still be writing
  local files; files=$(ls cm1out_0*.nc 2>/dev/null | sort | head -n -1)
  for f in $files; do trim "$f"; done
}
frame_path() {  # a frame, raw or already trimmed
  [ -f "$1" ] && echo "$1" || echo "$NCDIR/$1"
}

cd "$RUN"
export OMP_NUM_THREADS=$(nproc) OMP_STACKSIZE=512M
ulimit -s unlimited
START=$(date +%s)
./cm1.exe > cm1out.log 2>&1 &
PID=$!
checked=0
while kill -0 $PID 2>/dev/null; do
  sleep 20
  trim_complete
  N_DONE=$(ls "$NCDIR"/cm1out_0*.nc 2>/dev/null | wc -l)          # file 1 = minute 0
  for m in ${PROGRESS:-}; do
    P="$REPO/progress/$NAME/$(printf '%03d' "$m")"
    if [ "${TAP%.*}" = 60 ] && [ "$N_DONE" -gt "$m" ] && [ ! -f "$P.txt" ]; then
      python3 "$REPO/scripts/progress.py" "$NCDIR" "$P" "$NAME" "$m" || { mkdir -p "$(dirname "$P")"; echo "progress sheet failed" > "$P.txt"; }
    fi
  done
  if [ -n "${GH_TOKEN:-}" ] && [ $(( $(date +%s) - ${ASKED:-0} )) -ge 60 ]; then
    ASKED=$(date +%s)
    if curl -sf -m 10 -o /dev/null -H "Authorization: Bearer $GH_TOKEN" "https://api.github.com/repos/$GITHUB_REPOSITORY/contents/stop/$NAME?ref=stop"; then
      echo "CALLED OFF at about minute $((N_DONE - 1))"; kill $PID; wait $PID
      echo "called_off minute=$((N_DONE - 1))" > "$OUT/$NAME/FAILED"; cp cm1out.log "$OUT/$NAME/"; exit 4
    fi
  fi
  if [ $checked = 0 ] && [ -f "$(frame_path "$(printf 'cm1out_%06d.nc' $((CHECK_FILE + 1)))")" ]; then
    checked=1
    W=$(python3 -c "
from netCDF4 import Dataset; import numpy as np
with Dataset('$(frame_path "$(printf 'cm1out_%06d.nc' $((CHECK_FILE)))")') as nc: print(round(float(np.max(nc['winterp'][0])),1))")
    echo "sanity check at $CHECK_MIN min: max w = $W m/s"
    if python3 -c "import sys; sys.exit(0 if $W >= $MIN_W else 1)"; then :; else
      echo "NO STORM: max w $W < $MIN_W m/s at $CHECK_MIN min, stopping"; kill $PID; wait $PID
      echo "no_storm w30=$W" > "$OUT/$NAME/FAILED"; cp cm1out.log "$OUT/$NAME/"; exit 3
    fi
  fi
done
wait $PID; RC=$?
WALL=$(( $(date +%s) - START ))
for f in cm1out_0*.nc; do [ -f "$f" ] && trim "$f"; done   # the last frame(s)
FRAMES=$(ls "$NCDIR"/cm1out_0*.nc 2>/dev/null | wc -l)
echo "cm1 rc=$RC frames=$FRAMES wall=${WALL}s cores=$(nproc)"
# expected frames from the template's timax / tapfrq (one per minute for the 3 h runs: 181); allow a few missing
TIMAX=$(awk -F= '/^ *timax *=/{gsub(/[ ,]/,"",$2); print $2}' namelist.input); TAPFRQ=$(awk -F= '/^ *tapfrq *=/{gsub(/[ ,]/,"",$2); print $2}' namelist.input)
MINFR=$(python3 -c "print(int(float('${TIMAX:-10800}')/float('${TAPFRQ:-60}')*0.83))")
[ $RC -eq 0 ] && [ "$FRAMES" -ge "$MINFR" ] || { tail -30 cm1out.log; echo "cm1 rc=$RC frames=$FRAMES" > "$OUT/$NAME/FAILED"; cp cm1out.log "$OUT/$NAME/"; exit 2; }

# preview (GIF, key frames, per-minute stats)
# preview from the trimmed frames (they keep every field the preview needs)
python3 "$REPO/scripts/cm1_preview.py" "$NCDIR" "$OUT/$NAME/$NAME" "$NAME" 3 || echo "preview failed"
cp namelist.input input_sounding cm1out.log "$OUT/$NAME/"
cat > "$OUT/$NAME/meta.txt" <<EOF
name=$NAME umove=$UM vmove=$VM nx=$NX ny=$NY template=$TPL irandp=$RP
frames=$FRAMES wall_seconds=$WALL cores=$(nproc) cm1_commit=38ea3449b33e9e8547419ef6959f2df8d1a75c63
EOF
du -sh "$OUT/$NAME"
