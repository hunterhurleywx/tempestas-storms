#!/bin/bash
# Wait until the storm running in the background has drawn its progress sheet for a minute, or has ended.
#   bash scripts/wait_progress.sh <name> <minute>
F="progress/$1/$(printf '%03d' "$2")"
while [ ! -f "$F.txt" ] && [ ! -f storm.rc ] && kill -0 "$(cat storm.pid)" 2>/dev/null; do sleep 5; done
[ -f "$F.txt" ] && cat "$F.txt" || echo "no sheet for minute $2 (the storm has ended)"
exit 0
