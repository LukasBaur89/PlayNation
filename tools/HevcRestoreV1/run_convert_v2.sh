#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_v2
"$PY" -u "$HERE/convert_v2.py" > "$OUT/convert_v2.log" 2>&1
echo "CONVERT_V2_RC=$?"
tail -12 "$OUT/convert_v2.log"
