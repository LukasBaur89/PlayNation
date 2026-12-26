#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_v5
"$PY" -u "$HERE/convert_v5.py" > "$OUT/convert_v5.log" 2>&1
echo "CONVERT_V5_RC=$?"
tail -12 "$OUT/convert_v5.log"
