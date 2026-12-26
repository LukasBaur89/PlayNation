#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_v3
mkdir -p "$OUT"
"$PY" -u "$HERE/train_v3.py" --out "$OUT" > "$OUT/train_v3.log" 2>&1
echo "TRAIN_V3_RC=$?"
tail -12 "$OUT/train_v3.log"
