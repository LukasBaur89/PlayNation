#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_v4
mkdir -p "$OUT"
"$PY" -u "$HERE/train_v3.py" --init /mnt/e/pxplay/work/hevc_restore_v3/best.pt --out "$OUT" --lr 1e-4 --steps 6000 --seed 20261228 > "$OUT/train_v4.log" 2>&1
echo "TRAIN_V4_RC=$?"
tail -12 "$OUT/train_v4.log"
