#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_v5
mkdir -p "$OUT"
"$PY" -u "$HERE/train_v3.py" --init /mnt/e/pxplay/work/hevc_restore_v4/best.pt --out "$OUT" --lr 5e-5 --steps 4000 --seed 20261229 > "$OUT/train_v5.log" 2>&1
echo "TRAIN_V5_RC=$?"
tail -12 "$OUT/train_v5.log"
