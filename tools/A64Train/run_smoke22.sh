#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
REPO=/mnt/e/pxplay/work/pylux-repo
OUT=/mnt/e/pxplay/work/a64_training_smoke
mkdir -p "$OUT"
rm -rf "$OUT/v1_s20261221" "$OUT/v2_s20261221"
for v in V1 V2; do
  lv=$(echo "$v" | tr 'A-Z' 'a-z')
  echo "=== SMOKE $v"
  "$PY" -u "$REPO/tools/A64Train/train_a64_22.py" --variant "$v" --seed 20261221 --outdir "$OUT/${lv}_20261221" --smoke 2>&1 | tail -12
  echo "rc=${PIPESTATUS[0]}"
done
echo SMOKE_DONE
