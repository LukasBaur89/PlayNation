#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
REPO=/mnt/e/pxplay/work/pylux-repo
OUT=/mnt/e/pxplay/work/a64_training
LOGS=/mnt/e/pxplay/work/out/a64
mkdir -p "$OUT" "$LOGS"
for v in V1 V2; do
  for s in 20261221 20261222 20261223; do
    lv=$(echo "$v" | tr 'A-Z' 'a-z')
    echo "=== TRAIN $v $s $(date +%H:%M:%S)"
    "$PY" -u "$REPO/tools/A64Train/train_a64_22.py" --variant "$v" --seed "$s" --outdir "$OUT/${lv}_${s}" > "$LOGS/train_a64_22_${lv}_${s}.log" 2>&1
    rc=$?
    echo "rc=$rc"
    tail -3 "$LOGS/train_a64_22_${lv}_${s}.log"
    if [ $rc -ne 0 ]; then echo "TRAIN_FAILED $v $s"; exit 1; fi
  done
done
echo "TRAIN_ALL_DONE $(date +%H:%M:%S)"
"$PY" -u "$REPO/tools/A64Train/eval_a64_22_blind.py" --train-dir "$OUT" --out "$LOGS/a64_22_blind_eval.json" > "$LOGS/eval_a64_22_blind.log" 2>&1
echo "BLIND_RC=$?"
tail -8 "$LOGS/eval_a64_22_blind.log"
echo "A64_22_PIPELINE_DONE $(date +%H:%M:%S)"
