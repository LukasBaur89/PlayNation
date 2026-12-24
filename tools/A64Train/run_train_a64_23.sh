#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
REPO=/mnt/e/pxplay/work/pylux-repo
OUT=/mnt/e/pxplay/work/a64_training23
LOGS=/mnt/e/pxplay/work/out/a64
mkdir -p "$OUT" "$LOGS"
# optional smoke: first arg "smoke"
if [ "${1:-}" = "smoke" ]; then
  "$PY" -u "$REPO/tools/A64Train/train_a64_23.py" --seed 20261221 --outdir "$OUT/smoke_v2_20261221" --smoke > "$LOGS/train_a64_23_smoke.log" 2>&1
  echo "SMOKE_RC=$?"; tail -6 "$LOGS/train_a64_23_smoke.log"; exit 0
fi
for s in 20261221 20261222 20261223; do
  echo "=== TRAIN23 V2 $s $(date +%H:%M:%S)"
  "$PY" -u "$REPO/tools/A64Train/train_a64_23.py" --seed "$s" --outdir "$OUT/v2_${s}" > "$LOGS/train_a64_23_v2_${s}.log" 2>&1
  rc=$?
  echo "rc=$rc"
  tail -3 "$LOGS/train_a64_23_v2_${s}.log"
  if [ $rc -ne 0 ]; then echo "TRAIN23_FAILED $s"; exit 1; fi
done
echo "TRAIN23_ALL_DONE $(date +%H:%M:%S)"
"$PY" -u "$REPO/tools/A64Train/eval_a64_23_compare.py" --old-dir /mnt/e/pxplay/work/a64_training --new-dir "$OUT" --out "$LOGS/a64_23_dev_comparison.json" --with-blind > "$LOGS/eval_a64_23_compare.log" 2>&1
echo "COMPARE_RC=$?"
tail -12 "$LOGS/eval_a64_23_compare.log"
echo "A64_23_TRAIN_PIPELINE_DONE $(date +%H:%M:%S)"
