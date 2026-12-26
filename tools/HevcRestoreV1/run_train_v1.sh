#!/bin/bash
set -u
PY=/root/venvs/a64/bin/python
HERE=/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1
OUT=/mnt/e/pxplay/work/hevc_restore_out
mkdir -p "$OUT"
if [ "${1:-}" = "probe" ]; then
  "$PY" -c "import torch, coremltools; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'coremltools', coremltools.__version__)"
  exit 0
fi
"$PY" -u "$HERE/train_v1.py" --out "$OUT" > "$OUT/train_v1.log" 2>&1
echo "TRAIN_RC=$?"
tail -25 "$OUT/train_v1.log"
