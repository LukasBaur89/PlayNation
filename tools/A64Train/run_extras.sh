#!/bin/bash
for n in football3 football4 football5 golf2 Light3 Light4 Daylight1 Skyscraper Chasing1 Chasing4; do
  /root/venvs/a64/bin/python -u /mnt/e/pxplay/work/scan_u2.py "$n" 60
done
echo EXTRAS_SCAN_DONE
