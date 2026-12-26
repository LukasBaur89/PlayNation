# -*- coding: utf-8 -*-
"""IQ-014 v4-Daten: weitere UGC-Fenster (Kandidaten abseits der bereits genutzten Starts; 4 pro Clip)."""
import sys
from pathlib import Path
sys.path.insert(0, r'C:\Users\Tt89\AppData\Local\Temp\opencode\hevc_v2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd
UGC = Path(r'F:\a64data\raw\ugc_hdr')
CLIPS = [
    ('ugc_02c3ffe5', '02c3ffe518d2a7511077ca2c1221b236.mp4', 120, 40),
    ('ugc_05e02d3f', '05e02d3fc5f0ebd75a1afeb7714798ed.mp4', 210, 60),
    ('ugc_09fbab74', '09fbab74b767d864bfcee81b03fcc2c5.mp4', 180, 50),
    ('ugc_0b9d7294', '0b9d7294500a05f0a5bd79bce9e7ff89.mp4', 300, 100),
    ('ugc_1668ba9c', '1668ba9cc79d833566b62caa7d9adc0d.mp4', 210, 70),
]
kbs = [12000, 15000, 18000, 16000]
for gid, fn, L, used in CLIPS:
    cand0 = [int(round(i * (L - 12) / 4.0)) for i in range(5)]
    used_starts = [used] + sorted(cand0, key=lambda s: abs(s - used))[1:]
    pool = [s for s in range(0, L - 11, 12) if all(abs(s - u) >= 12 for u in used_starts)]
    # 4 gleichmaessig aus dem Pool
    if len(pool) > 4:
        idx = [int(round(i * (len(pool) - 1) / 3.0)) for i in range(4)]
        sel = [pool[i] for i in sorted(set(idx))]
    else:
        sel = pool
    for k, s in enumerate(sel):
        ngid = '%s_w%d' % (gid, k + 6)
        bd.TARGET_KBPS = float(kbs[k % len(kbs)])
        print('=== building', ngid, 'start', s, 'kbps', bd.TARGET_KBPS, flush=True)
        bd.build_one((ngid, 'train', 'mp4', (UGC / fn, s, '')))
print('UGC_MORE2_DONE')
