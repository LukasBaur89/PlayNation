# -*- coding: utf-8 -*-
"""IQ-014 HevcRestore Trainingsstufe 2: zusaetzliche unabhaengige UGC-HDR-Clips (1080p PQ) als neue Szenen.
7 Landscape-Clips: 5 train, 1 dev, 1 blind (bestehende Splits bleiben fuer Vergleichbarkeit)."""
import sys
from pathlib import Path
sys.path.insert(0, r'C:\Users\Tt89\AppData\Local\Temp\opencode\hevc_v2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd
SRC = bd.SRC_ROOT.parent / 'ugc_hdr' if hasattr(bd, 'SRC_ROOT') else Path(r'F:\a64data\raw\ugc_hdr')
# UGC files liegen unter F:\a64data\raw\ugc_hdr (nicht new_sources)
UGC = Path(r'F:\a64data\raw\ugc_hdr')
SPECS = [
    ('ugc_02c3ffe5', '02c3ffe518d2a7511077ca2c1221b236.mp4', 'train', 40, 14000),
    ('ugc_05e02d3f', '05e02d3fc5f0ebd75a1afeb7714798ed.mp4', 'train', 60, 16000),
    ('ugc_09fbab74', '09fbab74b767d864bfcee81b03fcc2c5.mp4', 'train', 50, 12000),
    ('ugc_0b9d7294', '0b9d7294500a05f0a5bd79bce9e7ff89.mp4', 'train', 100, 15000),
    ('ugc_1668ba9c', '1668ba9cc79d833566b62caa7d9adc0d.mp4', 'train', 70, 18000),
    ('ugc_1766ab56', '1766ab561a.mp4', 'dev', 90, 14000),
    ('ugc_1b64f50c', '1b64f50ca5.mp4', 'blind', 30, 14000),
]
# Dateinamen mit vollem Hash pruefen (Prefix-Mapping)
allf = {p.name[:8]: p.name for p in UGC.glob('*.mp4')}
for gid, fn, split, start, kbps in SPECS:
    real = fn if (UGC / fn).exists() else allf.get(fn[:8])
    if not real:
        print('[skip]', gid, 'file missing'); continue
    bd.TARGET_KBPS = float(kbps)
    print('=== building', gid, real, 'start', start, 'kbps', kbps, flush=True)
    bd.build_one((gid, split, 'mp4', (UGC / real, start, '')))
print('UGC_GROUPS_DONE')
