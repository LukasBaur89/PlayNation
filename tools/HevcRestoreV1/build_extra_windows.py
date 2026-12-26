# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration Trainingsstufe 2: zusaetzliche unabhaengige LIVE-HDR-Fenster
(andere Zeitbereiche der Clips) mit variierender Ziel-Bitrate (VBR-realistisch 11-18 Mbit/s).
Blind bleibt unveraendert (3 Basisgruppen). Dev-Zusatzfenster bei 14 Mbit/s fuer Vergleichbarkeit."""
import sys, time
from pathlib import Path
sys.path.insert(0, r'C:\Users\Tt89\AppData\Local\Temp\opencode\hevc_v2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd

SRC = bd.SRC_ROOT / 'live_hdr' / 'refs'
SPECS = [
    # base, ref file, base start, offsets (frames), split, kbps per offset
    ('live_hdr_Bonfire',   '4k_ref_Bonfire.mp4',   300, [-48, -24, 24, 48, 72], 'train', [15000, 11000, 18000, 13000, 16000]),
    ('live_hdr_Furniture', '4k_ref_Furniture.mp4', 326, [-48, -24, 24, 48, 72], 'train', [11000, 16000, 13000, 19000, 14000]),
    ('live_hdr_Daylight1', '4k_ref_Daylight1.mp4', 112, [-48, -24, 24, 48, 72], 'train', [15000, 12000, 18000, 13000, 16000]),
    ('live_hdr_CourtYard', '4k_ref_CourtYard.mp4', 496, [-36, 36], 'dev', [14000, 14000]),
    ('live_hdr_Flowers',   '4k_ref_Flowers.mp4',   484, [-36, 36], 'dev', [14000, 14000]),
    ('live_hdr_Chasing4',  '4k_ref_Chasing4.mp4',  357, [-36, 36], 'dev', [14000, 14000]),
]

for base, fn, bstart, offs, split, kbps in SPECS:
    for i, (off, kb) in enumerate(zip(offs, kbps)):
        gid = '%s_w%d' % (base, i + 1)
        bd.TARGET_KBPS = float(kb)
        g = (gid, split, 'mp4', (SRC / fn, bstart + off, ''))
        print('=== building', gid, 'start', bstart + off, 'kbps', kb, flush=True)
        bd.build_one(g)
print('EXTRA_WINDOWS_DONE')
