# -*- coding: utf-8 -*-
"""IQ-014 v5-Daten: Netflix Cosmos Laundromat EXR (P3/PQ, 2.39:1) als neue Szene mit Letterbox
(1920x804 in 1920x1080 schwarz, 12 Frames) + 2 weitere UGC-Fenster (w10) fuer kontrastreiche Vielfalt."""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, r'C:\Users\Tt89\AppData\Local\Temp\opencode\hevc_v2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd

FF = bd.FF
SRC = Path(r'F:\a64data\raw\new_sources\netflix_cosmos_exr')
ROOT = Path(r'E:\pxplay\work\hevc_restore_data\groups')
TMP = Path(r'E:\pxplay\work\hevc_restore_data\_tmp2')
TMP.mkdir(parents=True, exist_ok=True)
N = 12; W, H = 1920, 1080

def run(cmd, timeout=900):
    r = subprocess_run(cmd, timeout)
    if r.returncode != 0: raise RuntimeError((r.stderr or '')[-500:])
    return r
import subprocess
def subprocess_run(cmd, timeout=900):
    return subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=timeout)

def build_cosmos():
    dest = ROOT / 'netflix_cosmos'
    if (dest / 'meta.json').exists() and len(list(dest.glob('target_*.npy'))) == N:
        print('[skip] cosmos exists'); return
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob('*.exr'))[:N]
    lst = TMP / 'cosmos_list.txt'
    with open(lst, 'w', encoding='utf-8') as fh:
        for f in files: fh.write("file '%s'\nduration 0.0333333\n" % str(f).replace('\\', '/'))
    src10 = TMP / 'cosmos_src10.yuv'
    # Letterbox: 2.39:1 (2048x858) -> 1920x804 Mitte in 1920x1080
    run([FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
         '-frames:v', '12', '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'rgb',
         '-vf', 'scale=1920:804:flags=lanczos:in_range=full:out_range=limited:out_color_matrix=bt2020,pad=1920:1080:0:138:black,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited',
         '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(src10)], 1800)
    fsz = N * W * H * 3
    assert src10.stat().st_size == fsz, (src10.stat().st_size, fsz)
    t0 = time.time()
    bd.TMP = TMP
    bd.TARGET_KBPS = 14000.0
    target_bytes = int(14000.0 * 1000 * N / 30 / 8)
    hevc, crf, szb = bd.encode_hevc_crf_search(src10, target_bytes)
    dec = bd.decode_hevc(hevc)
    ty = bd.read_planes(src10); dy = bd.read_planes(dec)
    mae = 0.0
    for i in range(N):
        inp = bd.yprime_from_code(dy[i]); tgt = bd.yprime_from_code(ty[i])
        np.save(dest / ('input_%03d.npy' % i), inp); np.save(dest / ('target_%03d.npy' % i), tgt)
        mae += float(np.abs(inp.astype(np.float32) - tgt.astype(np.float32)).mean())
    meta = {'group': 'netflix_cosmos', 'split': 'train', 'frames': N, 'crf': crf, 'bytes': szb,
            'kbps': round(szb * 8 * 30 / N / 1000, 1), 'target_kbps': 14000.0,
            'input_mae_vs_target_mean': mae / N, 'letterbox': '1920x804 in 1920x1080', 'duration_s': round(time.time() - t0, 1)}
    (dest / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print('[ok] netflix_cosmos crf=%.2f kbps=%.0f mae=%.5f' % (crf, meta['kbps'], mae / N), flush=True)

def build_ugc_one(gid, fn, start, kbps):
    bd.TARGET_KBPS = float(kbps)
    g = (gid, 'train', 'mp4', (Path(r'F:\a64data\raw\ugc_hdr') / fn, start, ''))
    bd.build_one(g)

if __name__ == '__main__':
    build_cosmos()
    # 2 weitere bisher unbenutzte UGC-Fenster (sehr kontrastreiche Clips)
    build_ugc_one('ugc_0b9d7294_w10', '0b9d7294500a05f0a5bd79bce9e7ff89.mp4', 12, 14000)
    build_ugc_one('ugc_1668ba9c_w10', '1668ba9cc79d833566b62caa7d9adc0d.mp4', 12, 15000)
    print('V5_DATA_DONE')
