import subprocess, sys, json
from pathlib import Path
import numpy as np

FF = r'/mnt/c/Users/Tt89/AppData/Local/ffmpegio/ffmpeg-downloader/ffmpeg/bin/ffmpeg.exe'
FP = r'/mnt/c/Users/Tt89/AppData/Local/ffmpegio/ffmpeg-downloader/ffmpeg/bin/ffprobe.exe'
SRC = Path('/mnt/f/a64data/raw/ugc_hdr')
OUT = Path('/mnt/f/a64data/frames')
MANIFEST_IN = Path('/mnt/e/pxplay/work/out/a64/ugc_frames_meta.json')
# id, native split from Beyond8Bits CSV, our manifest split (clip-level), landscape?
items = [
    ('02c3ffe518d2a7511077ca2c1221b236', 'train', 'train'),
    ('09fbab74b767d864bfe81b03fcc2c5', 'train', 'train'),
    ('0b9d7294500a05f0a5bd79bce9e7ff89', 'train', 'val'),
    ('05e02d3fc5f0ebd75a1afeb7714798ed', 'test', 'test'),
    ('1668ba9cc79d833566b62caa7d9adc0d', 'test', 'test'),
    ('1766ab561a0a41a431fd0b0a37cd1ea4', 'test', 'test'),
    ('1b64f50ca507dd5353775d41e2186482', 'test', 'test'),
]
# fix typo clip id for 09fb... (actual from CSV is 09fbab74b767d864bfcee81b03fcc2c5)
items[1] = ('09fbab74b767d864bfcee81b03fcc2c5', 'train', 'train')
W, H = 1920, 1080
YBYTES = W * H * 2
FRAME_BYTES = W * H * 2 + 2 * (W // 2) * (H // 2) * 2
meta = []
for cid, native_split, split in items:
    src = SRC / (cid + '.mp4')
    if not src.exists():
        print('MISSING', src); continue
    pr = subprocess.run([FP, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames', '-of', 'default=nw=1:nk=1', str(src)], capture_output=True, text=True)
    try:
        nb = int(pr.stdout.strip().splitlines()[0])
    except Exception:
        nb = 120
    stride = max(1, nb // 12)
    win_src = str(src).replace('/mnt/f', 'F:').replace('/', '\\')
    cmd = [FF, '-v', 'error', '-i', win_src, '-vf', f"select='not(mod(n\\,{stride}))'", '-vsync', '0',
           '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1']
    p = subprocess.run(cmd, capture_output=True, timeout=180)
    if p.returncode != 0:
        print('FFERR', cid, p.stderr.decode('utf-8', 'replace')[:300], flush=True)
        continue
    data = p.stdout
    n = len(data) // FRAME_BYTES
    outdir = OUT / cid; outdir.mkdir(parents=True, exist_ok=True)
    files = []
    mn, mx, mean_sum = 65535, 0, 0.0
    for k in range(n):
        fr = data[k * FRAME_BYTES:(k + 1) * FRAME_BYTES]
        y = np.frombuffer(fr[:YBYTES], dtype='<u2').reshape(H, W).copy()
        idx = k * stride
        np.save(outdir / f'f{idx:05d}.npy', y)
        files.append(idx)
        mn = min(mn, int(y.min())); mx = max(mx, int(y.max())); mean_sum += float(y.mean())
    info = {'id': cid, 'src': str(src), 'nb_frames': nb, 'stride': stride, 'frame_indices': files,
            'n_saved': n, 'y_min': mn, 'y_max': mx, 'y_mean': round(mean_sum / max(1, n), 2),
            'csv_split': native_split, 'manifest_split': split, 'width': W, 'height': H}
    meta.append(info)
    print(cid, 'nb', nb, 'stride', stride, 'saved', n, 'y_minmax', mn, mx, 'mean', round(mean_sum / max(1, n), 2), flush=True)
MANIFEST_IN.write_text(json.dumps(meta, indent=1), encoding='utf-8')
print('wrote', MANIFEST_IN)
