import json, subprocess, sys
from pathlib import Path
import numpy as np
FF = '/usr/bin/ffmpeg'
D = Path('/mnt/f/a64data/iq005_input/screen_recordings')
OUT = Path('/mnt/f/a64data/iq005_recordit')
files = ['scene1_night_recordit.mp4', 'scene2_day_waterfront_recordit.mp4', 'scene3_city_street_recordit.mp4']
res = {}
for fn in files:
    p = D / fn
    w, h = 128, 96
    raw = subprocess.run([FF, '-v', 'error', '-i', str(p), '-vf', 'fps=4,scale=%d:%d:flags=area,format=rgb24' % (w, h), '-f', 'rawvideo', '-'], capture_output=True).stdout
    n = len(raw) // (w * h * 3)
    a = np.frombuffer(raw[:n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3).astype(np.float32)
    mean_img = a.mean(axis=0)
    rows = mean_img.mean(axis=(1, 2)); nz = np.where(rows > 2.0)[0]
    y0 = int(nz.min()) if len(nz) else 0; y1 = int(nz.max()) + 1 if len(nz) else h
    act = a[:, y0:y1]
    luma = 0.2126 * act[..., 0] + 0.7152 * act[..., 1] + 0.0722 * act[..., 2]
    diffs = np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2))
    res[fn] = {'file': str(p), 'thumb_size': [w, h], 'samples': int(n), 'active_rows_frac': [y0 / h, y1 / h], 'active_bbox_1to1_approx': [0, int(round(y0 / h * 960)), 1280, int(round((y1 - y0) / h * 960))],
               'mean_rgb_0_255': [float(act[..., i].mean()) for i in range(3)], 'mean_luma_0_255': float(luma.mean()),
               'luma_p5_p50_p95_p99': [float(np.percentile(luma, q)) for q in (5, 50, 95, 99)],
               'frame_diff_mean_abs_luma': float(diffs.mean()) if len(diffs) else None,
               'color_note': 'SDR BT.709/sRGB 8-bit screen recording of the iPad Remote Play display; brightness/gamma are display-capture artifacts (per user: video looks brighter than real stream) - not usable for HDR/nits/color calibration.'}
    print(fn, res[fn]['mean_luma_0_255'], res[fn]['active_rows_frac'], res[fn]['luma_p5_p50_p95_p99'], flush=True)
(OUT / 'recordit_analysis.json').write_text(json.dumps(res, indent=1))
print('RECORDIT_ANALYZE_DONE')
