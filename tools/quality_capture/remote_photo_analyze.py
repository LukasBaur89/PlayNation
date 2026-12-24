import json, numpy as np
from pathlib import Path
from PIL import Image
D = Path('/mnt/f/a64data/iq005_photo_mode')
W, H = 2732, 1537
m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0
c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0
def pq_oetf(lin1000):
    L = np.clip(lin1000 / 10.0, 0, 1); p = np.power(L, m1)
    return np.power((c1 + c2 * p) / (1 + c3 * p), m2)
def pq_eotf(pq):
    p = np.clip(pq, 0, 1); pp = np.power(p, 1.0 / m2)
    return np.power(np.maximum(pp - c1, 0) / np.maximum(c2 - c3 * pp, 1e-12), 1.0 / m1) * 10.0  # 1000-nit units
res = {'files': {}}
# final16 linear
a = np.fromfile(D / 'final16.raw', dtype='<f2', count=W * H * 4).reshape(H, W, 4)[..., :3].astype(np.float32)
wl = np.array([0.2627, 0.6780, 0.0593], np.float32)
lin_y = a @ wl  # 1000-nit units -> nits = *1000
nits = lin_y * 1000.0
res['final16'] = {'shape': [H, W, 3], 'nan': int(np.isnan(a).sum()), 'min': float(a.min()), 'max': float(a.max()), 'rgb_mean_1000nit': [float(a[..., i].mean()) for i in range(3)],
                  'luma_nits_mean': float(nits.mean()), 'luma_nits_p5_p50_p95_p99_p999_max': [float(np.percentile(nits[::4, ::4], q)) for q in (5, 50, 95, 99, 99.9)] + [float(nits.max())],
                  'frac_gt_203nits': float((nits > 203).mean()), 'frac_gt_400nits': float((nits > 400).mean()), 'frac_gt_600nits': float((nits > 600).mean()), 'frac_gt_1000nits': float((nits > 1000).mean()),
                  'frac_gt_1_linear_clip': float((a > 1.0).mean())}
# P010 shotY / C
sm = json.loads((D / 'shotmeta.json').read_text())
pitch = sm['pitch']; cp = sm['cpitch']
yraw = np.fromfile(D / 'shotY.raw', dtype='<u2').reshape(H, pitch // 2)[:, :W]
craw = np.fromfile(D / 'shotC.raw', dtype='<u2').reshape((H + 1) // 2, cp // 2)[:, :W]
if int(yraw.max()) > 2000: y10 = (yraw >> 6).astype(np.float32)
else: y10 = yraw.astype(np.float32)
if int(craw.max()) > 2000: c10 = (craw >> 6).astype(np.float32)
else: c10 = craw.astype(np.float32)
yn = (y10 - 64.0) / 876.0
res['p010'] = {'shotmeta': sm, 'raw_max_y': int(yraw.max()), 'raw_max_c': int(craw.max()), 'y10_min_max': [float(y10.min()), float(y10.max())],
               'y_nits_mean': float((pq_eotf(yn) * 1000.0).mean()), 'y_nits_p5_p50_p95_p99_max': [float(np.percentile(pq_eotf(yn[::4, ::4]) * 1000.0, q)) for q in (5, 50, 95, 99)] + [float(pq_eotf(yn).max() * 1000.0)],
               'c10_mean': float(c10.mean()), 'c10_min_max': [float(c10.min()), float(c10.max())],
               'frac_y_ge_940': float((y10 >= 940).mean()), 'frac_y_le_64': float((y10 <= 64).mean())}
# preview from final16 PQ
pq = pq_oetf(lin_y)
prev = (np.clip(pq, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
Image.fromarray(prev).resize((1366, 768)).save(D / 'photo_mode_preview.jpg', quality=90)
# 1:1 crop sky/building/TIDEMARK sign area
y0, x0, hh, ww = 200, 900, 500, 900
Image.fromarray(prev[y0:y0 + hh, x0:x0 + ww]).save(D / 'photo_mode_crop_1to1.png')
(D / 'photo_mode_stats.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)[:1800])
