import json, sys, time, subprocess, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF = '/usr/bin/ffmpeg'
ROOT = Path('/mnt/d/a64data/chroma_audit')
OUT = ROOT / 'hud_chart'; OUT.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080; WC, HC = W // 2, H // 2

def l3(u):
    u = np.asarray(u, dtype=np.float64); out = np.zeros_like(u); m = np.abs(u) < 3.0
    out[m] = np.sinc(u[m]) * np.sinc(u[m] / 3.0); return out

def downsample_420(C444, phase_x):
    pad = 8; Cp = np.pad(C444, ((0, 0), (pad, pad)), mode='edge'); i = np.arange(WC)
    wh = l3((phase_x - np.arange(-6, 7)) / 2.0); wh = wh / wh.sum()
    out = np.zeros((H, WC), dtype=np.float32)
    for k, d in enumerate(range(-6, 7)):
        if wh[k] == 0: continue
        out += np.float32(wh[k]) * Cp[:, 2 * i + d + pad]
    Cv = np.pad(out, ((8, 8), (0, 0)), mode='edge'); j = np.arange(HC)
    wv = l3((0.5 - np.arange(-6, 7)) / 2.0); wv = wv / wv.sum()
    outv = np.zeros((HC, WC), dtype=np.float32)
    for k, e in enumerate(range(-6, 7)):
        if wv[k] == 0: continue
        outv += np.float32(wv[k]) * Cv[2 * j + e + 8, :]
    return outv

def make_chart():
    bg = (48, 48, 48)
    im = Image.new('RGB', (W, H), bg); dr = ImageDraw.Draw(im)
    cols = {'red': (215, 35, 35), 'blue': (40, 80, 235), 'green': (50, 205, 95), 'cyan': (35, 190, 215),
            'magenta': (215, 55, 200), 'yellow': (225, 205, 50), 'white': (235, 235, 235), 'orange': (230, 140, 40)}
    def font(sz, bold=True):
        for p in [('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]:
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
        return ImageFont.load_default()
    dr.text((60, 40), 'PS5 REMOTE PLAY 1080p', font=font(84), fill=cols['red'])
    dr.text((60, 140), 'CHROMA 4:2:0 LEFT SITING TEST', font=font(60), fill=cols['blue'])
    dr.text((60, 220), 'HUD 0123456789 %$#@', font=font(52), fill=cols['yellow'])
    dr.text((60, 292), 'thin colored edges: red / blue / cyan / magenta 1px + 2px lines', font=font(28), fill=cols['white'])
    names = ['red', 'blue', 'cyan', 'magenta', 'green', 'yellow', 'orange', 'white']
    # 1px and 2px vertical lines (sharp vertical chroma/luma edges at even and odd columns)
    x = 80; k = 0
    while x < 1860:
        c1 = cols[names[k % len(names)]]; c2 = cols[names[(k + 3) % len(names)]]
        dr.rectangle([x, 350, x, 600], fill=c1)              # 1px vertical
        dr.rectangle([x + 14, 350, x + 15, 600], fill=c2)    # 2px vertical
        x += 44; k += 1
    # horizontal 1px/2px lines
    y = 630; k = 0
    while y < 730:
        c1 = cols[names[k % len(names)]]; c2 = cols[names[(k + 4) % len(names)]]
        dr.rectangle([80, y, 900, y], fill=c1)
        dr.rectangle([80, y + 14, 900, y + 15], fill=c2)
        y += 34; k += 1
    # diagonals (45deg and shallow) 1px/2px
    dr.line([(1000, 360), (1800, 580)], fill=cols['cyan'], width=1)
    dr.line([(1000, 400), (1800, 620)], fill=cols['red'], width=2)
    dr.line([(1000, 470), (1800, 470)], fill=cols['green'], width=1)
    dr.line([(1000, 560), (1800, 460)], fill=cols['blue'], width=2)
    # strokes / boxes mimic HUD bars
    dr.rectangle([1000, 650, 1300, 668], outline=cols['white'], width=2)
    dr.rectangle([1000, 650, 1150, 668], fill=cols['orange'])
    dr.rectangle([1340, 650, 1840, 668], outline=cols['cyan'], width=1)
    dr.rectangle([1340, 650, 1550, 668], fill=cols['green'])
    # 4:2:0 chroma Nyquist-ish 2px alternating bars
    x = 100; k = 0
    while x < 900:
        c = cols['red'] if (k % 2 == 0) else cols['blue']
        dr.rectangle([x, 800, x + 1, 880], fill=c); x += 2; k += 1
    x = 1000; k = 0
    while x < 1800:
        c = cols['magenta'] if (k % 2 == 0) else cols['green']
        dr.rectangle([x, 800, x + 1, 880], fill=c); x += 2; k += 1
    # small colored text lines
    for j, cn in enumerate(['red', 'blue', 'cyan', 'magenta', 'yellow', 'green']):
        dr.text((100 + (j % 3) * 600, 900 + (j // 3) * 52), 'HUD %d: The quick brown fox 0123456789' % (j + 1), font=font(34), fill=cols[cn])
    return np.asarray(im)

chart = make_chart()
Image.fromarray(chart).save(ROOT / 'hud_chart' / 'hud_chart_preview.png')
rgb = chart.astype(np.float32) / 255.0
Rr, Gg, Bb = rgb[..., 0], rgb[..., 1], rgb[..., 2]
Yp = 0.2627 * Rr + 0.6780 * Gg + 0.0593 * Bb
Cb = (Bb - Yp) / 1.8814; Cr = (Rr - Yp) / 1.4746
Y10 = (64.0 + 876.0 * Yp).astype(np.float32); Cb10 = (512.0 + 896.0 * Cb).astype(np.float32); Cr10 = (512.0 + 896.0 * Cr).astype(np.float32)
N = 3
print('chart Y[%.1f..%.1f] Cb[%.1f..%.1f] Cr[%.1f..%.1f]' % (Y10.min(), Y10.max(), Cb10.min(), Cb10.max(), Cr10.min(), Cr10.max()), flush=True)
np.save(OUT / 'truth_y.npy', np.stack([Y10] * N)); np.save(OUT / 'truth_cb.npy', np.stack([Cb10] * N)); np.save(OUT / 'truth_cr.npy', np.stack([Cr10] * N))
from fractions import Fraction
fps_str = '30'; fps = 30.0; target_kbps = 12500.0
meta = {'name': 'hud_chart', 'n': N, 'fps': fps_str, 'source_kind': 'synthetic_rgb_chart', 'p3_to_2020': False, 'variants': {}}
for variant, phase in (('left', 0.0), ('center', 0.5)):
    raw = OUT / ('in_%s.yuv' % variant)
    with open(raw, 'wb') as f:
        for i in range(N):
            Yq = np.clip(np.rint(Y10), 0, 1023).astype('<u2')
            Cbq = np.clip(np.rint(downsample_420(Cb10, phase)), 0, 1023).astype('<u2')
            Crq = np.clip(np.rint(downsample_420(Cr10, phase)), 0, 1023).astype('<u2')
            f.write(Yq.tobytes()); f.write(Cbq.tobytes()); f.write(Crq.tobytes())
    target_bytes = int(target_kbps * 1000 * N / fps / 8)
    hevc = OUT / 'tmp.hevc'
    def enc(crf):
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', fps_str,
               '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', str(raw),
               '-frames:v', str(N), '-c:v', 'libx265', '-preset', 'medium', '-crf', '%.2f' % crf,
               '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
               '-pix_fmt', 'yuv420p10le', str(hevc)]
        r = subprocess.run(cmd, capture_output=True); assert r.returncode == 0, r.stderr[-400:]
        return hevc.stat().st_size
    lo, hi = 8.0, 40.0; best = None; hist = []
    for it in range(6):
        mid = round((lo + hi) / 2, 2); sz = enc(mid); hist.append((mid, sz))
        if best is None or abs(sz - target_bytes) < abs(best[1] - target_bytes): best = (mid, sz)
        if sz > target_bytes: lo = mid
        else: hi = mid
    sz = enc(best[0])
    encinfo = {'crf': best[0], 'bytes': sz, 'kbps': round(sz * 8 * fps / N / 1000, 1), 'target_bytes': target_bytes, 'hist': hist, 'fps': fps}
    shutil.copyfile(OUT / 'tmp.hevc', OUT / ('enc_%s.hevc' % variant))
    dec = OUT / ('dec_%s.yuv' % variant)
    r = subprocess.run([FF, '-y', '-v', 'error', '-i', str(OUT / ('enc_%s.hevc' % variant)), '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(dec)], capture_output=True)
    assert r.returncode == 0, r.stderr[-400:]
    raw.unlink(); meta['variants'][variant] = encinfo
    print('[%s] crf=%.2f bytes=%d kbps=%.1f target=%d' % (variant, encinfo['crf'], sz, encinfo['kbps'], target_bytes), flush=True)
(OUT / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
print('CHART_DONE', flush=True)
