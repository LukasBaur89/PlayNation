import os, sys, json, time, subprocess, shutil
from pathlib import Path
import numpy as np

FF = '/usr/bin/ffmpeg'
OUT = Path('/mnt/d/a64data/chroma_audit')
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
WC, HC = W // 2, H // 2

# ---------- color helpers (P3-D65 PQ -> BT.2020 PQ), from a64_22_p3pq_convert.py ----------
D65 = np.array([0.3127, 0.3290]); P3 = np.array([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]); BT2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
def xy_to_XYZ(p):
    x, y = p; return np.array([x / y, 1.0, (1.0 - x - y) / y])
def mtx(prim):
    M = np.stack([xy_to_XYZ(p) for p in prim], axis=1); S = np.linalg.solve(M, xy_to_XYZ(D65)); return M * S[None, :]
M_P3_to_2020 = (np.linalg.inv(mtx(BT2020)) @ mtx(P3)).astype(np.float32)
c1 = np.float32(0.8359375); c2 = np.float32(18.8515625); c3 = np.float32(18.6875)
def pq_eotf(e):
    ep = np.power(np.clip(e, 0.0, 1.0).astype(np.float32), np.float32(1.0 / 78.84375))
    return np.power(np.maximum(ep - c1, np.float32(0.0)) / (c2 - c3 * ep), np.float32(1.0 / 0.1593017578125)).astype(np.float32)
def pq_oetf(l):
    lm = np.power(np.clip(l, 0.0, 1.0).astype(np.float32), np.float32(0.1593017578125))
    return np.power((c1 + c2 * lm) / (np.float32(1.0) + c3 * lm), np.float32(78.84375)).astype(np.float32)

def rgb_p3pq_to_2020pq(rgb_u16):
    rgb = rgb_u16.astype(np.float32) / np.float32(65535.0)
    lin = pq_eotf(rgb) @ M_P3_to_2020.T
    lin = np.clip(lin, 0.0, 1.0)
    return pq_oetf(lin)

def ff_extract(clip):
    """returns float32 (N,H,W,3) RGB48-normalized, PQ-BT2020 code values, already at 1920x1080."""
    kind = clip['kind']
    if kind == 'mp4':
        cmd = [FF, '-v', 'error', '-ss', str(clip['ss']), '-i', clip['path'], '-frames:v', str(clip['n']),
               '-vf', 'scale=1920:1080:flags=lanczos', '-pix_fmt', 'rgb48le', '-f', 'rawvideo', '-']
        r = subprocess.run(cmd, capture_output=True)
        assert r.returncode == 0, r.stderr[-500:]
        a = np.frombuffer(r.stdout, dtype='<u2')
        assert a.size == clip['n'] * H * W * 3, (a.size, r.stderr[:200])
        return [a[i*H*W*3:(i+1)*H*W*3].reshape(H, W, 3) for i in range(clip['n'])]
    if kind == 'tiff':
        frames = []
        for fn in clip['files']:
            cmd = [FF, '-v', 'error', '-i', fn, '-frames:v', '1', '-vf', 'scale=1920:1080:flags=lanczos,format=rgb48le', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-']
            r = subprocess.run(cmd, capture_output=True)
            assert r.returncode == 0, r.stderr[-500:]
            a = np.frombuffer(r.stdout, dtype='<u2')
            assert a.size == H * W * 3, (fn, a.size, r.stderr[:200])
            frames.append(a.reshape(H, W, 3))
        return frames
    if kind == 'ts':
        cmd = [FF, '-v', 'error', '-ss', str(clip['ss']), '-i', clip['path'], '-frames:v', str(clip['n']),
               '-vf', 'scale=1920:1080:flags=lanczos', '-pix_fmt', 'rgb48le', '-f', 'rawvideo', '-']
        r = subprocess.run(cmd, capture_output=True)
        assert r.returncode == 0, r.stderr[-500:]
        a = np.frombuffer(r.stdout, dtype='<u2')
        assert a.size == clip['n'] * H * W * 3, (a.size, r.stderr[:200])
        return [a[i*H*W*3:(i+1)*H*W*3].reshape(H, W, 3) for i in range(clip['n'])]
    raise ValueError(kind)

def rgb_to_yuv444_codes(rgb_u16, convert_p3=False):
    if convert_p3:
        R = rgb_p3pq_to_2020pq(rgb_u16)
    else:
        R = rgb_u16.astype(np.float32) / np.float32(65535.0)
    Rr, Gg, Bb = R[..., 0], R[..., 1], R[..., 2]
    Yp = 0.2627 * Rr + 0.6780 * Gg + 0.0593 * Bb
    Cb = (Bb - Yp) / 1.8814
    Cr = (Rr - Yp) / 1.4746
    Y10 = 64.0 + 876.0 * Yp
    Cb10 = 512.0 + 896.0 * Cb
    Cr10 = 512.0 + 896.0 * Cr
    return Y10.astype(np.float32), Cb10.astype(np.float32), Cr10.astype(np.float32)

def l3(u):
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u)
    m = np.abs(u) < 3.0
    out[m] = np.sinc(u[m]) * np.sinc(u[m] / 3.0)
    return out

def downsample_420(C444, phase_x):
    """C444: float32 (H,W) full-res chroma codes at luma grid positions (col x, row y).
    returns C420 (HC,WC) float32 at chroma sample positions: x=2i+phase_x (phase 0=left, 0.5=center), y=2j+0.5 (vert center)."""
    # horizontal: pad 8 cols each side (edge replicate)
    pad = 8
    Cp = np.pad(C444, ((0, 0), (pad, pad)), mode='edge')
    i = np.arange(WC)
    wh = l3((phase_x - np.arange(-6, 7)) / 2.0)
    # d = m - 2i in -6..6 ; normalize per phase (weights independent of i)
    wh = wh / wh.sum()
    out = np.zeros((H, WC), dtype=np.float32)
    for k, d in enumerate(range(-6, 7)):
        if wh[k] == 0: continue
        idx = 2 * i + d + pad
        out += np.float32(wh[k]) * Cp[:, idx]
    # vertical: chroma row j at y=2j+0.5 -> kernel over n=2j+e, u=(0.5-e)/2
    Cv = np.pad(out, ((8, 8), (0, 0)), mode='edge')
    j = np.arange(HC)
    wv = l3((0.5 - np.arange(-6, 7)) / 2.0)
    wv = wv / wv.sum()
    outv = np.zeros((HC, WC), dtype=np.float32)
    for k, e in enumerate(range(-6, 7)):
        if wv[k] == 0: continue
        idx = 2 * j + e + 8
        outv += np.float32(wv[k]) * Cv[idx, :]
    return outv

def encode_crf_search(raw_left_path, N, nframes, target_kbps, tmpdir):
    fps_str = raw_left_path['fps']
    from fractions import Fraction
    fps = float(Fraction(fps_str))
    target_bytes = int(target_kbps * 1000 * nframes / fps / 8)
    hevc = tmpdir / 'test.hevc'
    def enc(crf):
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', fps_str,
               '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', raw_left_path['raw'],
               '-frames:v', str(nframes), '-c:v', 'libx265', '-preset', 'medium', '-crf', '%.2f' % crf,
               '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
               '-pix_fmt', 'yuv420p10le', str(hevc)]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0: raise RuntimeError(r.stderr[-500:])
        return hevc.stat().st_size
    lo, hi = 8.0, 40.0; best = None
    hist = []
    for it in range(6):
        mid = round((lo + hi) / 2, 2); sz = enc(mid); hist.append((mid, sz))
        if best is None or abs(sz - target_bytes) < abs(best[1] - target_bytes): best = (mid, sz)
        if sz > target_bytes: lo = mid
        else: hi = mid
    sz = enc(best[0])
    return {'crf': best[0], 'bytes': sz, 'kbps': round(sz * 8 * fps / nframes / 1000, 1), 'target_bytes': target_bytes, 'hist': hist, 'fps': fps}

def decode_hevc(hevc, out_raw, N):
    cmd = [FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(out_raw)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-500:])
    assert out_raw.stat().st_size == N * (W * H + 2 * WC * HC) * 2, out_raw.stat().st_size

CLIPS = [
    dict(name='ugc_concert', kind='mp4', path='/mnt/f/a64data/raw/ugc_hdr/0b9d7294500a05f0a5bd79bce9e7ff89.mp4', ss=2.0, n=3, fps='30', p3=False),
    dict(name='flowers', kind='mp4', path='/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_Flowers.mp4', ss=2.0, n=3, fps='60', p3=False),
    dict(name='meridian', kind='tiff', files=['/mnt/f/a64data/raw/new_sources/netflix_meridian_tiff/Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif' % i for i in (11988, 11989, 11990)], n=3, fps='60000/1001', p3=True),
    dict(name='sparks', kind='tiff', files=['/mnt/f/a64data/raw/new_sources/netflix_sparks/hdr10_tiff/SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif' % i for i in (6000, 6001, 6002)], n=3, fps='24000/1001', p3=False),
    dict(name='dvb_harbor', kind='ts', path='/mnt/f/a64data/raw/dvb/DVB_2160p50_HDR_with_2094-10_DM.ts', ss=10.0, n=3, fps='50', p3=False),
]

res = {'W': W, 'H': H, 'clips': {}}
for clip in CLIPS:
    name = clip['name']; t0 = time.time()
    print('=== CLIP', name, flush=True)
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    raw_frames = ff_extract(clip)
    truth_y = np.empty((clip['n'], H, W), np.float32); truth_cb = np.empty((clip['n'], H, W), np.float32); truth_cr = np.empty((clip['n'], H, W), np.float32)
    for i, rf in enumerate(raw_frames):
        Y, Cb, Cr = rgb_to_yuv444_codes(rf, convert_p3=clip['p3'])
        truth_y[i] = Y; truth_cb[i] = Cb; truth_cr[i] = Cr
        print('  frame', i, 'RGB mean %.4f/%.4f/%.4f  Y[%.1f..%.1f] Cb[%.1f..%.1f] Cr[%.1f..%.1f]' % (
            rf[..., 0].mean() / 65535.0, rf[..., 1].mean() / 65535.0, rf[..., 2].mean() / 65535.0,
            Y.min(), Y.max(), Cb.min(), Cb.max(), Cr.min(), Cr.max()), flush=True)
    np.save(d / 'truth_y.npy', truth_y); np.save(d / 'truth_cb.npy', truth_cb); np.save(d / 'truth_cr.npy', truth_cr)
    meta = {'name': name, 'n': clip['n'], 'fps': clip['fps'], 'source_kind': clip['kind'], 'p3_to_2020': clip['p3'], 'variants': {}}
    for variant, phase in (('left', 0.0), ('center', 0.5)):
        raw = d / ('in_%s.yuv' % variant)
        with open(raw, 'wb') as f:
            for i in range(clip['n']):
                Yq = np.clip(np.rint(truth_y[i]), 0, 1023).astype('<u2')
                Cb420 = downsample_420(truth_cb[i], phase)
                Cr420 = downsample_420(truth_cr[i], phase)
                Cbq = np.clip(np.rint(Cb420), 0, 1023).astype('<u2')
                Crq = np.clip(np.rint(Cr420), 0, 1023).astype('<u2')
                f.write(Yq.tobytes()); f.write(Cbq.tobytes()); f.write(Crq.tobytes())
                if i == 0:
                    print('  [%s] in420 Cb[%.1f..%.1f] Cr[%.1f..%.1f]' % (variant, Cb420.min(), Cb420.max(), Cr420.min(), Cr420.max()), flush=True)
        enc = encode_crf_search({'raw': str(raw), 'fps': clip['fps']}, variant, clip['n'], 12500, d)
        hevc = d / ('enc_%s.hevc' % variant)
        shutil.copyfile(d / 'test.hevc', hevc)
        decraw = d / ('dec_%s.yuv' % variant)
        decode_hevc(hevc, decraw, clip['n'])
        raw.unlink()
        meta['variants'][variant] = enc
        print('  [%s] crf=%.2f bytes=%d kbps=%.1f target=%d -> decoded %d' % (variant, enc['crf'], enc['bytes'], enc['kbps'], enc['target_bytes'], decraw.stat().st_size), flush=True)
    (d / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    res['clips'][name] = meta
    print('  done in %.1fs' % (time.time() - t0), flush=True)
(OUT / 'gen_summary.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print('CHROMA_GEN_DONE', flush=True)
