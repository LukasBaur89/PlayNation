import subprocess, numpy as np, json, hashlib, os, sys, time
from pathlib import Path
G = sys.argv[1]
FF = '/usr/bin/ffmpeg'
D = '/mnt/d/a64tmp/raw23/' + G + '/'
FDIRS = {
 'netflix_sparks': ('/mnt/f/a64data/raw/new_sources/netflix_sparks/hdr10_tiff/', 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif'),
 'netflix_meridian': ('/mnt/f/a64data/raw/new_sources/netflix_meridian_tiff/', 'Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif'),
 'netflix_chimera': ('/mnt/f/a64data/raw/new_sources/netflix_chimera_tiff2398/', 'Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif'),
 'netflix_nocturne': ('/mnt/f/a64data/raw/new_sources/netflix_nocturne_exr_s4/', 'nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr')}
PLAN = {'netflix_sparks': dict(wins=[6000, 7500, 4500, 9000, 10500], stride=1, fps=25.0),
        'netflix_meridian': dict(wins=[11988, 719, 7193, 17982, 24456], stride=1, fps=60000/1001),
        'netflix_chimera': dict(wins=[500, 1582, 4316, 6402, 8200], stride=1, fps=24000/1001),
        'netflix_nocturne': dict(wins=[4000, 6500, 9000, 22000, 26000], stride=4, fps=30.0)}[G]
wins = PLAN['wins']; stride = PLAN['stride']
W, H = (4096, 2160) if G in ('netflix_sparks', 'netflix_chimera') else (3840, 2160)
OUTDIR = Path('/mnt/d/a64data/tmp_regen/a6423'); OUTDIR.mkdir(parents=True, exist_ok=True)
combo_path = OUTDIR / (G + '_combo.rgb')
AUD = Path('/mnt/e/pxplay/work/out/a64')
# P3->BT.2020 linear conversion
D65 = np.array([0.3127, 0.3290]); P3 = np.array([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]); BT2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
def xy(p): x, y = p; return np.array([x / y, 1.0, (1.0 - x - y) / y])
def mtx(prim):
    M = np.stack([xy(p) for p in prim], axis=1); S = np.linalg.solve(M, xy(D65)); return M * S[None, :]
Mf = (np.linalg.inv(mtx(BT2020)) @ mtx(P3)).astype(np.float32)
c1 = np.float32(0.8359375); c2 = np.float32(18.8515625); c3 = np.float32(18.6875)
def pq_eotf(e):
    ep = np.power(np.clip(e, 0.0, 1.0).astype(np.float32), np.float32(1.0 / 78.84375))
    return np.power(np.maximum(ep - c1, np.float32(0.0)) / (c2 - c3 * ep), np.float32(1.0 / 0.1593017578125)).astype(np.float32)
def pq_oetf(l):
    lm = np.power(np.clip(l, 0.0, 1.0).astype(np.float32), np.float32(0.1593017578125))
    return np.power((c1 + c2 * lm) / (np.float32(1.0) + c3 * lm), np.float32(78.84375)).astype(np.float32)
def src_path(fr):
    if fr in [w + stride * k for w in wins[1:] for k in range(12)]:
        p = D + ((('%07d.exr') if G == 'netflix_nocturne' else ('%05d.tif')) % fr)
        if os.path.exists(p): return p, 'new_D'
    p = FDIRS[G][0] + (FDIRS[G][1] % fr)
    return p, 'existing_F'
def src_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
t0 = time.time(); combo = [wins[w] + stride * k for k in range(12) for w in range(5)]
st = {'min': 1.0, 'max': 0.0, 'sum_mean': 0.0, 'frac0_max': 0.0, 'frac1_max': 0.0, 'per_frame_mean': [], 'clamp_neg_px': 0, 'clamp_hi_px': 0, 'total_px': 0}
files_meta = []; hout = hashlib.sha256(); prev = None; diffs = []
with open(combo_path, 'wb') as fo:
    for idx, fr in enumerate(combo):
        p, loc = src_path(fr)
        assert os.path.exists(p), p
        files_meta.append({'index': fr, 'file': os.path.basename(p), 'location': loc, 'bytes': os.path.getsize(p), 'sha256': src_sha(p)})
        if G in ('netflix_sparks', 'netflix_chimera'):
            r = subprocess.run([FF, '-v', 'error', '-i', p, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', 'pipe:1'], capture_output=True, timeout=180)
            a = np.frombuffer(r.stdout, dtype='<u2'); assert a.size == W * H * 3, (p, a.size)
            rgb = a.reshape(H, W, 3).astype(np.float32) / np.float32(65535.0)
            if G == 'netflix_sparks':
                rgb = rgb[:, 128:128 + 3840, :]  # 16:9 center crop -> 3840x2160
                assert rgb.shape == (2160, 3840, 3)
            else:
                lin = pq_eotf(rgb) @ Mf.T; st['clamp_neg_px'] += int((lin < 0).sum()); st['clamp_hi_px'] += int((lin > 1).sum()); st['total_px'] += int(lin.size)
                rgb = pq_oetf(np.clip(lin, 0.0, 1.0))
            ow, oh = rgb.shape[1], rgb.shape[0]
            u16 = np.clip(np.rint(rgb * 65535.0), 0, 65535).astype('<u2'); b = u16.tobytes()
            fo.write(b); hout.update(b)
        else:
            r = subprocess.run([FF, '-v', 'error', '-i', p, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gbrpf32le', 'pipe:1'], capture_output=True, timeout=180)
            a = np.frombuffer(r.stdout, dtype='<f4'); assert a.size == W * H * 3, (p, a.size)
            a = a.reshape(3, H, W); rgb = np.stack([a[2], a[0], a[1]], axis=-1)  # R,G,B PQ codes
            lin = pq_eotf(np.clip(rgb, 0.0, 1.0)) @ Mf.T
            st['clamp_neg_px'] += int((lin < 0).sum()); st['clamp_hi_px'] += int((lin > 1).sum()); st['total_px'] += int(lin.size)
            pq = pq_oetf(np.clip(np.clip(lin, 0.0, 1.0), 0.0, 1.0))
            u16 = np.clip(np.rint(pq * 65535.0), 0, 65535).astype('<u2'); b = u16.tobytes(); fo.write(b); hout.update(b)
            ow, oh = W, H
        m = (np.clip(rgb, 0, 1).mean() if G in ('netflix_sparks', 'netflix_chimera') else float(pq.mean()))
        st['min'] = min(st['min'], float(rgb.min() if G in ('netflix_sparks', 'netflix_chimera') else pq.min())); st['max'] = max(st['max'], float(rgb.max() if G in ('netflix_sparks', 'netflix_chimera') else pq.max()))
        st['sum_mean'] += float(u16.astype(np.float32).mean() / 65535.0); st['per_frame_mean'].append(round(float(u16.astype(np.float32).mean() / 65535.0), 5))
        st['frac0_max'] = max(st['frac0_max'], float((u16 <= 0).mean())); st['frac1_max'] = max(st['frac1_max'], float((u16 >= 65535).mean()))
        y = (0.2627 * u16[..., 0].astype(np.float32) + 0.6780 * u16[..., 1] + 0.0593 * u16[..., 2]) / 65535.0
        # luma at approx 540x960 block mean
        if oh == 2160 and ow in (3840, 4096):
            if ow == 3840: yb = y.reshape(540, 4, 960, 4).mean(axis=(1, 3))
            else: yb = y[:, 128:3968].reshape(540, 4, 960, 4).mean(axis=(1, 3))
        if prev is not None: diffs.append(round(float(np.abs(yb - prev).mean()), 5))
        prev = yb
        if (idx + 1) % 10 == 0: print(G, 'frame', idx + 1, '/60', 'mean %.4f' % (st['sum_mean'] / (idx + 1)), flush=True)
st['mean'] = st['sum_mean'] / 60; st.pop('sum_mean'); st['combo_luma_diffs_first'] = diffs[:12]; st['combo_luma_diff_min'] = min(diffs)
audit = {'source': G, 'group_id': G, 'combo': 'A64.23 60-frame combo = 5 windows x 12, interleaved order (k outer, window inner)', 'windows': wins, 'stride': stride, 'fps': PLAN['fps'],
         'frame_order_source_frames': combo, 'conversion': ('center crop 4096->3840' if G == 'netflix_sparks' else ('P3-D65/PQ -> linear P3->BT.2020 -> PQ OETF' + (' + center crop at materialization' if G == 'netflix_chimera' else ''))),
         'frame_stats': st, 'files': files_meta, 'output': str(combo_path), 'output_bytes': os.path.getsize(combo_path), 'output_sha256': hout.hexdigest(), 'duration_s': round(time.time() - t0, 1)}
(AUD / ('a6423_%s_color_audit.json' % G)).write_text(json.dumps(audit, indent=1), encoding='utf-8')
print('NETFLIX_COMBO_DONE', G, 'bytes', audit['output_bytes'], 'mean', round(st['mean'], 4), 'min/max', round(st['min'], 4), round(st['max'], 4), 'frac0', round(st['frac0_max'], 5), 'frac1', round(st['frac1_max'], 5), 'combo_diff_min', st['combo_luma_diff_min'], 'dur', audit['duration_s'], flush=True)
