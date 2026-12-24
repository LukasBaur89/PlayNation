# -*- coding: utf-8 -*-
"""A64.21b: generische P3-D65/PQ -> BT.2020/PQ Konvertierung in linearem Licht (PQ EOTF -> Matrix -> Clamp -> PQ OETF).
Quellen: Netflix Chimera TIFF 4096x2160 (rgb48le), Nocturne EXR 3840x2160 (gbrpf32le, PQ-Codes), Cosmos EXR 2048x858 (gbrpf32le).
Ausgabe: RGB48LE BT.2020/PQ nach /mnt/f/a64data/tmp_regen/<name>_bt2020.rgb + Audit-JSON.
"""
import subprocess, json, hashlib, sys, time
from pathlib import Path
import numpy as np

D65 = np.array([0.3127, 0.3290]); P3 = np.array([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]); BT2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
def xy_to_XYZ(p): x, y = p; return np.array([x / y, 1.0, (1.0 - x - y) / y])
def mtx(prim):
    M = np.stack([xy_to_XYZ(p) for p in prim], axis=1); S = np.linalg.solve(M, xy_to_XYZ(D65)); return M * S[None, :]
M_P3 = mtx(P3); M_2020 = mtx(BT2020); M_P3_to_2020 = np.linalg.inv(M_2020) @ M_P3
c1 = np.float32(0.8359375); c2 = np.float32(18.8515625); c3 = np.float32(18.6875)
def pq_eotf(e):
    ep = np.power(np.clip(e, 0.0, 1.0).astype(np.float32), np.float32(1.0 / 78.84375))
    return np.power(np.maximum(ep - c1, np.float32(0.0)) / (c2 - c3 * ep), np.float32(1.0 / 0.1593017578125)).astype(np.float32)
def pq_oetf(l):
    lm = np.power(np.clip(l, 0.0, 1.0).astype(np.float32), np.float32(0.1593017578125))
    return np.power((c1 + c2 * lm) / (np.float32(1.0) + c3 * lm), np.float32(78.84375)).astype(np.float32)
Mf = M_P3_to_2020.astype(np.float32)

SRC = {
 'nocturne_s4': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_nocturne_exr_s4', pat='nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr', frames=[4000 + 4 * k for k in range(12)], W=3840, H=2160, kind='gbrpf32le', wsl=True),
 'chimera2398': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_chimera_tiff2398', pat='Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif', frames=list(range(500, 512)), W=4096, H=2160, kind='rgb48le', wsl=True),
 'meridian': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_meridian_tiff', pat='Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif', frames=list(range(11988, 12000)), W=3840, H=2160, kind='rgb48le', wsl=True),
 'cosmos': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_cosmos_exr', pat='CosmosLaundromat_2k24p_HDR_P3PQ_%05d.exr', frames=list(range(6000, 6012)), W=2048, H=858, kind='gbrpf32le', wsl=True),
 'chimera': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_chimera_tiff', pat='Chimera_DCI4k5994p_HDR_P3PQ_%06d.tif', frames=list(range(6000, 6012)), W=4096, H=2160, kind='rgb48le', wsl=True),
 'nocturne': dict(dir='/mnt/f/a64data/raw/new_sources/netflix_nocturne_exr', pat='nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr', frames=list(range(6000, 6012)), W=3840, H=2160, kind='gbrpf32le', wsl=True),
}
name = sys.argv[1]; s = SRC[name]; W, H = s['W'], s['H']
TMP = Path('/mnt/f/a64data/tmp_regen'); TMP.mkdir(parents=True, exist_ok=True)
OUT = TMP / (name + '_bt2020.rgb'); AUD = Path('/mnt/e/pxplay/work/out/a64/a64_22_%s_color_audit.json' % name)
stats = {'frames': 0, 'in_min': 1e9, 'in_max': -1e9, 'out_min': 1.0, 'out_max': 0.0, 'below0_px': 0, 'above1_px': 0, 'clamp_neg_px': 0, 'clamp_hi_px': 0, 'out_of_01_lin_px': 0, 'total_px': 0}
t0 = time.time(); hsh = hashlib.sha256()
with open(OUT, 'wb') as fo:
    for fi, idx in enumerate(s['frames']):
        f = Path(s['dir']) / (s['pat'] % idx)
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gbrpf32le', 'pipe:1'], capture_output=True)
        if s['kind'] == 'rgb48le':
            # decode directly as rgb48 for minimal conversion? EXR gbrpf32->rgb via ffmpeg; for TIFF use rgb48le
            r = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', 'pipe:1'], capture_output=True)
            a = np.frombuffer(r.stdout, dtype='<u2')
            assert a.size == W * H * 3, (f, a.size, r.stderr[:200])
            rgb = a.reshape(H, W, 3).astype(np.float32) / np.float32(65535.0)
        else:
            a = np.frombuffer(r.stdout, dtype='<f4')
            assert a.size == W * H * 3, (f, a.size, r.stderr[:200])
            # ffmpeg gbrpf32le planar: G,B,R planes
            a = a.reshape(3, H, W)
            rgb = np.stack([a[2], a[0], a[1]], axis=-1)  # R,G,B
        stats['in_min'] = min(stats['in_min'], float(rgb.min())); stats['in_max'] = max(stats['in_max'], float(rgb.max()))
        stats['below0_px'] += int((rgb < 0).sum()); stats['above1_px'] += int((rgb > 1).sum())
        rgb = np.clip(rgb, 0.0, 1.0)
        lin = pq_eotf(rgb) @ Mf.T
        stats['out_of_01_lin_px'] += int(((lin < 0) | (lin > 1)).sum())
        stats['clamp_neg_px'] += int((lin < 0).sum()); stats['clamp_hi_px'] += int((lin > 1).sum()); stats['total_px'] += int(lin.size)
        lin = np.clip(lin, 0.0, 1.0)
        pq = pq_oetf(lin)
        stats['out_min'] = min(stats['out_min'], float(pq.min())); stats['out_max'] = max(stats['out_max'], float(pq.max()))
        u16 = np.clip(np.rint(pq * 65535.0), 0, 65535).astype('<u2'); b = u16.tobytes(); fo.write(b); hsh.update(b)
        stats['frames'] += 1
        if fi in (0, 5, 11):
            print('frame %d/%d in_mean %.4f out_mean %.4f' % (fi + 1, len(s['frames']), float(rgb.mean()), float(pq.mean())), flush=True)
audit = {'source': name, 'frames': stats['frames'], 'size': [W, H], 'matrix_p3_to_2020': M_P3_to_2020.tolist(), 'frame_stats': stats,
         'conversion': 'clip 0..1 (PQ-Code) -> PQ EOTF -> lineare P3-D65 -> M -> lineare BT.2020 -> clamp 0..1 -> PQ OETF -> RGB48LE',
         'output': str(OUT), 'output_bytes': OUT.stat().st_size, 'output_sha256': hsh.hexdigest(), 'duration_s': round(time.time() - t0, 1)}
AUD.write_text(json.dumps(audit, indent=1), encoding='utf-8')
print('AUDIT', json.dumps({'source': name, 'frame_stats': stats, 'out_bytes': audit['output_bytes'], 'sha': audit['output_sha256'][:16], 'dur': audit['duration_s']}))
