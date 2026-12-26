# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration v1 (ChatGPT Runde 60): Trainingspaare.
input = HEVC-Main10-dekodierte Luma (Y' limited, (code-64)/876) nach x265 bei ~14 Mbit/s @30fps-Takt
target = pristine 1080p Luma (gleiche Quelle, gleicher Y' Norm)
14 Quellgruppen a 12 Frames (6 train / 4 dev / 4 blind laut a64_24_final_manifest).
"""
import os, sys, json, time, subprocess
from pathlib import Path
import numpy as np
from fractions import Fraction

FF = r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
SRC_ROOT = Path(r'F:\a64data\raw\new_sources')
OUT_ROOT = Path(r'E:\pxplay\work\hevc_restore_data')
TMP = Path(r'E:\pxplay\work\hevc_restore_data\_tmp')
W, H = 1920, 1080
N = 12
TARGET_KBPS = 14000.0   # ~14 Mbit/s fuer 60-fps-Stream mit ~30 unique/s  -> pro unique-frame ~467 kbit
FPS_GRID = 30           # unique frame grid
CROP = ''

def run(cmd, timeout=900):
    r = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError('ffmpeg failed rc=%d: %s' % (r.returncode, (r.stderr or '')[-500:]))
    return r

def ff_yuv_from_images(img_dir, pattern, start_number, crop):
    """TIFF/EXR sequenz -> 1920x1080 yuv420p10le limited BT.2020/PQ raw."""
    out = TMP / 'src10.yuv'
    cmd = [FF, '-y', '-v', 'error', '-framerate', '30', '-start_number', str(start_number),
           '-i', str(Path(img_dir) / pattern), '-frames:v', str(N),
           '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'rgb',
           '-vf', (('crop=%s,' % crop) if crop else '') +
           '' +
           'scale=1920:1080:flags=lanczos:in_range=full:out_range=limited:out_color_matrix=bt2020,format=yuv420p10le,'
           'setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited',
           '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(out)]
    run(cmd, 1200)
    return out

def ff_yuv_from_video(src, start_frame, crop):
    out = TMP / 'src10.yuv'
    vf = "select='between(n,%d,%d)',scale=1920:1080:flags=lanczos,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited" % (start_frame, start_frame + N - 1)
    cmd = [FF, '-y', '-v', 'error', '-i', str(src), '-vf', vf, '-vsync', '0', '-frames:v', str(N),
           '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(out)]
    run(cmd, 1200)
    return out

def encode_hevc_crf_search(src_yuv, target_bytes):
    hevc = TMP / 'comp.hevc'
    def enc(crf):
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', str(FPS_GRID),
               '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', str(src_yuv),
               '-frames:v', str(N), '-c:v', 'libx265', '-preset', 'medium', '-crf', '%.2f' % crf,
               '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
               '-pix_fmt', 'yuv420p10le', str(hevc)]
        run(cmd, 600)
        return hevc.stat().st_size
    lo, hi = 6.0, 34.0; best = None
    for it in range(7):
        mid = round((lo + hi) / 2, 2); szb = enc(mid)
        if best is None or abs(szb - target_bytes) < abs(best[1] - target_bytes): best = (mid, szb)
        if szb > target_bytes: lo = mid
        else: hi = mid
    enc(best[0]); szb = hevc.stat().st_size
    return hevc, best[0], szb

def decode_hevc(hevc):
    yuv = TMP / 'dec.yuv'
    run([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(yuv)], 600)
    return yuv

def read_planes(yuv_path):
    """yuv420p10le raw -> list of (Y uint16 [H,W])"""
    fsz = W * H * 2
    csz = (W // 2) * (H // 2) * 2
    frm = fsz + 2 * csz
    raw = np.fromfile(str(yuv_path), dtype=np.uint8)
    assert raw.size == frm * N, (yuv_path, raw.size, frm * N)
    out = []
    for i in range(N):
        off = i * frm
        y = np.frombuffer(raw[off:off + fsz].tobytes(), dtype='<u2').reshape(H, W)
        out.append(y)
    return out

def yprime_from_code(code):
    return ((code.astype(np.float32) - 64.0) / 876.0).astype(np.float16)

# 14 Gruppen (a64_24_final_manifest.json): (gid, split, art, parameter)
GROUPS = [
    ('netflix_sparks',      'train', 'tiff', (SRC_ROOT / r'netflix_sparks\hdr10_tiff', 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif', 6000, '')),
    ('netflix_meridian',    'train', 'tiff', (SRC_ROOT / r'netflix_meridian_tiff', 'Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif', 11988, '3840:2160:0:0')),
    ('netflix_chimera',     'train', 'tiff', (SRC_ROOT / r'netflix_chimera_tiff2398', 'Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif', 500, '3840:2160:0:0')),
    ('live_hdr_Bonfire',    'train', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Bonfire.mp4', 300, '')),
    ('live_hdr_Furniture',  'train', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Furniture.mp4', 326, '')),
    ('live_hdr_Daylight1',  'train', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Daylight1.mp4', 112, '')),
    ('netflix_nocturne',    'dev',   'tiff', (SRC_ROOT / r'netflix_nocturne_exr_s4', 'nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr', 4000, '')),
    ('live_hdr_CourtYard',  'dev',   'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_CourtYard.mp4', 496, '')),
    ('live_hdr_Flowers',    'dev',   'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Flowers.mp4', 484, '')),
    ('live_hdr_Chasing4',   'dev',   'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Chasing4.mp4', 357, '')),
    ('live_hdr_firework',   'blind', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_firework.mp4', 390, '')),
    ('live_hdr_football1',  'blind', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_football1.mp4', 455, '')),
    ('live_hdr_Porsche',    'blind', 'mp4',  (SRC_ROOT / r'live_hdr\refs\4k_ref_Porsche.mp4', 126, '')),
    # sollevante ProRes (.ap4x) uebersprungen, falls ffmpeg es nicht liest
    ('netflix_sollevante',  'blind', 'tiff', (SRC_ROOT / r'netflix_sollevante_prores', 'sol_%05d.ap4x', 6000, '')),
]

def build_one(g):
    gid, split, art, par = g
    dest = OUT_ROOT / 'groups' / gid
    if (dest / 'meta.json').exists() and len(list(dest.glob('target_*.npy'))) == N:
        print('[skip]', gid, 'exists', flush=True); return True
    dest.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if art == 'tiff':
            img_dir, pattern, start, crop = par
            # EXR stride-4: concat-Liste bauen (12 Dateien, durchnummeriert ueber tatsaechliche Namen)
            if pattern.endswith('.exr'):
                files = []
                d = Path(img_dir)
                allf = sorted(d.glob('*.exr'))
                # waehle die 12 Dateien mit den kleinsten Abstaenden ab Start
                sel = [f for f in allf if int(f.stem.split('_')[-1]) >= start][:N]
                lst = TMP / 'exr_list.txt'
                with open(lst, 'w', encoding='utf-8') as fh:
                    for f in sel:
                        fh.write("file '%s'\nduration 0.0333333\n" % str(f).replace('\\', '/'))
                out = TMP / 'src10.yuv'
                run([FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
                     '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'rgb',
                     '-vf', 'scale=1920:1080:flags=lanczos:in_range=full:out_range=limited:out_color_matrix=bt2020,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited',
                     '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(out)], 1800)
            else:
                out = ff_yuv_from_images(img_dir, pattern, start, crop)
        else:
            src, start, crop = par
            out = ff_yuv_from_video(src, start, crop)
        if out.stat().st_size != N * W * H * 3:
            raise RuntimeError('src10 size mismatch %d vs %d' % (out.stat().st_size, N * W * H * 3))
        target_bytes = int(TARGET_KBPS * 1000 * N / FPS_GRID / 8)
        hevc, crf, szb = encode_hevc_crf_search(out, target_bytes)
        dec = decode_hevc(hevc)
        tgt_y = read_planes(out); dec_y = read_planes(dec)
        for i in range(N):
            inp = yprime_from_code(dec_y[i]); tgt = yprime_from_code(tgt_y[i])
            np.save(dest / ('input_%03d.npy' % i), inp); np.save(dest / ('target_%03d.npy' % i), tgt)
        meta = {'group': gid, 'split': split, 'frames': N, 'crf': crf, 'bytes': szb,
                'kbps': round(szb * 8 * FPS_GRID / N / 1000, 1), 'target_kbps': TARGET_KBPS,
                'duration_s': round(time.time() - t0, 1),
                'input_mae_vs_target_mean': float(np.mean([np.abs(np.load(dest / ('input_%03d.npy' % i)).astype(np.float32) - np.load(dest / ('target_%03d.npy' % i)).astype(np.float32)).mean() for i in range(N)]))}
        (dest / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
        print('[ok]', gid, 'crf=%.2f kbps=%.0f mae=%.5f dur=%.0fs' % (crf, meta['kbps'], meta['input_mae_vs_target_mean'], meta['duration_s']), flush=True)
        return True
    except Exception as e:
        print('[FAIL]', gid, type(e).__name__, str(e)[:400], flush=True)
        return False
    finally:
        for f in TMP.glob('*'):
            try: f.unlink()
            except Exception: pass

if __name__ == '__main__':
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    ok = 0
    for g in GROUPS:
        if only and g[0] not in only: continue
        if build_one(g): ok += 1
    print('DATASET_DONE ok=%d' % ok)
