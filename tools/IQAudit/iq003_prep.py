import subprocess, json, sys, time, os
from pathlib import Path
import numpy as np

FF = '/usr/bin/ffmpeg'
FFPROBE = '/usr/bin/ffprobe'
ROOT = Path('/mnt/f/a64data/iq003')
RAW = Path('/mnt/f/a64data/raw/new_sources/live_hdr/refs')
N = 12
FPS = 30
W, H = 1920, 1080
TW, TH = 2732, 1537
CLIPS = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']

def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[-1200:])
    return r

def probe(src):
    r = run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
             'stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,color_primaries,color_transfer,color_space', '-of', 'json', str(src)])
    return json.loads(r.stdout.decode())['streams'][0]

def encode_dec(clean_path, work, crf_path=None):
    """Encode clean 1080p yuv420p10le with x265 Main10, CRF search to ~12.9 Mbps, decode to dec.yuv"""
    hevc = work / 'stream.hevc'
    target = int(12.9e6 * N / FPS / 8)
    # build full yuv420p10le from clean.yuv (gray10le) by generating chroma neutral 512? For luma-only test chroma doesn't matter much for Y coding quality but rate does.
    # We instead encode gray10le directly as monochrome? x265 needs yuv420p10le. Generate uv constant 512 plane.
    y = np.fromfile(clean_path, dtype='<u2', count=N * W * H).reshape(N, H, W)
    yuv_path = work / 'clean_yuv420p10.yuv'
    with open(yuv_path, 'wb') as f:
        for i in range(N):
            f.write(y[i].astype('<u2').tobytes())
            c = np.full((H // 2, W // 2), 512, dtype='<u2')
            f.write(c.tobytes()); f.write(c.tobytes())
    def enc(crf):
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{W}x{H}', '-r', str(FPS),
               '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv',
               '-i', str(yuv_path), '-frames:v', str(N), '-c:v', 'libx265', '-preset', 'medium', '-crf', f'{crf:.2f}',
               '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
               '-pix_fmt', 'yuv420p10le', str(hevc)]
        run(cmd)
        return hevc.stat().st_size
    lo, hi = 10.0, 38.0; best = None; hist = []
    for _ in range(5):
        mid = round((lo + hi) / 2, 2); sz = enc(mid); hist.append([mid, sz])
        if best is None or abs(sz - target) < abs(best[1] - target): best = (mid, sz)
        if sz > target: lo = mid
        else: hi = mid
    sz = enc(best[0])
    dec_yuv = work / 'dec_yuv420p10.yuv'
    run([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(dec_yuv)])
    frame_bytes = W * H * 3  # bytes per frame yuv420p10le = 1920*1080*1.5*2 = 6220800
    dy = np.memmap(dec_yuv, dtype='<u2', mode='r')
    ys = np.empty((N, H, W), dtype='<u2')
    for i in range(N):
        base = i * frame_bytes // 2
        ys[i] = dy[base:base + W * H].reshape(H, W)
    del dy
    # verify stream properties at bit-depth level via ffprobe
    pr = probe(hevc) if hevc.exists() else {}
    meta = {'crf': best[0], 'bytes': sz, 'kbps': round(sz * 8 * FPS / N / 1000, 1), 'target_bytes': target,
            'hist': hist, 'codec': pr.get('codec_name'), 'profile': pr.get('profile'), 'pix_fmt': pr.get('pix_fmt')}
    for p in (yuv_path, dec_yuv, hevc):
        try: p.unlink()
        except Exception: pass
    return ys, meta

def radial_bands(y, n_lo=2048):
    """Compute radial power spectrum bands normalized to cycles per 1080p pixel.
    y: float32 HxW. Returns dict band->mean power normalized by total."""
    Hh, Ww = y.shape
    # normalize frequency axis: cycles per 1080p pixel = fx_cycles_per_image_px * (Ww/1920)
    z = y - y.mean()
    # window hann
    wy = np.hanning(Hh)[:, None]; wx = np.hanning(Ww)[None, :]
    F = np.fft.rfft2(z * wy * wx)
    P = (F.real ** 2 + F.imag ** 2)
    fy = np.fft.fftfreq(Hh)[:, None] * (Hh / 1080.0)   # cycles per 1080p luma px (vertical)
    fx = np.fft.rfftfreq(Ww)[None, :] * (Ww / 1920.0)
    r = np.sqrt(fx ** 2 + fy ** 2)
    bands = [(0.0, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5), (0.5, 0.6), (0.6, 0.71), (0.71, 1.0)]
    tot = P.sum() + 1e-9
    out = {}
    for a, b in bands:
        m = (r >= a) & (r < b)
        out[f'{a:.3f}-{b:.3f}'] = float(P[m].sum() / tot)
    out['total'] = float(tot)
    return out

def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else CLIPS
    summary = {}
    for name in only:
        src = RAW / f'4k_ref_{name}.mp4'
        d = ROOT / 'clips' / name; d.mkdir(parents=True, exist_ok=True)
        if (d / 'target.npy').exists() and (d / 'dec.npy').exists() and (d / 'clean.npy').exists() and (d / 'meta.json').exists():
            print(name, 'exists, skip', flush=True); summary[name] = json.loads((d / 'meta.json').read_text()); continue
        t0 = time.time()
        ref4k = d / 'ref4k.yuv'; target = d / 'target.yuv'; clean = d / 'clean.yuv'
        try: ref4k.unlink()
        except Exception: pass
        fc = ('[0:v]fps=30,split=3[a][b][c];[a]format=gray10le[o1];'
              '[b]scale=2732:1537:flags=lanczos,format=gray10le[o2];'
              '[c]scale=1920:1080:flags=lanczos,format=gray10le[o3]')
        run([FF, '-y', '-v', 'error', '-ss', '2.0', '-i', str(src), '-filter_complex', fc,
             '-map', '[o1]', '-frames:v', str(N), '-f', 'rawvideo', str(ref4k),
             '-map', '[o2]', '-frames:v', str(N), '-f', 'rawvideo', str(target),
             '-map', '[o3]', '-frames:v', str(N), '-f', 'rawvideo', str(clean)])
        # load target + clean
        tgt = np.fromfile(target, dtype='<u2', count=N * TW * TH).reshape(N, TH, TW)
        cln = np.fromfile(clean, dtype='<u2', count=N * H * W).reshape(N, H, W)
        # 4k bands on frame 6 (luma from yuv420p10le gray10le file: frame size 3840*2160*2)
        try:
            f4 = np.memmap(ref4k, dtype='<u2', mode='r', shape=(N, 2160, 3840))
            bands4k = radial_bands(f4[6].astype(np.float32))
            del f4
        except Exception as e:
            bands4k = {'error': str(e)}
        try: ref4k.unlink()
        except Exception: pass
        # compression
        dec, cmeta = encode_dec(clean, d)
        # analysis bands on frame 6
        bands = {
            'target_2732': radial_bands(tgt[6].astype(np.float32)),
            'clean_1080': radial_bands(cln[6].astype(np.float32)),
            'dec_1080': radial_bands(dec[6].astype(np.float32)),
            'ref4k_3840': bands4k,
        }
        np.save(d / 'target.npy', tgt)
        np.save(d / 'clean.npy', cln)
        np.save(d / 'dec.npy', dec)
        # save a compressed sample frame crop for docs? keep full 10-bit in npy
        for p in (target, clean):
            try: p.unlink()
            except Exception: pass
        meta = {'name': name, 'src': str(src), 'src_probe': probe(src), 'frames': N, 'fps': FPS, 'ss': 2.0,
                'target': [TW, TH], 'clean': [W, H], 'compress': cmeta,
                'raw_band_energy': bands,
                'target_mean': float(tgt.mean()), 'dec_mean': float(dec.mean()), 'clean_mean': float(cln.mean()),
                'dec_vs_clean_MAE_codes': float(np.abs(dec.astype(np.float32) - cln.astype(np.float32)).mean()),
                'elapsed_s': round(time.time() - t0, 1)}
        (d / 'meta.json').write_text(json.dumps(meta, indent=1))
        summary[name] = meta
        print(name, 'crf', cmeta['crf'], 'kbps', cmeta['kbps'], 'MAE', round(meta['dec_vs_clean_MAE_codes'], 3), 'elapsed', meta['elapsed_s'], flush=True)
    (ROOT / 'prep_summary.json').write_text(json.dumps(summary, indent=1))
    print('IQ003_PREP_DONE', flush=True)

if __name__ == '__main__':
    main()
