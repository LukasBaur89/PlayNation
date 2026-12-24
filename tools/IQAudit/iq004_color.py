import json, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq004_easu import easu_rgb
from iq003_utils import resize_lanczos

FF = '/usr/bin/ffmpeg'
RAW = Path('/mnt/f/a64data/raw/new_sources/live_hdr/refs')
TMP = Path('/mnt/f/a64data/iq004_color'); TMP.mkdir(exist_ok=True)
OUT = Path('/mnt/f/a64data/iq003/iq004')
CROPS = OUT / 'crops'; CROPS.mkdir(parents=True, exist_ok=True)
DEV = torch.device('cuda')
TW, TH, W, H = 2732, 1537, 1920, 1080

CLIPS = {
    'Flowers': {'crf': 17.0, 'crop': (300, 620, 420, 620)},
    'Porsche': {'crf': 10.88, 'crop': (330, 720, 420, 620)},
}
FRAMES = [0, 3, 6, 9]

m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0
c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0

def pq_eotf(pq):
    p = pq.clamp(0, 1.0)
    pp = p.pow(1.0 / m2)
    num = (pp - c1).clamp_min(0.0)
    den = (c2 - c3 * pp).clamp_min(1e-12)
    return (num / den).pow(1.0 / m1) * 10.0  # 1000-nit units

def pq_oetf(lin):
    L = (lin.clamp_min(0.0) / 10.0).clamp(0.0, 1.0)
    pp = L.pow(m1)
    return ((c1 + c2 * pp) / (1.0 + c3 * pp)).pow(m2)

def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[-1000:])

def prep_clip(name, crf):
    d = TMP / name
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    src = RAW / f'4k_ref_{name}.mp4'
    n = 12
    # target RGB48 PQ full range at 2732x1537
    run([FF, '-y', '-v', 'error', '-ss', '2.0', '-i', str(src), '-vf',
         'fps=30,scale=2732:1537:flags=lanczos:in_color_matrix=bt2020:in_range=limited:out_range=full,format=rgb48le',
         '-frames:v', str(n), '-f', 'rawvideo', str(d / 'target_rgb48.raw')])
    # clean 1080p yuv420p10le (with real chroma)
    run([FF, '-y', '-v', 'error', '-ss', '2.0', '-i', str(src), '-vf',
         'fps=30,scale=1920:1080:flags=lanczos,format=yuv420p10le',
         '-frames:v', str(n), '-f', 'rawvideo', str(d / 'clean.yuv')])
    hevc = d / 'stream.hevc'
    run([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', '30',
         '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv',
         '-i', str(d / 'clean.yuv'), '-frames:v', str(n), '-c:v', 'libx265', '-preset', 'medium', '-crf', f'{crf:.2f}',
         '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
         '-pix_fmt', 'yuv420p10le', str(hevc)])
    sz = hevc.stat().st_size
    run([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(d / 'dec.yuv')])
    return d, {'bytes': sz, 'kbps': round(sz * 8 * 30 / n / 1000, 1), 'crf': crf}

def load_rgb_target(d, f):
    path = d / 'target_rgb48.raw'
    frame_bytes = TW * TH * 3 * 2
    off = f * frame_bytes
    a = np.memmap(path, dtype='<u2', mode='r', offset=off, shape=(TH, TW, 3))
    return (a.astype(np.float32) / 65535.0).transpose(2, 0, 1)  # RGB PQ normalized, 3,H,W

def load_dec_rgb(d, f):
    path = d / 'dec.yuv'
    ybytes = W * H * 2; cbytes = (W // 2) * (H // 2) * 2
    fr = ybytes + 2 * cbytes
    with open(path, 'rb') as fh:
        fh.seek(f * fr)
        y = np.frombuffer(fh.read(ybytes), dtype='<u2').reshape(H, W).astype(np.float32)
        cb = np.frombuffer(fh.read(cbytes), dtype='<u2').reshape(H // 2, W // 2).astype(np.float32)
        cr = np.frombuffer(fh.read(cbytes), dtype='<u2').reshape(H // 2, W // 2).astype(np.float32)
    yn = (y - 64.0) / 876.0
    cbn = (cb - 512.0) / 896.0
    crn = (cr - 512.0) / 896.0
    cb_up = F.interpolate(torch.from_numpy(cbn)[None, None].to(DEV), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
    cr_up = F.interpolate(torch.from_numpy(crn)[None, None].to(DEV), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
    yt = torch.from_numpy(yn).to(DEV)
    r = yt + 1.4746 * cr_up
    g = yt - 0.1646 * cb_up - 0.5714 * cr_up
    b = yt + 1.8814 * cb_up
    return torch.stack([r, g, b], 0).clamp(0, 1)

def color_metrics(out, tgt, base=None):
    # out, tgt: (3,H,W) PQ RGB normalized; report luma/chroma/RGB + HDR highlight stats
    def ycc(x):
        Y = 0.2627 * x[0] + 0.6780 * x[1] + 0.0593 * x[2]
        Cb = (x[2] - Y) / 1.8814
        Cr = (x[0] - Y) / 1.4746
        return Y, Cb, Cr
    Yo, Cbo, Cro = ycc(out); Yt, Cbt, Crt = ycc(tgt)
    def psnr(a, b, peak=1.0):
        mse = float(((a - b) ** 2).mean()); return float(10 * np.log10(peak ** 2 / max(mse, 1e-12)))
    d = {
        'psnr_luma_db': psnr(Yo, Yt), 'mae_luma_codes': float((Yo - Yt).abs().mean() * 876.0),
        'psnr_cb_db': psnr(Cbo, Cbt), 'psnr_cr_db': psnr(Cro, Crt),
        'cb_rms_codes': float(torch.sqrt(((Cbo - Cbt) ** 2).mean()) * 896.0), 'cr_rms_codes': float(torch.sqrt(((Cro - Crt) ** 2).mean()) * 896.0),
        'cb_bias_codes': float((Cbo - Cbt).mean() * 896.0), 'cr_bias_codes': float((Cro - Crt).mean() * 896.0),
        'rgb_psnr_db': [psnr(out[i], tgt[i]) for i in range(3)],
        'rgb_mae_codes': [float((out[i] - tgt[i]).abs().mean() * 876.0) for i in range(3)],
        'chroma_mag_ratio': float(torch.sqrt(Cbo ** 2 + Cro ** 2).mean() / torch.sqrt(Cbt ** 2 + Crt ** 2).mean().clamp_min(1e-9)),
    }
    # horizon/linear highlight stats
    Lo = pq_eotf(out); Lt = pq_eotf(tgt)
    lw = torch.tensor([0.2627, 0.6780, 0.0593], device=out.device)[:, None, None]
    Yo_lin = (Lo * lw).sum(0) * 1000.0; Yt_lin = (Lt * lw).sum(0) * 1000.0
    d['linear_luma_mean_nits'] = float(Yo_lin.mean()); d['linear_luma_mean_nits_target'] = float(Yt_lin.mean())
    d['linear_luma_ratio'] = float(Yo_lin.mean() / Yt_lin.mean().clamp_min(1e-9))
    for thr in (203.0, 400.0):
        mt = Yt_lin > thr
        frac_t = float(mt.float().mean())
        d[f'frac_gt_{int(thr)}nits_target'] = frac_t
        if frac_t > 1e-5:
            d[f'hl_psnr_luma_db_gt_{int(thr)}'] = psnr(Yo[mt], Yt[mt], peak=1.0)
            d[f'hl_mae_luma_codes_gt_{int(thr)}'] = float((Yo[mt] - Yt[mt]).abs().mean() * 876.0)
            d[f'hl_chroma_bias_cb_cr_gt_{int(thr)}'] = [float((Cbo[mt] - Cbt[mt]).mean() * 896.0), float((Cro[mt] - Crt[mt]).mean() * 896.0)]
        else:
            d[f'hl_psnr_luma_db_gt_{int(thr)}'] = None
    d['frac_pq_clip_out'] = float((out > 0.999).float().mean()); d['frac_pq_clip_target'] = float((tgt > 0.999).float().mean())
    d['max_nits_out'] = float((Lo.max(0).values * lw[0, 0, 0] + Lo.max(0).values * 0 + Lo.max(0).values * 0).max()) if False else float((pq_eotf(out).max() * 1000.0))
    return d

def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else list(CLIPS.keys())
    results = {}
    for name in only:
        t0 = time.time()
        info = CLIPS[name]
        d, enc = prep_clip(name, info['crf'])
        print('COLOR_PREP', name, enc, flush=True)
        per_method = {'lanczos': [], 'easu_pq': [], 'easu_lin': []}
        save_fr = None
        for f in FRAMES:
            tgt = torch.from_numpy(np.ascontiguousarray(load_rgb_target(d, f))).to(DEV)  # 3,H,W
            dec = load_dec_rgb(d, f)  # 3,1080,1920
            base = resize_lanczos(dec[None], TH, TW)[0].clamp(0, 1)
            epq = easu_rgb(dec, TW, TH).clamp(0, 1)
            lin_in = pq_eotf(dec)
            elin_lin = easu_rgb(lin_in, TW, TH).clamp(min=0.0)
            elin = pq_oetf(elin_lin)
            per_method['lanczos'].append(color_metrics(base, tgt))
            per_method['easu_pq'].append(color_metrics(epq, tgt))
            per_method['easu_lin'].append(color_metrics(elin, tgt))
            if f == 6:
                save_fr = {'t': tgt, 'lanczos': base, 'easu_pq': epq, 'easu_lin': elin}
            print('COLOR_FRAME', name, f, 'baseY', round(per_method['lanczos'][-1]['psnr_luma_db'], 3), 'pqY', round(per_method['easu_pq'][-1]['psnr_luma_db'], 3), 'linY', round(per_method['easu_lin'][-1]['psnr_luma_db'], 3), flush=True)
        agg = {}
        for m in per_method:
            agg[m] = {}
            keys = per_method[m][0].keys()
            for k in keys:
                v0 = per_method[m][0][k]
                if isinstance(v0, list):
                    agg[m][k] = [float(np.mean([r[k][i] for r in per_method[m]])) for i in range(len(v0))]
                elif v0 is None:
                    agg[m][k] = None
                else:
                    agg[m][k] = float(np.mean([r[k] for r in per_method[m]]))
        for m in ('easu_pq', 'easu_lin'):
            agg[m]['psnr_luma_gain_vs_lanczos_db'] = agg[m]['psnr_luma_db'] - agg['lanczos']['psnr_luma_db']
            agg[m]['cb_rms_ratio_vs_lanczos'] = agg[m]['cb_rms_codes'] / max(agg['lanczos']['cb_rms_codes'], 1e-9)
            agg[m]['cr_rms_ratio_vs_lanczos'] = agg[m]['cr_rms_codes'] / max(agg['lanczos']['cr_rms_codes'], 1e-9)
        # save crop (display preview gamma 2.2 of PQ code)
        def to8(x):
            v = x.detach().cpu().numpy().transpose(1, 2, 0)
            return (np.clip(v, 0, 1) ** (1 / 2.2) * 255.0).astype(np.uint8)
        y0, x0, hh, ww = info['crop']; gap = 6
        panels = [to8(save_fr[k]) for k in ('t', 'lanczos', 'easu_pq', 'easu_lin')]
        sheet = np.full((hh, ww * 4 + gap * 3, 3), 20, np.uint8)
        for i, p in enumerate(panels):
            sheet[:, i * (ww + gap):i * (ww + gap) + ww] = p[y0:y0 + hh, x0:x0 + ww]
        Image.fromarray(sheet).save(CROPS / f'color_{name}_f6.png')
        results[name] = {'encode': enc, 'frames': FRAMES, 'methods': agg, 'crop_panels': 'target | lanczos | easu_pq | easu_lin', 'elapsed_s': round(time.time() - t0, 1)}
        shutil.rmtree(d, ignore_errors=True)
        (OUT / f'color_{name}.json').write_text(json.dumps(results[name], indent=1))
        print('COLOR_DONE', name, json.dumps({m: {k: round(v, 4) if isinstance(v, float) else v for k, v in agg[m].items() if k in ('psnr_luma_db', 'psnr_y' if False else 'psnr_luma_db', 'psnr_cb_db', 'psnr_cr_db', 'cb_rms_codes', 'cr_rms_codes', 'chroma_mag_ratio', 'linear_luma_ratio', 'psnr_luma_gain_vs_lanczos_db', 'hl_psnr_luma_db_gt_203')} for m in agg}), flush=True)
    (OUT / 'color_all.json').write_text(json.dumps(results, indent=1))
    print('COLOR_ALL_DONE', flush=True)

if __name__ == '__main__':
    main()
