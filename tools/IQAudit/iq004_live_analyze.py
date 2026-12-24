import json, time
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path('/mnt/f/a64data/iq004_live')
W, H = 2732, 1537
m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0
c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0

def lin_to_pq(lin1000):
    L = np.clip(lin1000 / 10.0, 0.0, 1.0)
    p = np.power(L, m1)
    return np.power((c1 + c2 * p) / (1.0 + c3 * p), m2)

def pq_to_lin(pq):
    p = np.clip(pq, 0.0, 1.0)
    pp = np.power(p, 1.0 / m2)
    num = np.maximum(pp - c1, 0.0)
    den = np.maximum(c2 - c3 * pp, 1e-12)
    return np.power(num / den, 1.0 / m1) * 10.0

def load_final16(p):
    a = np.fromfile(p, dtype='<f2', count=W * H * 4).reshape(H, W, 4)
    return a[..., :3].astype(np.float32)

def load_p010(tag):
    sm = json.loads((OUT / f'{tag}_shotmeta.json').read_text())
    pitch = sm['pitch']; cpitch = sm['cpitch']; w = sm['w']; h = sm['h']; ch = (h + 1) // 2; cw = w // 2  # 4:2:0 10-bit biplanar: chroma plane width = w/2 interleaved CbCr pairs -> cw samples per row?
    # plane1 rows have cpitch bytes; each row has cw Cb + cw Cr samples as 16-bit interleaved (2*cw uint16 = w uint16)
    yraw = np.fromfile(OUT / f'{tag}_shotY.raw', dtype='<u2').reshape(h, pitch // 2)[:, :w]
    craw = np.fromfile(OUT / f'{tag}_shotC.raw', dtype='<u2').reshape(ch, cpitch // 2)[:, :w]
    def dec(raw):
        mx = int(raw.max())
        if mx > 2000:
            return (raw >> 6).astype(np.float32)
        return raw.astype(np.float32)
    return dec(yraw), dec(craw), sm, int(yraw.max()), int(craw.max())

def hf_band_energy(y, cutoff=0.5):
    # y normalized PQ signal [0,1] at 2732x1537; frequency rel 1080p px
    z = y - y.mean()
    F = np.fft.rfft2(z.astype(np.float32))
    P = F.real ** 2 + F.imag ** 2
    fy = np.fft.fftfreq(H)[:, None] * (H / 1080.0)
    fx = np.fft.rfftfreq(W)[None, :] * (W / 1920.0)
    r = np.sqrt(fx * fx + fy * fy)
    tot = float(P.sum()) + 1e-12
    out = {}
    for a, b in [(0, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5), (0.5, 0.6), (0.6, 0.71), (0.71, 1.0)]:
        m = (r >= a) & (r < b)
        out[f'{a:.3f}-{b:.3f}'] = float(P[m].sum() / tot)
    out['hf_above_0.5'] = sum(out[k] for k in ('0.500-0.600', '0.600-0.710', '0.710-1.000'))
    return out, r

def grad_mag(y):
    gx = np.zeros_like(y); gy = np.zeros_like(y)
    gx[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2]); gy[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    return np.sqrt(gx * gx + gy * gy)

def main():
    t0 = time.time()
    res = {'files': {}}
    mf_rgb = load_final16(OUT / 'metalfx_final16.raw')
    ea_rgb = load_final16(OUT / 'easu_final16.raw')
    for nm, a in [('metalfx', mf_rgb), ('easu', ea_rgb)]:
        res['files'][nm] = {'final16_shape': [H, W, 3], 'min': float(a.min()), 'max': float(a.max()), 'mean_rgb_linear_1000nit': [float(a[..., i].mean()) for i in range(3)],
                            'nan': int(np.isnan(a).sum()), 'gt1_frac': float((a > 1.0).mean())}
    diff = ea_rgb - mf_rgb
    res['identical'] = bool(np.abs(diff).max() == 0)
    res['linear_diff'] = {'rms': float(np.sqrt((diff ** 2).mean())), 'mae': float(np.abs(diff).mean()), 'max': float(np.abs(diff).max()),
                          'psnr_db_lin_range1': float(10 * np.log10(1.0 / max(float((diff ** 2).mean()), 1e-12)))}
    mf_pq = lin_to_pq(mf_rgb); ea_pq = lin_to_pq(ea_rgb)
    diff_pq = (ea_pq - mf_pq) * 876.0
    res['pq_diff_codes'] = {'rms': float(np.sqrt((diff_pq ** 2).mean())), 'mae': float(np.abs(diff_pq).mean()), 'p95_abs': float(np.quantile(np.abs(diff_pq[::4, ::4]), 0.95)),
                            'psnr_db_vs_pq_range': float(10 * np.log10(1023.0 ** 2 / max(float((diff_pq ** 2).mean()), 1e-12)))}
    # luma Rec2020
    wl = np.array([0.2627, 0.6780, 0.0593], np.float32)
    mf_lin_y = mf_rgb @ wl; ea_lin_y = ea_rgb @ wl
    mf_pq_y = mf_pq @ wl; ea_pq_y = ea_pq @ wl  # code-domain luma approximation (linear-light luma then PQ)
    mf_pq_y_alt = lin_to_pq(mf_lin_y); ea_pq_y_alt = lin_to_pq(ea_lin_y)
    # use linear-luma PQ for frequency/edge metrics (true luminance)
    bands_mf, r = hf_band_energy(mf_pq_y_alt); bands_ea, _ = hf_band_energy(ea_pq_y_alt)
    res['band_energy_pq_luma'] = {'metalfx': bands_mf, 'easu': bands_ea}
    gm = grad_mag(mf_pq_y_alt * 876.0); ge = grad_mag(ea_pq_y_alt * 876.0)
    res['gradient'] = {'mean_grad_codes_metalfx': float(gm.mean()), 'mean_grad_codes_easu': float(ge.mean()), 'ratio_easu_over_metalfx': float(ge.mean() / max(gm.mean(), 1e-9)),
                       'p99_grad_metalfx': float(np.quantile(gm[::4, ::4], 0.99)), 'p99_grad_easu': float(np.quantile(ge[::4, ::4], 0.99))}
    # strong edge sharpness
    thr = float(np.quantile(gm[::4, ::4], 0.95)); mask = gm >= thr
    res['gradient']['edge_top5_ratio_easu_over_metalfx'] = float(ge[mask].mean() / max(gm[mask].mean(), 1e-9))
    # alignment test: integer shifts of EASU luma vs MetalFX luma (PQ code domain)
    a = (mf_pq_y_alt[80:-80, 80:-80] * 876.0).astype(np.float32); b = (ea_pq_y_alt * 876.0).astype(np.float32)
    best = None
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            bb = b[80 + dy:H - 80 + dy, 80 + dx:W - 80 + dx]
            mae = float(np.abs(bb - a).mean())
            if best is None or mae < best[0]: best = (mae, dy, dx)
    res['alignment_best_shift_easu_to_metalfx'] = {'best_mae_codes': best[0], 'dy': best[1], 'dx': best[2], 'mae_at_zero': float(np.abs(b[80:H - 80, 80:W - 80] - a).mean())}
    # chroma / P010
    y_mf, c_mf, sm_mf, rawmax_y, rawmax_c = load_p010('metalfx')
    y_ea, c_ea, sm_ea, ry2, rc2 = load_p010('easu')
    res['p010'] = {'shotmeta': sm_mf, 'raw_max_y': rawmax_y, 'raw_max_c': rawmax_c, 'y_range_metal': [float(y_mf.min()), float(y_mf.max())], 'y_range_easu': [float(y_ea.min()), float(y_ea.max())]}
    dy = y_ea - y_mf; dc = c_ea - c_mf
    res['p010_diff_codes'] = {'y_mae': float(np.abs(dy).mean()), 'y_rms': float(np.sqrt((dy ** 2).mean())), 'y_psnr_db': float(10 * np.log10(1023.0 ** 2 / max(float(((dy) ** 2).mean()), 1e-12))),
                              'c_mae': float(np.abs(dc).mean()), 'c_rms': float(np.sqrt((dc ** 2).mean())), 'c_psnr_db': float(10 * np.log10(1023.0 ** 2 / max(float((dc ** 2).mean()), 1e-12))),
                              'c_p95_abs': float(np.quantile(np.abs(dc[::2, ::2]), 0.95))}
    # chroma plane interleaved: even idx Cb, odd Cr? compare means
    cb_mf = c_mf[:, 0::2]; cr_mf = c_mf[:, 1::2]; cb_ea = c_ea[:, 0::2]; cr_ea = c_ea[:, 1::2]
    res['chroma_stats'] = {'cb_mean_metal': float(cb_mf.mean()), 'cb_mean_easu': float(cb_ea.mean()), 'cr_mean_metal': float(cr_mf.mean()), 'cr_mean_easu': float(cr_ea.mean()),
                           'cb_diff_mean': float((cb_ea - cb_mf).mean()), 'cr_diff_mean': float((cr_ea - cr_mf).mean()),
                           'cb_rms_diff': float(np.sqrt(((cb_ea - cb_mf) ** 2).mean())), 'cr_rms_diff': float(np.sqrt(((cr_ea - cr_mf) ** 2).mean()))}
    # color shifts in PQ RGB means
    res['color_pq_means_codes'] = {'metalfx_rgb': [float(mf_pq[..., i].mean() * 876.0 + 64.0) for i in range(3)], 'easu_rgb': [float(ea_pq[..., i].mean() * 876.0 + 64.0) for i in range(3)]}
    # saturation
    def sat(a):
        mx = a.max(axis=-1); mn = a.min(axis=-1)
        return float(((mx - mn) / np.maximum(mx, 1e-4)).mean())
    res['saturation_mean'] = {'metalfx': sat(mf_pq), 'easu': sat(ea_pq)}
    # save crops preview (display-referred approx: PQ code ^ (1/2.2))
    def to8(pq):
        return (np.clip(pq, 0, 1) ** (1 / 2.2) * 255.0).astype(np.uint8)
    m8 = to8(mf_pq); e8 = to8(ea_pq)
    crop = (420, 860, 420, 620)  # y,x,h,w
    y0, x0, hh, ww = crop
    gap = 6
    sheet = np.full((hh, ww * 2 + gap, 3), 20, np.uint8)
    sheet[:, :ww] = m8[y0:y0 + hh, x0:x0 + ww]; sheet[:, ww + gap:] = e8[y0:y0 + hh, x0:x0 + ww]
    Image.fromarray(sheet).save(OUT / 'live_metalfx_vs_easu_crop.png')
    # full frame downsized preview side by side
    im_m = Image.fromarray(m8).resize((1366, 768)); im_e = Image.fromarray(e8).resize((1366, 768))
    sh2 = Image.new('RGB', (1366 * 2 + 6, 768), (20, 20, 20)); sh2.paste(im_m, (0, 0)); sh2.paste(im_e, (1366 + 6, 0)); sh2.save(OUT / 'live_metalfx_vs_easu_full.jpg', quality=90)
    res['crops'] = ['live_metalfx_vs_easu_crop.png', 'live_metalfx_vs_easu_full.jpg']
    res['elapsed_s'] = round(time.time() - t0, 1)
    (OUT / 'live_compare.json').write_text(json.dumps(res, indent=1))
    print('LIVE_ANALYZE_DONE', json.dumps({k: res[k] for k in ['identical', 'linear_diff', 'pq_diff_codes', 'gradient', 'alignment_best_shift_easu_to_metalfx', 'p010_diff_codes', 'chroma_stats', 'color_pq_means_codes', 'saturation_mean', 'band_energy_pq_luma']}, indent=1)[:3000])

if __name__ == '__main__':
    main()
