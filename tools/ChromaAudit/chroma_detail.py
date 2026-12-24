import sys, json
sys.path.insert(0, '/mnt/e/pxplay/work')
import numpy as np
import chroma_eval as ce

OUT = ce.ROOT
res = {}

# ---- 1) weight-collapse analysis of the bilateral filter on every clip (left stream, frame 0) ----
def collapse_stats(name):
    d = OUT / name
    Yd, Cbd, Crd = ce.read_yuv420(d / 'dec_left.yuv', 3)[0]
    ty_vch, _ = ce.bilateral5(Cbd, Crd, Yd, ce.gx / 2.0 - 0.25, ce.gy / 2.0 - 0.25, 0.0, 0.0)
    # recompute wsum exactly
    tx = ce.gx / 2.0 - 0.25; ty = ce.gy / 2.0 - 0.25
    yc = ce.bilinear_grid(Yd, ce.gx, ce.gy).astype(np.float32)
    wsum = np.zeros((ce.H, ce.W), np.float32)
    for dx in (-0.25, 0.25):
        for dy in (-0.25, 0.25):
            yy = ce.bilinear_grid(Yd, ce.gx + 2 * dx, ce.gy + 2 * dy).astype(np.float32)
            dd = (yy - yc) / np.float32(1023.984375)
            wsum += np.exp(-(dd * dd) / np.float32(0.0015))
    return {'n': int(wsum.size), 'frac_wsum_lt_1e-4': float((wsum < 1e-4).mean()), 'frac_wsum_lt_1e-3': float((wsum < 1e-3).mean()),
            'frac_wsum_lt_1e-2': float((wsum < 1e-2).mean()), 'wsum_min': float(wsum.min()), 'wsum_p001': float(np.percentile(wsum, 0.01)),
            'wsum_median': float(np.median(wsum))}

for name in ['hud_chart', 'ugc_concert', 'flowers', 'meridian', 'sparks', 'dvb_harbor']:
    if (OUT / name / 'meta.json').exists():
        res['collapse_' + name] = collapse_stats(name)
        print('collapse', name, res['collapse_' + name], flush=True)

# ---- 2) hud_chart detail: exclude Nyquist bars (rows 788..892), regional metrics, shift on excluded mask ----
name = 'hud_chart'; d = OUT / name
ty = np.load(d / 'truth_y.npy')[0]; tcb = np.load(d / 'truth_cb.npy')[0]; tcr = np.load(d / 'truth_cr.npy')[0]
rgb_truth = ce.yuv_to_rgb_codes(ty, tcb, tcr)
variants = ['bilinear_center', 'bilinear_left', 'lanczos3_center', 'lanczos3_left', 'bilateral_current', 'bilateral_left_all', 'bilateral_left_chromaonly']
regions = {
    'all_no_bars': (0, 0, ce.W, ce.H),
    'bigtext': (55, 35, 880, 140),
    'midtext': (55, 135, 800, 110),
    'hudtext': (55, 215, 700, 90),
    'smalltext': (55, 290, 900, 40),
    'vlines': (80, 345, 520, 265),
    'diagonals': (1000, 350, 820, 300),
    'hudbars': (1000, 640, 850, 40),
    'smalltext_lines': (90, 895, 1000, 120),
}
def shift_masked(rec, truth, y0, y1):
    r = rec[y0:y1, 10:-10]; t = truth[y0:y1, 10:-10]
    g = (truth[y0:y1, 11:-9] - truth[y0:y1, 9:-11]) * 0.5
    ag = np.abs(g); pos = ag[ag > 1.0]
    if pos.size == 0: return float('nan')
    thr = float(np.percentile(pos, 95.0)); m = ag >= thr
    return -float(np.sum((r[m] - t[m]) * g[m]) / max(np.sum(g[m] * g[m]), 1e-9))

for stream in ('left', 'center'):
    Yd, Cbd, Crd = ce.read_yuv420(d / ('dec_%s.yuv' % stream), 3)[0]
    recs = {v: ce.reconstruct(v, Yd, Cbd, Crd) for v in variants}
    rgbs = {v: ce.yuv_to_rgb_codes(Yd, *recs[v]) for v in variants}
    rgbs_t = {v: ce.yuv_to_rgb_codes(ty, *recs[v]) for v in variants}
    sres = {}
    for v in variants:
        rcb, rcr = recs[v]
        m_ok = np.ones((ce.H, ce.W), bool); m_ok[:8] = False; m_ok[-8:] = False; m_ok[:, :8] = False; m_ok[:, -8:] = False; m_ok[788:892, :] = False
        ecb = (rcb - tcb)[m_ok]; ecr = (rcr - tcr)[m_ok]
        sres[v] = {
            'chroma_mae_nobars': float((np.abs(ecb).mean() + np.abs(ecr).mean()) / 2),
            'chroma_psnr_nobars': float(ce.psnr(float((ecb * ecb).mean() + (ecr * ecr).mean()) / 2)),
            'chroma_p99_nobars': float(np.percentile(np.maximum(np.abs(ecb), np.abs(ecr)), 99)),
            'chroma_maxerr_nobars': float(np.maximum(np.abs(ecb), np.abs(ecr)).max()),
            'shift_text_px': shift_masked(rcb, tcb, 35, 360),
            'rgbc_mae_nobars': float(np.abs(rgbs_t[v] - rgb_truth)[m_ok].mean()),
            'rgbc_psnr_nobars': float(ce.psnr(float(((rgbs_t[v] - rgb_truth)[m_ok] ** 2).mean()))),
            'rgb_mae_nobars': float(np.abs(rgbs[v] - rgb_truth)[m_ok].mean()),
        }
        for rn, (x, y, w, h) in regions.items():
            rr = np.zeros((ce.H, ce.W), bool); rr[y:y + h, x:x + w] = True; rr[788:892, :] = False
            sres[v]['reg_' + rn + '_rgb_mae'] = float(np.abs(rgbs[v] - rgb_truth)[rr].mean())
            sres[v]['reg_' + rn + '_rgbc_mae'] = float(np.abs(rgbs_t[v] - rgb_truth)[rr].mean())
            sres[v]['reg_' + rn + '_cmae'] = float((np.abs(rcb - tcb)[rr].mean() + np.abs(rcr - tcr)[rr].mean()) / 2)
    res['hud_detail_' + stream] = sres
    print('hud', stream, {v: {'cMAE': round(sres[v]['chroma_mae_nobars'], 3), 'cPSNR': round(sres[v]['chroma_psnr_nobars'], 2), 'cP99': round(sres[v]['chroma_p99_nobars'], 2), 'cMax': round(sres[v]['chroma_maxerr_nobars'], 1), 'shift': round(sres[v]['shift_text_px'], 3), 'rgbcMAE': round(sres[v]['rgbc_mae_nobars'], 3), 'rgbcPSNR': round(sres[v]['rgbc_psnr_nobars'], 2)} for v in variants}, flush=True)

(OUT / 'detail_results.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print('DETAIL_DONE', flush=True)
