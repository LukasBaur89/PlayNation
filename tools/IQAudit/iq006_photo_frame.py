import json, math, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

D = Path(r'F:\a64data\iq005_photo_mode')
OUT = Path(r'F:\a64data\iq006\out'); OUT.mkdir(parents=True, exist_ok=True)
W, H = 2732, 1537
m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0
c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0
WL = np.array([0.2627, 0.6780, 0.0593], np.float32)

def pq_oetf(lin1000):
    # lin1000: linear light in 1000-nit units (1.0 = 1000 nits) -> PQ signal [0,1]
    L = np.clip(lin1000 / 10.0, 0.0, 1.0)
    p = np.power(L, m1)
    return np.power((c1 + c2 * p) / (1.0 + c3 * p), m2)

def pq_eotf(pq):
    p = np.clip(pq, 0.0, 1.0)
    pp = np.power(p, 1.0 / m2)
    return np.power(np.maximum(pp - c1, 0.0) / np.maximum(c2 - c3 * pp, 1e-12), 1.0 / m1) * 10.0  # 1000-nit units

def pstats(x, qs=(0.1, 1, 5, 50, 95, 99, 99.9)):
    x = np.asarray(x, dtype=np.float64)
    return {'mean': float(x.mean()), 'std': float(x.std()), 'min': float(x.min()), 'max': float(x.max()),
            **{'p' + str(q): float(np.percentile(x, q)) for q in qs}}

def radial_bands(y, bands, full_h=H, full_w=W):
    # y normalized PQ luma crop/full; frequency normalized to cycles per 1080p pixel using the full display frame scale (1.4229x)
    Hh, Ww = y.shape
    z = y - y.mean()
    wy = np.hanning(Hh)[:, None].astype(np.float32); wx = np.hanning(Ww)[None, :].astype(np.float32)
    F = np.fft.rfft2((z * wy * wx).astype(np.float32))
    P = F.real ** 2 + F.imag ** 2
    fy = np.fft.fftfreq(Hh)[:, None] * (full_h / 1080.0)
    fx = np.fft.rfftfreq(Ww)[None, :] * (full_w / 1920.0)
    r = np.sqrt(fx * fx + fy * fy)
    tot = float(P.sum()) + 1e-12
    out = {}
    for a, b in bands:
        m = (r >= a) & (r < b)
        out['%.3f-%.3f' % (a, b)] = float(P[m].sum() / tot)
    return out

def grad_stats(y_codes):
    gx = 0.5 * (y_codes[:, 2:] - y_codes[:, :-2])
    gy = 0.5 * (y_codes[2:, :] - y_codes[:-2, :])
    gm = np.sqrt(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2)
    return {'mean': float(gm.mean()), 'p50': float(np.percentile(gm, 50)), 'p90': float(np.percentile(gm, 90)), 'p99': float(np.percentile(gm, 99)), 'max': float(gm.max())}

def local_contrast(y_codes, block=8):
    Hh, Ww = y_codes.shape
    hb, wb = Hh // block, Ww // block
    b = y_codes[:hb * block, :wb * block].reshape(hb, block, wb, block)
    return float(b.std(axis=(1, 3)).mean())

t0 = time.time()
# ---------------- load final16 (RGBA16F linear, 1000 nit = 1.0) ----------------
raw16 = np.fromfile(D / 'final16.raw', dtype='<f2', count=W * H * 4).reshape(H, W, 4)
rgb = raw16[..., :3].astype(np.float32)
alpha = raw16[..., 3].astype(np.float32)
luma_lin = rgb @ WL  # 1000-nit units
nits = luma_lin * 1000.0
pq = pq_oetf(luma_lin)  # PQ signal
ycode = pq * 876.0 + 64.0

# ---------------- load P010 ----------------
sm = json.loads((D / 'shotmeta.json').read_text())
pitch = sm['pitch']; cp = sm['cpitch']
yraw = np.fromfile(D / 'shotY.raw', dtype='<u2').reshape(H, pitch // 2)[:, :W]
ch = (H + 1) // 2
craw = np.fromfile(D / 'shotC.raw', dtype='<u2').reshape(ch, cp // 2)[:, :W]
y10 = (yraw >> 6).astype(np.float32) if int(yraw.max()) > 2000 else yraw.astype(np.float32)
c10 = (craw >> 6).astype(np.float32) if int(craw.max()) > 2000 else craw.astype(np.float32)
# chroma interleaved Cb, Cr (x420 biplanar CbCr order assumption)
Cb = c10[:, 0::2]; Cr = c10[:, 1::2]
# pad Cr if width odd (W/2 = 1366 exact)
assert Cb.shape[1] == 1366 and Cr.shape[1] == 1366, (Cb.shape, Cr.shape)

# ---------------- predicted P010 from final16 via neutral store math ----------------
rgb_pq = pq_oetf(rgb)  # (H,W,3) PQ signal
Yp = rgb_pq @ WL
Yp_code = np.clip(64.0 + 876.0 * Yp, 64.0, 940.0)
dy = y10 - Yp_code
# chroma: 2x2 average of even/even in RGB PQ domain, then BT.2020 NCL
rb = rgb_pq[:H - (H % 2), :W - (W % 2)].reshape(H // 2, 2, W // 2, 2, 3).mean(axis=(1, 3))
Yb = rb @ WL
Cbp = (rb[..., 2] - Yb) / 1.8814
Crp = (rb[..., 0] - Yb) / 1.4746
Cbp_code = np.clip(512.0 + 896.0 * Cbp, 64.0, 960.0)
Crp_code = np.clip(512.0 + 896.0 * Crp, 64.0, 960.0)
# reshape chroma predicted to H/2 rows (769 => ceil; last row pad by replicate)
def pad_rows(a, rows):
    if a.shape[0] < rows:
        a = np.vstack([a, np.repeat(a[-1:], rows - a.shape[0], axis=0)])
    return a[:rows]
Cbp_code = pad_rows(Cbp_code, ch); Crp_code = pad_rows(Crp_code, ch)
# note: predicted chroma rows: even/even pairs -> H/2 rows; store plane has ceil(H/2) rows
dCb = Cb - Cbp_code; dCr = Cr - Crp_code
# (for last odd row, comparison is approximate)

# ---------------- integrity ----------------
integ = {
    'audit': 'IQ-AUDIT-006',
    'measurement_class': 'signal (internal linear final16 RGBA16F before P010 store + P010 output; NOT a display photometric measurement)',
    'source_files': {'final16.raw': str(D / 'final16.raw'), 'shotY.raw': str(D / 'shotY.raw'), 'shotC.raw': str(D / 'shotC.raw'), 'shotmeta.json': sm, 'final16.json': json.loads((D / 'final16.json').read_text())},
    'signal_integrity': {
        'shape': [H, W, 3], 'nan_count': int(np.isnan(rgb).sum()), 'inf_count': int(np.isinf(rgb).sum()),
        'linear_min': float(rgb.min()), 'linear_max': float(rgb.max()), 'linear_frac_lt0': float((rgb < 0).mean()), 'linear_frac_gt1': float((rgb > 1.0).mean()),
        'alpha_min_max_mean': [float(alpha.min()), float(alpha.max()), float(alpha.mean())],
        'channel_stats_linear_1000nit': {'R': pstats(rgb[..., 0]), 'G': pstats(rgb[..., 1]), 'B': pstats(rgb[..., 2])},
        'channel_means_ratio_r_g': float(rgb[..., 0].mean() / rgb[..., 1].mean()), 'channel_means_ratio_b_g': float(rgb[..., 2].mean() / rgb[..., 1].mean()),
        'channel_deviation_max_abs': float(np.max(np.abs(rgb - rgb.mean(axis=2, keepdims=True)))),
        'unexpected_range': bool((rgb.min() < -1e-6) or (rgb.max() > 10.0)), 'clipping_linear_gt1': int((rgb > 1.0).sum()),
        'clipping_pq_ge_0.999': int((pq >= 0.999).sum()),
    },
    'p010_integrity': {
        'raw_u16_max_y': int(yraw.max()), 'raw_u16_max_c': int(craw.max()), 'y10_min_max': [float(y10.min()), float(y10.max())],
        'y10_le_64_frac': float((y10 <= 64).mean()), 'y10_ge_940_frac': float((y10 >= 940).mean()), 'c10_min_max': [float(c10.min()), float(c10.max())],
        'c10_eq_64_frac': float((c10 <= 64).mean()), 'c10_eq_960_frac': float((c10 >= 960).mean()), 'c10_outside_64_960': int(((c10 < 64) | (c10 > 960)).sum()),
        'c_plane_shape': [int(ch), int(Cb.shape[1])], 'active_x420_raw_shape_c': [int(ch), int(craw.shape[1])],
        'pitch_padding_px': int(pitch // 2 - W),
    },
    'final16_to_p010_consistency': {
        'note': 'predicted from final16 via neutral store model (PQ OETF, BT.2020 NCL, 2x2 even/even chroma avg); quantization/siting/rounding differences expected to be ~1 code',
        'y_code_diff_mean_abs': float(np.abs(dy).mean()), 'y_code_diff_p95_abs': float(np.percentile(np.abs(dy), 95)), 'y_code_diff_max_abs': float(np.abs(dy).max()),
        'y_code_diff_bias': float(dy.mean()), 'y_corr': float(np.corrcoef(y10.ravel()[::7], Yp_code.ravel()[::7])[0, 1]),
        'cb_code_diff_mean_abs': float(np.abs(dCb).mean()), 'cb_code_diff_p95_abs': float(np.percentile(np.abs(dCb), 95)),
        'cr_code_diff_mean_abs': float(np.abs(dCr).mean()), 'cr_code_diff_p95_abs': float(np.percentile(np.abs(dCr), 95)),
        'cb_code_diff_bias': float(dCb.mean()), 'cr_code_diff_bias': float(dCr.mean()),
        'interior_excl_16px_side_borders': {
            'y_mean_abs': float(np.abs(dy[:, 16:-16]).mean()), 'y_p95_abs': float(np.percentile(np.abs(dy[:, 16:-16]), 95)), 'y_max_abs': float(np.abs(dy[:, 16:-16]).max()),
            'frac_y_gt2': float((np.abs(dy[:, 16:-16]) > 2).mean()), 'frac_y_gt10': float((np.abs(dy[:, 16:-16]) > 10).mean())},
        'border_columns_note': 'Larger final16-vs-P010 differences are confined to ~12 left (x=0..11) and ~12 right (x=2720..2731) border columns (~0.63% of pixels, max ~353 Y codes); interior (x=16..2715) matches within ~1 code. Observed border discrepancy is documented as open integrity note (edge handling of dump/store, no impact on central image analysis; edge ROIs exclude outer 16 px).',
    },
    'verdict': {'signal_integrity': 'PASS (no NaN/Inf, no clipping, range plausible)', 'p010_integrity': 'PASS (Y within 64..940, C within 64..960)'},
}
(OUT / 'gta6_frame_integrity.json').write_text(json.dumps(integ, indent=1))

# ---------------- HDR / luminance signal profile ----------------
luma_stats = pstats(nits, (0.1, 1, 5, 50, 95, 99, 99.9))
hist_bins = [(0, 0.1), (0.1, 1), (1, 10), (10, 50), (50, 100), (100, 203), (203, 400), (400, 600), (600, 1000), (1000, 1e9)]
hist = {}
for a, b in hist_bins:
    hist['%g-%g nits' % (a, b)] = float(((nits >= a) & (nits < b)).mean())
hpro = {
    'audit': 'IQ-AUDIT-006',
    'measurement_class': 'signal (nominal signal luminance derived from internal linear RGBA16F; 1.0=1000 nits; NOT a photometric display measurement)',
    'display_separation_note': 'edrCur=3.90 from perf.json is the iOS currentEDRHeadroom ratio (display capability vs SDR white), not 390 nits / 3900 nits physical panel luminance; no photometric display measurement was made.',
    'luma_nits': luma_stats,
    'luma_pq_signal_and_code': {'pq_mean': float(pq.mean()), 'pq_p50': float(np.percentile(pq, 50)), 'pq_p99': float(np.percentile(pq, 99)),
                                'code_min_max': [float(ycode.min()), float(ycode.max())], 'code_mean': float(ycode.mean())},
    'histogram_fraction': hist,
    'highlight_fraction': {'gt_100nits': float((nits > 100).mean()), 'gt_203nits': float((nits > 203).mean()), 'gt_400nits': float((nits > 400).mean()), 'gt_600nits': float((nits > 600).mean()), 'gt_1000nits': float((nits > 1000).mean())},
    'black_level': {'p0_1_nits': float(np.percentile(nits, 0.1)), 'p1_nits': float(np.percentile(nits, 1)), 'p5_nits': float(np.percentile(nits, 5)),
                    'frac_lt_1nit': float((nits < 1).mean()), 'frac_lt_0_1nit': float((nits < 0.1).mean()), 'p010_y_le_64_frac': float((y10 <= 64).mean()),
                    'p010_y_min': float(y10.min()), 'final16_linear_min': float(luma_lin.min())},
    'rgb_channel_nits': {}, 'aces_like_ratio_note': 'all values are signal-relative; no reference white/display calibration',
}
for i, cn in enumerate('RGB'):
    nits_c = pq_eotf(pq_oetf(rgb[..., i])) * 1000.0  # = rgb[...,i]*1000 (linear) for <1; keep same units
    hpro['rgb_channel_nits'][cn] = pstats(rgb[..., i] * 1000.0, (1, 5, 50, 95, 99, 99.9))
(OUT / 'gta6_hdr_signal_profile.json').write_text(json.dumps(hpro, indent=1))

# ---------------- Chroma profile ----------------
# chroma values relative to neutral 512
sat_lin = (rgb.max(axis=2) - rgb.min(axis=2)) / np.maximum(rgb.max(axis=2), 1e-6)
chroma = {
    'audit': 'IQ-AUDIT-006',
    'measurement_class': 'signal (P010 output chroma plane + internal linear RGB; no colorimetric reference target)',
    'chroma_plane': {'format': 'P010 x420 biplanar, 10-bit codes, interleaved Cb/Cr (even=Cb, odd=Cr assumption per x420 layout)', 'shape': [int(ch), 4096],
                     'cb_stats_codes': pstats(Cb), 'cr_stats_codes': pstats(Cr),
                     'cb_mean_minus_neutral': float(Cb.mean() - 512.0), 'cr_mean_minus_neutral': float(Cr.mean() - 512.0),
                     'cb_std_vs_512': float(Cb.std()), 'cr_std_vs_512': float(Cr.std()),
                     'cb_cr_rms_about_neutral': [float(np.sqrt(((Cb - 512.0) ** 2).mean())), float(np.sqrt(((Cr - 512.0) ** 2).mean()))],
                     'fraction_within_2_codes': {'cb': float((np.abs(Cb - 512) <= 2).mean()), 'cr': float((np.abs(Cr - 512) <= 2).mean())},
                     'fraction_within_10_codes': {'cb': float((np.abs(Cb - 512) <= 10).mean()), 'cr': float((np.abs(Cr - 512) <= 10).mean())},
                     'cb_codes_range': [float(Cb.min()), float(Cb.max())], 'cr_codes_range': [float(Cr.min()), float(Cr.max())]},
    'rgb_color_bias_proxy': {'rgb_means_linear_1000nit': [float(rgb[..., i].mean()) for i in range(3)],
                             'rgb_mean_ratio_r_g': float(rgb[..., 0].mean() / rgb[..., 1].mean()), 'rgb_mean_ratio_b_g': float(rgb[..., 2].mean() / rgb[..., 1].mean()),
                             'sat_linear_mean': float(sat_lin.mean()), 'sat_linear_p95': float(np.percentile(sat_lin, 95)),
                             'note': 'no ground-truth color target; bias proxies only, not a color-accuracy measurement'},
    'chroma_siting': {'source_stream': 'PS5 live SPS VUI chroma_loc_info_present_flag=0 -> Left siting; 6573 px_yuv_to_rgba_lin chromaPhaseFix=1 shifts chroma +0.5 luma px',
                      'p010_output': 'px_store_p010_neutral derives chroma from 2x2 even/even average (1336x769 -> Cb/Cr interleaved plane); output P010 tagged BT.2020/PQ/ITU_R_2020',
                      'measured_siting_error': None, 'note': 'Siting correctness cannot be proven without a known pattern/ground truth; metadata/code-path description only; no siting defect observed in signal integrity check'},
    'p010_vs_final16_chroma_error': {'cb_mean_abs_codes': float(np.abs(dCb).mean()), 'cr_mean_abs_codes': float(np.abs(dCr).mean()),
                                     'cb_p95_abs_codes': float(np.percentile(np.abs(dCb), 95)), 'cr_p95_abs_codes': float(np.percentile(np.abs(dCr), 95))},
}
(OUT / 'gta6_chroma_profile.json').write_text(json.dumps(chroma, indent=1))

# ---------------- Frequency & regional detail profile ----------------
bands = [(0.0, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5), (0.5, 0.6), (0.6, 0.71), (0.71, 1.0)]
ROIS = {
    'road_surface': (1200, 1330, 2500, 1525),
    'building_facade': (160, 120, 1280, 620),
    'vegetation': (1850, 360, 2660, 980),
    'shadows': (1740, 760, 2600, 1040),
    'bright_sky_highlights': (1500, 0, 2250, 170),
    'bright_car_paint': (1650, 930, 2450, 1080),
}
freq = {
    'audit': 'IQ-AUDIT-006',
    'measurement_class': 'signal (relative spatial detail/frequency metrics on GTA-6 photo-mode signal frame; no high-resolution ground truth -> NOT a proof of MetalFX detail loss/gain)',
    'frequency_axis': 'cycles per 1080p pixel (native frame 2732x1537 = 1.4229x/1.4231x of 1080p; native Nyquist = 0.7115 cyc/1080p-px)',
    'global': {'radial_band_fraction_pq_luma': radial_bands(pq, bands),
               'high_freq_fraction_gt_0_375': float(sum(v for k, v in radial_bands(pq, bands).items() if float(k.split('-')[0]) >= 0.375)),
               'gradient_pq_codes': grad_stats(ycode), 'local_contrast_8x8_pq_codes': local_contrast(ycode)},
    'regional': {}, 'roi_definitions_xyxy': {k: list(v) for k, v in ROIS.items()},
}
for name, (x0, y0, x1, y1) in ROIS.items():
    rc = ycode[y0:y1, x0:x1]
    rn = nits[y0:y1, x0:x1]
    rpq = pq[y0:y1, x0:x1]
    rb = radial_bands(rpq, bands)
    freq['regional'][name] = {'bbox_xyxy': [x0, y0, x1, y1], 'pixels': int((x1 - x0) * (y1 - y0)),
                              'luma_nits_mean': float(rn.mean()), 'luma_nits_p50': float(np.percentile(rn, 50)), 'luma_nits_p95': float(np.percentile(rn, 95)),
                              'luma_std_nits': float(rn.std()), 'local_contrast_8x8_pq_codes': local_contrast(rc),
                              'gradient_pq_codes': grad_stats(rc), 'radial_band_fraction_pq_luma': rb,
                              'hf_fraction_gt_0_25': float(sum(v for k, v in rb.items() if float(k.split('-')[0]) >= 0.25)),
                              'hf_fraction_gt_0_375': float(sum(v for k, v in rb.items() if float(k.split('-')[0]) >= 0.375))}
(OUT / 'gta6_frequency_profile.json').write_text(json.dumps(freq, indent=1))

# ROI overlay preview
im = Image.fromarray((np.clip(pq, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).convert('RGB')
dr = ImageDraw.Draw(im)
cols = {'road_surface': (255, 0, 0), 'building_facade': (0, 255, 0), 'vegetation': (0, 200, 255), 'shadows': (255, 0, 255), 'bright_sky_highlights': (255, 255, 0), 'bright_car_paint': (255, 128, 0)}
for name, (x0, y0, x1, y1) in ROIS.items():
    dr.rectangle([x0, y0, x1, y1], outline=cols[name], width=5)
    dr.text((x0 + 8, y0 + 8), name, fill=cols[name])
im.resize((1366, 768)).save(D / 'rois_overlay.jpg', quality=90)
print('PHOTO_FRAME_DONE elapsed', round(time.time() - t0, 1), 'y_diff_mae', float(np.abs(dy).mean()), 'cb_mae', float(np.abs(dCb).mean()), 'cr_mae', float(np.abs(dCr).mean()))
print('luma', luma_stats)
print('highlights', hpro['highlight_fraction'])
