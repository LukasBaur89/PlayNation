import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq003_utils import DEV, W, H, TW, TH, resize_lanczos, to_dev_norm, psnr_codes, mae_codes, hf_error, grad_energy, halo_stats

ROOT = Path('/mnt/f/a64data/iq003')
CLIPS = ROOT / 'clips'
NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
BANDS = [(0.0, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5), (0.5, 0.6), (0.6, 0.71), (0.71, 1.0)]

def radial_bands_np(y):
    Hh, Ww = y.shape
    z = y.astype(np.float32) - float(y.mean())
    wy = np.hanning(Hh)[:, None]; wx = np.hanning(Ww)[None, :]
    F = np.fft.rfft2(z * wy * wx)
    P = F.real ** 2 + F.imag ** 2
    fy = np.fft.fftfreq(Hh)[:, None] * (Hh / 1080.0)
    fx = np.fft.rfftfreq(Ww)[None, :] * (Ww / 1920.0)
    r = np.sqrt(fx ** 2 + fy ** 2)
    tot = float(P.sum() + 1e-9)
    out = {}
    for a, b in BANDS:
        m = (r >= a) & (r < b)
        out[f'{a:.3f}-{b:.3f}'] = float(P[m].sum() / tot)
    return out

def radial_bands_t(x):
    # x: (H,W) torch normalized; returns band fractions
    Hh, Ww = x.shape
    z = x - x.mean()
    F = torch.fft.rfft2(z)
    P = F.real ** 2 + F.imag ** 2
    fy = torch.fft.fftfreq(Hh, device=x.device)[:, None] * (Hh / 1080.0)
    fx = torch.fft.rfftfreq(Ww, device=x.device)[None, :] * (Ww / 1920.0)
    r = torch.sqrt(fx ** 2 + fy ** 2)
    tot = float(P.sum() + 1e-9)
    out = {}
    for a, b in BANDS:
        m = (r >= a) & (r < b)
        out[f'{a:.3f}-{b:.3f}'] = float(P[m].sum() / tot)
    return out

def main():
    prep = json.loads((ROOT / 'prep_summary.json').read_text())
    clips = {}
    for name in NAMES:
        meta = prep[name]
        dec = np.load(CLIPS / name / 'dec.npy', mmap_mode='r')
        tgt = np.load(CLIPS / name / 'target.npy', mmap_mode='r')
        f = 6
        d = to_dev_norm(dec[f]); t = to_dev_norm(tgt[f])
        base = resize_lanczos(d, TH, TW)
        bands_base = radial_bands_t(base[0, 0])
        bands_tgt = radial_bands_t(t[0, 0])
        hf_b, hf_t = hf_error(base, t)
        raw = meta['raw_band_energy']
        def hf_frac(b): return sum(v for k, v in b.items() if k in ('0.500-0.600', '0.600-0.710', '0.710-1.000'))
        def hf_below(b): return b['0.375-0.500']
        comp = {
            'bits_per_pixel': None,
            'bitrate_kbps': meta['compress']['kbps'],
            'codec': meta['compress'].get('codec'), 'profile': meta['compress'].get('profile'), 'pix_fmt_sim': meta['compress'].get('pix_fmt'),
            'crf': meta['compress']['crf'],
            'dec_vs_clean_mae_codes': meta['dec_vs_clean_MAE_codes'],
            'band_ratio_dec_over_clean': {k: (raw['dec_1080'][k] / max(raw['clean_1080'][k], 1e-12)) for k in raw['clean_1080']},
            'hf_band_0.375_0.500_loss_pct': 100.0 * (1.0 - raw['dec_1080']['0.375-0.500'] / max(raw['clean_1080']['0.375-0.500'], 1e-12)),
        }
        row = {
            'frames': meta['frames'], 'fps': meta['fps'],
            'source_probe': meta['src_probe'],
            'band_energy_fractions': {
                'ref4k_3840': raw['ref4k_3840'], 'clean_1080': raw['clean_1080'], 'dec_1080': raw['dec_1080'],
                'target_2732': raw['target_2732'], 'baseline_lanczos_2732': bands_base,
            },
            'hf_above_0.5cyc_per_1080px': {
                'target_fraction_of_ac': hf_frac(bands_tgt),
                'baseline_fraction_of_ac': hf_frac(bands_base),
                'target_hf_rms_codes': hf_t, 'baseline_hf_err_rms_codes': hf_b,
                'baseline_hf_err_ratio_rel_target': hf_b / max(hf_t, 1e-9),
                'baseline_hf_capture_fraction': max(0.0, 1.0 - (hf_b / max(hf_t, 1e-9)) ** 2),
            },
            'spatial_baseline': {
                'psnr_db': psnr_codes(base, t), 'mae_codes': mae_codes(base, t),
                'grad_ratio_vs_target': grad_energy(base) / max(grad_energy(t), 1e-9),
                'halo_p95': halo_stats(base, t)['p95'],
            },
            'compression': comp,
        }
        clips[name] = row
        print('FREQ', name, 'psnr', round(row['spatial_baseline']['psnr_db'], 3),
              'targetHFfrac', round(row['hf_above_0.5cyc_per_1080px']['target_fraction_of_ac'], 5),
              'hf_err/target', round(row['hf_above_0.5cyc_per_1080px']['baseline_hf_err_ratio_rel_target'], 3),
              'hf_loss_pct', round(comp['hf_band_0.375_0.500_loss_pct'], 1), flush=True)

    def mean_field(path_fn):
        vals = [path_fn(clips[n]) for n in NAMES]
        return float(np.mean(vals))

    agg = {
        'mean_baseline_psnr_db': mean_field(lambda c: c['spatial_baseline']['psnr_db']),
        'mean_baseline_mae_codes': mean_field(lambda c: c['spatial_baseline']['mae_codes']),
        'mean_target_hf_fraction': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['target_fraction_of_ac']),
        'mean_baseline_hf_fraction': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['baseline_fraction_of_ac']),
        'mean_baseline_hf_err_rms_codes': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['baseline_hf_err_rms_codes']),
        'mean_target_hf_rms_codes': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['target_hf_rms_codes']),
        'mean_baseline_hf_err_ratio_rel_target': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['baseline_hf_err_ratio_rel_target']),
        'mean_baseline_hf_capture_fraction': mean_field(lambda c: c['hf_above_0.5cyc_per_1080px']['baseline_hf_capture_fraction']),
        'mean_compression_hf_loss_pct': mean_field(lambda c: c['compression']['hf_band_0.375_0.500_loss_pct']),
        'mean_bitrate_kbps': mean_field(lambda c: c['compression']['bitrate_kbps']),
        'mean_dec_mae_codes': mean_field(lambda c: c['compression']['dec_vs_clean_mae_codes']),
        'mean_grad_ratio': mean_field(lambda c: c['spatial_baseline']['grad_ratio_vs_target']),
    }
    out = {
        'audit': 'IQ-AUDIT-003',
        'title': 'Frequency & compression analysis of 4K reference, clean 1080p, degraded 1080p stream, display target 2732x1537 and Spatial/Lanczos baseline',
        'frequency_axis': 'cycles per 1080p luma pixel; 1080p Nyquist = 0.5, display target 2732x1537 Nyquist = 0.7115',
        'probe_source_quality': {n: clips[n]['source_probe'] for n in NAMES},
        'aggregate': agg,
        'clips': clips,
    }
    (ROOT / 'frequency_analysis.json').write_text(json.dumps(out, indent=1))
    print('FREQ_DONE', flush=True)

if __name__ == '__main__':
    main()
