import json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq003_utils import (DEV, TH, TW, resize_lanczos, to_dev_norm, psnr_codes, mae_codes, hf_error,
                         halo_stats, grad_energy)
from iq004_easu import easu_gray

ROOT = Path('/mnt/f/a64data/iq003')
CLIPS = ROOT / 'clips'
NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
TRAIN = ['Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework']
VAL = ['Daylight1']
TEST = ['Flowers', 'Porsche']

m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0
c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0

def pq_eotf_1000(pq):
    # pq: normalized PQ signal [0,1]; returns linear light in 1000-nit units (1.0 = 1000 nits)
    p = pq.clamp(0, 1.0)
    p_pow = p.pow(1.0 / m2)
    num = (p_pow - c1).clamp_min(0.0)
    den = (c2 - c3 * p_pow).clamp_min(1e-12)
    L10000 = (num / den).pow(1.0 / m1)  # 0..1 = 10000 nits
    return L10000 * 10.0

def pq_oetf_1000(lin1000):
    L = (lin1000.clamp_min(0.0) / 10.0).clamp(0.0, 1.0)
    p_pow = L.pow(m1)
    return ((c1 + c2 * p_pow) / (1.0 + c3 * p_pow)).pow(m2)

def edge_metrics(out, tgt):
    # gradient magnitude on strong edges of target
    def grad(x):
        gx = torch.zeros_like(x); gy = torch.zeros_like(x)
        gx[:, :, :, 1:-1] = (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5
        gy[:, :, 1:-1, :] = (x[:, :, 2:, :] - x[:, :, :-2, :]) * 0.5
        return torch.sqrt(gx * gx + gy * gy)
    gt = grad(tgt); go = grad(out)
    thr = torch.quantile(gt.flatten()[:2_000_000], 0.90)
    m = gt >= thr
    return {'edge_grad_out': float(go[m].mean() * 876.0), 'edge_grad_tgt': float(gt[m].mean() * 876.0),
            'edge_sharpness_ratio': float(go[m].mean() / gt[m].mean().clamp_min(1e-9)),
            'grad_energy_total': float(go.mean() * 876.0)}

def metrics(out, tgt, base_info=None):
    hf, hft = hf_error(out, tgt)
    hs = halo_stats(out, tgt)
    em = edge_metrics(out, tgt)
    d = {'psnr_db': psnr_codes(out, tgt), 'mae_codes': mae_codes(out, tgt),
         'hf_err_rms_codes': hf, 'hf_tgt_rms_codes': hft, 'hf_err_rel_target': hf / max(hft, 1e-9),
         'grad_ratio_vs_target': grad_energy(out) / max(grad_energy(tgt), 1e-9),
         'halo_mean': hs['mean'], 'halo_p95': hs['p95'], 'halo_p99': hs['p99'],
         'edge_grad_out_codes': em['edge_grad_out'], 'edge_grad_tgt_codes': em['edge_grad_tgt'],
         'edge_sharpness_ratio': em['edge_sharpness_ratio']}
    if base_info is not None:
        d['psnr_gain_vs_lanczos_db'] = d['psnr_db'] - base_info['psnr_db']
        d['hf_err_ratio_vs_lanczos'] = hf / max(base_info['hf_err_rms_codes'], 1e-9)
    return d

def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else NAMES
    outdir = ROOT / 'iq004'; outdir.mkdir(exist_ok=True)
    (outdir / 'crops').mkdir(exist_ok=True)
    results = {}
    for name in only:
        t0 = time.time()
        dec = np.load(CLIPS / name / 'dec.npy', mmap_mode='r')
        tgt = np.load(CLIPS / name / 'target.npy', mmap_mode='r')
        N = len(dec)
        rows = {k: [] for k in ['lanczos', 'easu_pq', 'easu_lin']}
        outs_frames = {}
        for f in range(N):
            d = to_dev_norm(dec[f]); t = to_dev_norm(tgt[f])
            base = resize_lanczos(d, TH, TW)
            pq = d[0, 0]
            lin = pq_eotf_1000(pq)
            # EASU in PQ-coded domain
            epq = easu_gray(pq, TW, TH)
            # EASU in linear-light domain (1000-nit units), convert back to PQ code
            elin = pq_oetf_1000(easu_gray(lin, TW, TH))
            bm = metrics(base, t)
            rows['lanczos'].append(bm)
            rows['easu_pq'].append(metrics(epq[None, None], t, bm))
            rows['easu_lin'].append(metrics(elin[None, None], t, bm))
            if f == 6:
                outs_frames = {'t': t, 'base': base, 'easu_pq': epq[None, None], 'easu_lin': elin[None, None]}
        # flicker vs target temporal error
        flick = {}
        for meth, fn in [('lanczos', lambda d: resize_lanczos(d, TH, TW)),
                         ('easu_pq', lambda d: easu_gray(d[0, 0], TW, TH)[None, None]),
                         ('easu_lin', lambda d: pq_oetf_1000(easu_gray(pq_eotf_1000(d[0, 0]), TW, TH))[None, None])]:
            prev = None; err = 0.0; ref = 0.0; n = 0
            for f in range(N):
                d = to_dev_norm(dec[f]); t = to_dev_norm(tgt[f])
                o = fn(d)
                if prev is not None:
                    err += float((((o - prev[0]) - (t - prev[1])).abs().mean() * 876.0))
                    ref += float(((t - prev[1]).abs().mean() * 876.0)); n += 1
                prev = (o, t)
            flick[meth] = {'flicker_err_vs_tgt_codes': err / n, 'ref_motion_codes': ref / n}
        # aggregate
        agg = {}
        for meth in rows:
            a = {}
            for k in rows[meth][0]:
                a[k] = float(np.mean([r[k] for r in rows[meth]]))
            agg[meth] = a
        for meth in ('easu_pq', 'easu_lin'):
            agg[meth]['psnr_gain_vs_lanczos_db'] = agg[meth]['psnr_db'] - agg['lanczos']['psnr_db']
            agg[meth]['hf_err_ratio_vs_lanczos'] = agg[meth]['hf_err_rms_codes'] / max(agg['lanczos']['hf_err_rms_codes'], 1e-9)
            agg[meth]['hf_err_reduction_pct'] = (1.0 - agg[meth]['hf_err_ratio_vs_lanczos']) * 100.0
            agg[meth]['flicker_ratio_vs_lanczos'] = flick[meth]['flicker_err_vs_tgt_codes'] / max(flick['lanczos']['flicker_err_vs_tgt_codes'], 1e-9)
        # save crop frame 6: target | lanczos | easu_pq | easu_lin
        from iq004_crops import save_crop
        save_crop(outdir / 'crops' / f'{name}_f6_luma.png', outs_frames, name)
        results[name] = {'split': 'train' if name in TRAIN else ('val' if name in VAL else 'test'), 'frames': N,
                         'methods': agg, 'flicker': flick, 'per_frame': rows, 'elapsed_s': round(time.time() - t0, 1)}
        (outdir / f'offline_{name}.json').write_text(json.dumps(results[name], indent=1))
        print('OFF', name, 'lanc', round(agg['lanczos']['psnr_db'], 4), 'easu_pq', round(agg['easu_pq']['psnr_db'], 4),
              'd', round(agg['easu_pq']['psnr_gain_vs_lanczos_db'], 4), 'hfR', round(agg['easu_pq']['hf_err_ratio_vs_lanczos'], 4),
              '| easu_lin', round(agg['easu_lin']['psnr_db'], 4), 'd', round(agg['easu_lin']['psnr_gain_vs_lanczos_db'], 4), 'hfR', round(agg['easu_lin']['hf_err_ratio_vs_lanczos'], 4),
              'elapsed', results[name]['elapsed_s'], flush=True)
    (outdir / 'offline_all.json').write_text(json.dumps(results, indent=1))
    print('OFFLINE_EASU_DONE', flush=True)

if __name__ == '__main__':
    main()
