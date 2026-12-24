import json, time, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq003_utils import (DEV, W, H, TW, TH, resize_lanczos, to_dev_norm, psnr_codes, mae_codes, hf_error,
                         halo_stats, grad_energy, estimate_flow, warp, compose_flow)

ROOT = Path('/mnt/f/a64data/iq003')
CLIPS = ROOT / 'clips'
NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
CENTRAL = list(range(2, 10))
CONFIGS = [(0.005, 0.25), (0.005, 0.5), (0.01, 0.25), (0.01, 0.5), (0.02, 0.25)]

def fuse_cap(frames, flow_map, t, sigma, cap, ks=(-1, 1)):
    center = frames[t]
    acc = center.clone(); wsum = torch.ones_like(center)
    for k in ks:
        tt = t + k
        if tt < 0 or tt >= len(frames): continue
        wp = warp(frames[tt], flow_map[(t, k)])
        diff = F.avg_pool2d((wp - center).abs()[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        w = cap * torch.exp(-(diff / sigma) ** 2)
        w = F.avg_pool2d(w[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        acc = acc + w * wp; wsum = wsum + w
    return acc / wsum

def main():
    summary = {}
    for name in NAMES:
        dec_np = np.load(CLIPS / name / 'dec.npy'); tgt_np = np.load(CLIPS / name / 'target.npy'); cln_np = np.load(CLIPS / name / 'clean.npy')
        dec = [to_dev_norm(dec_np[i])[0, 0] for i in range(len(dec_np))]
        cln = [to_dev_norm(cln_np[i])[0, 0] for i in range(len(cln_np))]
        tgt = [to_dev_norm(tgt_np[i]) for i in range(len(tgt_np))]
        N = len(dec)
        fmo = {}; fmf = {}
        for t in CENTRAL:
            fmo[(t, -1)] = estimate_flow(cln[t], cln[t - 1]); fmo[(t, 1)] = estimate_flow(cln[t], cln[t + 1])
            fmf[(t, -1)] = estimate_flow(dec[t], dec[t - 1]); fmf[(t, 1)] = estimate_flow(dec[t], dec[t + 1])
        rows = {}
        for variant, fm in (('oracle', fmo), ('flow', fmf)):
            for sig, cap in CONFIGS:
                ps = []; hfs = []; hft = []; gs = []
                for f in CENTRAL:
                    fused = fuse_cap(dec, fm, f, sig, cap)
                    o = resize_lanczos(fused[None, None], TH, TW); t = tgt[f]
                    ps.append(psnr_codes(o, t)); hf, ht = hf_error(o, t); hfs.append(hf); hft.append(ht)
                    gs.append(grad_energy(o) / max(grad_energy(t), 1e-9))
                rows[f'{variant}_s{sig}_cap{cap}'] = {'psnr': float(np.mean(ps)), 'hf_err': float(np.mean(hfs)), 'hf_tgt': float(np.mean(hft)),
                                                       'hf_ratio_vs_tgt': float(np.mean(hfs) / max(np.mean(hft), 1e-9)), 'grad_ratio': float(np.mean(gs))}
        base = []
        for f in CENTRAL:
            o = resize_lanczos(dec[f][None, None], TH, TW); t = tgt[f]
            base.append((psnr_codes(o, t), hf_error(o, t)[0], hf_error(o, t)[1], grad_energy(o) / max(grad_energy(t), 1e-9)))
        b = {'psnr': float(np.mean([x[0] for x in base])), 'hf_err': float(np.mean([x[1] for x in base])), 'hf_tgt': float(np.mean([x[2] for x in base])),
             'hf_ratio_vs_tgt': float(np.mean([x[1] for x in base]) / max(np.mean([x[2] for x in base]), 1e-9)),
             'grad_ratio': float(np.mean([x[3] for x in base]))}
        for k in rows:
            rows[k]['psnr_gain_vs_lanczos'] = rows[k]['psnr'] - b['psnr']
            rows[k]['hf_err_ratio_vs_lanczos'] = rows[k]['hf_err'] / max(b['hf_err'], 1e-9)
        summary[name] = {'lanczos': b, 'configs': rows}
        best_o = max((v['psnr_gain_vs_lanczos'], k) for k, v in rows.items() if k.startswith('oracle'))
        best_f = max((v['psnr_gain_vs_lanczos'], k) for k, v in rows.items() if k.startswith('flow'))
        print('REFINE', name, 'lanczos', round(b['psnr'], 4), 'best_oracle', best_o[1], round(best_o[0], 4), 'best_flow', best_f[1], round(best_f[0], 4), flush=True)
    (ROOT / 'temporal_refine.json').write_text(json.dumps(summary, indent=1))
    print('REFINE_DONE', flush=True)

if __name__ == '__main__':
    main()
