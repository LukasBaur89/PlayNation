import json, time, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq003_utils import (DEV, W, H, TW, TH, SX, SY, resize_lanczos, resize_bicubic, resize_bilinear,
                         to_dev_norm, psnr_codes, mae_codes, hf_error, halo_stats, grad_energy,
                         estimate_flow, warp, compose_flow, fuse_window)

ROOT = Path('/mnt/f/a64data/iq003')
CLIPS = ROOT / 'clips'
NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
TRAIN = {'Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework'}
VAL = {'Daylight1'}
TEST = {'Flowers', 'Porsche'}
CENTRAL = list(range(2, 10))
SIGMAS = [0.02, 0.04]

def flow_maps(frames, tag):
    """returns dict (t,k)->flow mapping frame t+k -> t for k in -2,-1,1,2"""
    N = len(frames)
    fwd = {}  # (t) -> flow mapping t+1 -> t
    bwd = {}  # (t) -> flow mapping t-1 -> t
    for t in range(N - 1):
        fwd[t] = estimate_flow(frames[t], frames[t + 1])
    for t in range(1, N):
        bwd[t] = estimate_flow(frames[t], frames[t - 1])
    fm = {}
    for t in CENTRAL:
        fm[(t, +1)] = fwd[t]
        fm[(t, -1)] = bwd[t]
        if t + 2 < N:
            # flow t<-t+1 composed with flow t+1<-t+2
            fm[(t, +2)] = compose_flow(fwd[t], fwd[t + 1])
        if t - 2 >= 0:
            fm[(t, -2)] = compose_flow(bwd[t], bwd[t - 1])
    return fm

def flow_fidelity(frames, flow, t, k):
    wp = warp(frames[t + k], flow)
    d = (wp - frames[t]).abs()
    return float(d.mean() * 876.0)

def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else NAMES
    all_res = {}
    for name in only:
        t0 = time.time()
        dec_np = np.load(CLIPS / name / 'dec.npy')
        tgt_np = np.load(CLIPS / name / 'target.npy')
        cln_np = np.load(CLIPS / name / 'clean.npy')
        dec = [to_dev_norm(dec_np[i])[0, 0] for i in range(len(dec_np))]
        cln = [to_dev_norm(cln_np[i])[0, 0] for i in range(len(cln_np))]
        tgt = [to_dev_norm(tgt_np[i]) for i in range(len(tgt_np))]
        N = len(dec)
        # flows
        tflow = time.time()
        fm_oracle = flow_maps(cln, 'oracle')
        t_oracle_flow = time.time() - tflow
        tflow = time.time()
        fm_flow = flow_maps(dec, 'flow')
        t_flow_flow = time.time() - tflow
        res = {'clip': name, 'central_frames': CENTRAL, 'flow_time_s': {'oracle': round(t_oracle_flow, 1), 'flow': round(t_flow_flow, 1)}}
        # flow endpoint errors
        def ep_err(frames, fm):
            errs = []
            for t in CENTRAL:
                for k in (-1, 1):
                    errs.append(flow_fidelity(frames, fm[(t, k)], t, k))
            return float(np.mean(errs))
        res['flow_warp_err_clean_with_oracle_codes'] = ep_err(cln, fm_oracle)
        res['flow_warp_err_dec_with_oracle_codes'] = ep_err(dec, fm_oracle)
        res['flow_warp_err_dec_with_flow_codes'] = ep_err(dec, fm_flow)
        res['flow_warp_err_clean_with_flow_codes'] = ep_err(cln, fm_flow)
        # baselines
        agg = {}
        keys = ['lanczos', 'bicubic', 'bilinear', 'oracle_s0.02', 'oracle_s0.04', 'flow_s0.02', 'flow_s0.04']
        for k in keys:
            agg[k] = {'psnr': [], 'mae': [], 'hf_err': [], 'hf_tgt': [], 'grad': [], 'halo_p95': [], 'halo_mean': []}
        frames_cache = {}
        for f in CENTRAL:
            d = dec[f][None, None]; t = tgt[f]
            outs = {}
            outs['lanczos'] = resize_lanczos(d, TH, TW)
            outs['bicubic'] = resize_bicubic(d, TH, TW)
            outs['bilinear'] = resize_bilinear(d, TH, TW)
            for variant, fm in (('oracle', fm_oracle), ('flow', fm_flow)):
                for sig in SIGMAS:
                    fused = fuse_window(dec, fm, f, ks=(-2, -1, 0, 1, 2), sigma=sig)
                    outs[f'{variant}_s{sig}'] = resize_lanczos(fused[None, None], TH, TW)
            for k in keys:
                o = outs[k]
                hf, hft = hf_error(o, t)
                hs = halo_stats(o, t)
                agg[k]['psnr'].append(psnr_codes(o, t)); agg[k]['mae'].append(mae_codes(o, t))
                agg[k]['hf_err'].append(hf); agg[k]['hf_tgt'].append(hft)
                agg[k]['grad'].append(grad_energy(o) / max(grad_energy(t), 1e-9))
                agg[k]['halo_p95'].append(hs['p95']); agg[k]['halo_mean'].append(hs['mean'])
            # save crops for frame 6
            if f == 6:
                def to8(a):
                    v = torch.clamp(a, 0, 1)[0, 0].cpu().numpy()
                    return (v ** (1 / 2.2) * 255).astype(np.uint8)
                crop = {'Flowers': (380, 700, 420, 600), 'Porsche': (360, 760, 420, 600)}.get(name, (360, 700, 420, 600))
                y0, x0, h, w = crop
                panels = [to8(t), to8(outs['lanczos']), to8(outs['oracle_s0.04']), to8(outs['flow_s0.04'])]
                gap = 6
                sheet = np.full((h, w * 4 + gap * 3), 20, np.uint8)
                for i, p in enumerate(panels):
                    sheet[:, i * (w + gap):i * (w + gap) + w] = p[y0:y0 + h, x0:x0 + w]
                Image.fromarray(sheet).save(ROOT / f'temporal_{name}_f6_crop.png')
        # temporal flicker for oracle/flow vs lanczos (consecutive central frames)
        def flicker(kind, variant=None, sig=None):
            prev = None; err = 0.0; ref = 0.0; n = 0
            for f in CENTRAL:
                if kind == 'base':
                    o = resize_lanczos(dec[f][None, None], TH, TW)
                else:
                    fm = fm_oracle if variant == 'oracle' else fm_flow
                    fused = fuse_window(dec, fm, f, ks=(-2, -1, 0, 1, 2), sigma=sig)
                    o = resize_lanczos(fused[None, None], TH, TW)
                t = tgt[f]
                if prev is not None:
                    err += float((((o - prev[0]) - (t - prev[1])).abs().mean() * 876.0)); ref += float(((t - prev[1]).abs().mean() * 876.0)); n += 1
                prev = (o, t)
            return err / n, ref / n
        fb, ref_fl = flicker('base')
        fo, _ = flicker('fuse', 'oracle', 0.04)
        ff, _ = flicker('fuse', 'flow', 0.04)
        out = {}
        for k in keys:
            a = agg[k]
            out[k] = {
                'psnr': float(np.mean(a['psnr'])), 'mae_codes': float(np.mean(a['mae'])),
                'hf_err_rms_codes': float(np.mean(a['hf_err'])), 'hf_tgt_rms_codes': float(np.mean(a['hf_tgt'])),
                'hf_err_rel_target': float(np.mean(a['hf_err']) / max(np.mean(a['hf_tgt']), 1e-9)),
                'grad_ratio': float(np.mean(a['grad'])),
                'halo_p95': float(np.mean(a['halo_p95'])), 'halo_mean': float(np.mean(a['halo_mean'])),
            }
        for k in keys:
            out[k]['psnr_gain_vs_lanczos'] = out[k]['psnr'] - out['lanczos']['psnr']
            out[k]['hf_err_ratio_vs_lanczos'] = out[k]['hf_err_rms_codes'] / max(out['lanczos']['hf_err_rms_codes'], 1e-9)
        out['flicker'] = {'base_err_vs_tgt': fb, 'oracle_s0.04_err_vs_tgt': fo, 'flow_s0.04_err_vs_tgt': ff, 'ref_motion_codes': ref_fl,
                          'oracle_ratio': fo / max(fb, 1e-9), 'flow_ratio': ff / max(fb, 1e-9)}
        res['metrics'] = out
        res['elapsed_s'] = round(time.time() - t0, 1)
        # save only for requested clips: aggregate to separate files
        split = 'test' if name in TEST else ('val' if name in VAL else 'train')
        (ROOT / 'temporal').mkdir(exist_ok=True)
        (ROOT / 'temporal' / f'{name}.json').write_text(json.dumps(res, indent=1))
        all_res[name] = res
        print('TEMPORAL', name, 'lanczos', round(out['lanczos']['psnr'], 4), 'oracle', round(out['oracle_s0.04']['psnr'], 4),
              'flow', round(out['flow_s0.04']['psnr'], 4), 'hfratio_or', round(out['oracle_s0.04']['hf_err_ratio_vs_lanczos'], 4),
              'hfratio_fl', round(out['flow_s0.04']['hf_err_ratio_vs_lanczos'], 4), 'elapsed', res['elapsed_s'], flush=True)
    (ROOT / 'temporal' / 'summary_partial.json').write_text(json.dumps(all_res, indent=1))
    print('TEMPORAL_DONE', flush=True)

if __name__ == '__main__':
    main()
