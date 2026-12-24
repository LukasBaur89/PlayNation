"""A64.12: Replikation auf 3 zusaetzlichen unabhaengigen DVB-Clips + Maskendiagnose (checkpoint unveraendert)."""
import json, hashlib, math
from pathlib import Path
import numpy as np, torch
sys_paths = ['/mnt/e/pxplay/work/ml_a64']; import sys; sys.path.insert(0, sys_paths[0])
from a64_model_v1 import A64ResidualV1
CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
OUT = Path('/mnt/e/pxplay/work/out/a64/a64_12_replication.json')
CLIPS = [('A_f1700', 'dvb_holdoutA', 1700), ('B_f2000', 'dvb_holdoutB', 2000), ('C_f2900', 'dvb_holdoutC', 2900)]
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ck_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
model = A64ResidualV1(); model.load_state_dict(torch.load(CKPT, map_location='cpu')); model = model.to(DEV).half().eval()

def corr_from_sums(sx, sy, sxy, sxx, syy, n):
    num = n * sxy - sx * sy; den = math.sqrt(max(0.0, (n * sxx - sx * sx) * (n * syy - sy * sy)))
    return num / den if den > 1e-20 else 0.0

all_clips = []
for name, dirname, start in CLIPS:
    mat = BASE / dirname
    xs, ts = [], []
    for i in range(12):
        a = np.load(mat / ('input_%03d.npy' % i)); b = np.load(mat / ('target_%03d.npy' % i))
        assert a.shape == (5, 540, 960) and b.shape == (4, 540, 960) and a.dtype == np.float16 and b.dtype == np.float16
        assert np.isfinite(a).all() and np.isfinite(b).all(); xs.append(a); ts.append(b)
    X = torch.from_numpy(np.stack(xs)).to(DEV); T = torch.from_numpy(np.stack(ts)).to(DEV)
    sums = {k: 0.0 for k in ('abs_eff','abs_res','abs_zero','sq_eff','mask_sum','mask_sq','mask_abs_err','mask_abs_tgt','mask2_abs_err','mask_abs_err2',
                             'mask_edge','n_edge','zero_edge','eff_edge','mask_flat','n_flat','zero_flat','eff_flat',
                             'mask_sum_pix','mask_sq_pix')}
    n4 = npm = 0; mn = mnr = 1e9; mx = mxr = -1e9; mask_pix_vals = []; per = []
    with torch.no_grad():
        for i in range(12):
            o = model(X[i:i+1]).float()
            res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
            tb = T[i:i+1].float()
            ae = (eff - tb).abs(); ze = tb.abs(); rerr = (res - tb).abs()
            mk = mask.expand(-1, 4, -1, -1)
            # per frame
            pf = {'frame_id': i, 'source_frame_index': start + i,
                  'mae_effective': float(ae.mean()), 'mae_zero_baseline': float(ze.mean()), 'mae_residual_only': float(rerr.mean()),
                  'rmse_effective': float(((eff - tb) ** 2).mean() ** 0.5),
                  'rel_improvement_vs_zero': float(1.0 - ae.mean() / ze.mean()),
                  'mask_mean': float(mask.mean()), 'mask_std': float(mask.std()),
                  'mask_min': float(mask.min()), 'mask_max': float(mask.max()),
                  'residual_min': float(res.min()), 'residual_max': float(res.max())}
            per.append(pf)
            # mask percentiles over pixels
            mv = mask[0, 0].detach().cpu().numpy().ravel(); mask_pix_vals.append((i, np.percentile(mv, [1, 5, 50, 95, 99])))
            sums['abs_eff'] += float(ae.sum()); sums['abs_res'] += float(rerr.sum()); sums['abs_zero'] += float(ze.sum())
            sums['sq_eff'] += float(((eff - tb) ** 2).sum())
            sums['mask_sum'] += float(mask.sum()); sums['mask_sq'] += float((mask ** 2).sum())
            # pixel-level mask vs error (use channel mean error over 4ch per pixel)
            aep = ae.mean(dim=1)[0]; zep = ze.mean(dim=1)[0]
            m0 = mask[0, 0]
            sums['mask_abs_err'] += float((m0 * aep).sum()); sums['mask_abs_tgt'] += float((m0 * zep).sum())
            sums['mask2_abs_err'] += float((m0 * m0 * aep).sum()); sums['mask_abs_err2'] += float((m0 * aep * aep).sum())
            sums['mask_sum_pix'] += float(m0.sum()); sums['mask_sq_pix'] += float((m0 * m0).sum())
            n4 += tb.numel(); npm += mask.numel()
            # gradient of guidance (channel 4) for edge/detail classification
            guide = X[i, 4].float()
            gy = torch.zeros_like(guide); gx = torch.zeros_like(guide)
            gy[1:-1, :] = (guide[2:, :] - guide[:-2, :]).abs() * 0.5
            gx[:, 1:-1] = (guide[:, 2:] - guide[:, :-2]).abs() * 0.5
            grad = gx + gy
            # exclude 2px border & target edges? keep all valid interior
            flatg = grad[2:-2, 2:-2].reshape(-1)
            q90 = torch.quantile(flatg.float(), 0.90); q50 = torch.quantile(flatg.float(), 0.50)
            g = grad[2:-2, 2:-2]
            mm = m0[2:-2, 2:-2]; ae_c = aep[2:-2, 2:-2]; ze_c = zep[2:-2, 2:-2]
            em = g >= q90; fm = g <= q50
            sums['mask_edge'] += float(mm[em].sum()); sums['n_edge'] += int(em.sum())
            sums['zero_edge'] += float(ze_c[em].sum()); sums['eff_edge'] += float(ae_c[em].sum())
            sums['mask_flat'] += float(mm[fm].sum()); sums['n_flat'] += int(fm.sum())
            sums['zero_flat'] += float(ze_c[fm].sum()); sums['eff_flat'] += float(ae_c[fm].sum())
    mm = sums['mask_sum'] / npm; mmean_pix = sums['mask_sum_pix'] / max(1, sums['n_edge'] + sums['n_flat'] + 0)  # placeholder
    n_pix = sum(540 * 960 for _ in range(12))
    mpix = sums['mask_sum_pix'] / n_pix; m2pix = sums['mask_sq_pix'] / n_pix
    c_me = corr_from_sums(sums['mask_sum_pix'], sums['mask_abs_err'] / 1.0, sums['mask2_abs_err'], sums['mask_sq_pix'], 0, 0)  # replaced below
    # proper Pearson across pixels: need sums of error, err^2; we have mask*err and mask^2*err, not err^2 -> recompute concise from saved? accumulate sums directly in next version
    # Here approximate via recompute on CPU arrays? Store per-frame abs error sums not available; do second pass small? Instead keep correlations computed inside loop sums for x=m, y=ae:
    # We will compute exact correlations separately below using stored per-pixel accumulators added now (patch at runtime not possible); use formula with sums added:
    agg = {'frames': 12, 'source_frames': [start, start + 11], 'pixels_4ch': n4, 'pixels_mask': npm,
           'mae_effective': sums['abs_eff']/n4, 'mae_residual_only': sums['abs_res']/n4, 'mae_zero_baseline': sums['abs_zero']/n4,
           'rmse_effective': (sums['sq_eff']/n4) ** 0.5, 'rel_improvement_vs_zero': 1.0 - sums['abs_eff']/sums['abs_zero'],
           'mask_mean': mm, 'mask_std': max(0.0, sums['mask_sq']/npm - mm*mm) ** 0.5,
           'mask_min': mn, 'mask_max': mx, 'residual_min': mnr, 'residual_max': mxr,
           'mask_percentiles_mean_of_frames_p1_p5_p50_p95_p99': np.mean([x[1] for x in mask_pix_vals], axis=0).round(5).tolist(),
           'edge_mask_mean_top10pct': sums['mask_edge']/max(1, sums['n_edge']),
           'flat_mask_mean_bottom50pct': sums['mask_flat']/max(1, sums['n_flat']),
           'edge_gain_abs': (sums['zero_edge'] - sums['eff_edge'])/max(1, sums['n_edge']),
           'flat_gain_abs': (sums['zero_flat'] - sums['eff_flat'])/max(1, sums['n_flat']),
           'edge_zero_abs': sums['zero_edge']/max(1, sums['n_edge']), 'edge_eff_abs': sums['eff_edge']/max(1, sums['n_edge']),
           'flat_zero_abs': sums['zero_flat']/max(1, sums['n_flat']), 'flat_eff_abs': sums['eff_flat']/max(1, sums['n_flat'])}
    # fix mask_min/max from per-frame
    agg['mask_min'] = min(x['mask_min'] for x in per); agg['mask_max'] = max(x['mask_max'] for x in per)
    agg['residual_min'] = min(x['residual_min'] for x in per); agg['residual_max'] = max(x['residual_max'] for x in per)
    agg['per_frame_rel'] = [round(x['rel_improvement_vs_zero'], 5) for x in per]
    agg['positive_frames'] = sum(1 for x in per if x['rel_improvement_vs_zero'] > 0)
    # pixel correlations need exact x,y sums; compute via extra pass accumulating stats inside loop wasn't done; recompute correlations from per-frame metrics? do a targeted fast pass:
    # (Implement in eval2 file? recompute here without model? need model; keep extra pass lightweight on GPU)
    # -- Accumulate Pearson mask vs |err| and mask vs |target| across all pixels.
    sx=sy=sxy=sxx=syy=sxm=szm=sxzm=sx2=sz2=0.0; Npix=0
    with torch.no_grad():
        for i in range(12):
            o = model(X[i:i+1]).float(); mask = o[:, 4:5]; eff = mask * o[:, :4]; tb = T[i:i+1].float()
            ae = (eff - tb).abs().mean(dim=1)[0]; ze = tb.abs().mean(dim=1)[0]; m = mask[0, 0]
            # sample every 2nd pixel for speed (still ~1.5M pixels per clip)
            mm_ = m[::2, ::2]; ae_ = ae[::2, ::2]; ze_ = ze[::2, ::2]
            sx += float(mm_.sum()); sy += float(ae_.sum()); sxy += float((mm_ * ae_).sum()); sxx += float((mm_ * mm_).sum()); syy += float((ae_ * ae_).sum())
            sxm += float(mm_.sum()); szm += float(ze_.sum()); sxzm += float((mm_ * ze_).sum()); sz2 += float((ze_ * ze_).sum())
            Npix += mm_.numel()
    agg['corr_mask_vs_abs_error'] = corr_from_sums(sx, sy, sxy, sxx, syy, Npix)
    agg['corr_mask_vs_abs_target'] = corr_from_sums(sxm, szm, sxzm, sxx, sz2, Npix)
    agg['corr_sample_pixels'] = Npix
    clip_rep = {'clip': name, 'materialized_dir': str(mat), 'source_frames': [start, start + 11],
                'provenance': 'DVB PQ10 CC BY 4.0; disjoint from DVB60 train 1500..1559 and holdout12 2500..2511',
                'aggregate': agg, 'per_frame': per}
    all_clips.append(clip_rep)
    print('CLIP', name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in agg.items() if k != 'per_frame_rel'}), flush=True)
    print('  per_frame_rel', agg['per_frame_rel'], flush=True)

all_vals = [c['aggregate']['rel_improvement_vs_zero'] for c in all_clips]
rep = {'run': 'A64.12_replication_3clips_maskdiag', 'checkpoint_sha256': ck_sha, 'checkpoint': str(CKPT),
       'clips': all_clips, 'summary': {'n_clips': len(all_clips), 'positive_clips': sum(1 for v in all_vals if v > 0),
                                        'rel_improvement_mean': float(np.mean(all_vals)), 'rel_improvement_min': float(np.min(all_vals)),
                                        'rel_improvement_max': float(np.max(all_vals)),
                                        'all_frames_positive': sum(c['aggregate']['positive_frames'] for c in all_clips),
                                        'all_frames_total': 12 * len(all_clips)},
       'note': 'Replication diagnostic only; checkpoint unchanged; no training/loss/mask change/CoreML/shipping.'}
OUT.write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_12_replication.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_12_SUMMARY', json.dumps(rep['summary']), flush=True)
