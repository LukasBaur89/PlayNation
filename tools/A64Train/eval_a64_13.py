"""A64.13: Masken-Ablation auf denselben 4 Holdout-Clips (Checkpoint unveraendert, keine Trainings-/Loss-Aenderung)."""
import json, hashlib, math, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64'); from a64_model_v1 import A64ResidualV1
CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
CLIPS = [('H12_f2500', 'dvb_holdout12', 2500), ('A_f1700', 'dvb_holdoutA', 1700), ('B_f2000', 'dvb_holdoutB', 2000), ('C_f2900', 'dvb_holdoutC', 2900)]
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ck_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
model = A64ResidualV1(); model.load_state_dict(torch.load(CKPT, map_location='cpu')); model = model.to(DEV).half().eval()
out_clips = []; nonfinite = 0
for name, dn, start in CLIPS:
    mat = BASE / dn
    xs, ts = [], []
    for i in range(12):
        a = np.load(mat / ('input_%03d.npy' % i)); b = np.load(mat / ('target_%03d.npy' % i))
        assert a.shape == (5, 540, 960) and b.shape == (4, 540, 960) and a.dtype == np.float16 and b.dtype == np.float16
        xs.append(a); ts.append(b)
    X = torch.from_numpy(np.stack(xs)).to(DEV); T = torch.from_numpy(np.stack(ts)).to(DEV)
    S = {k: 0.0 for k in ('absA','absB','abs0','sqA','sqB','sq0','diffAB','diffABmax','edgeA','edgeB','edge0','nEdge','flatA','flatB','flat0','nFlat')}
    n4 = 0; per = []; mnA = mnB = mnr = 1e9; mxA = mxB = mxr = -1e9
    with torch.no_grad():
        for i in range(12):
            o = model(X[i:i+1]).float()
            if not bool(torch.isfinite(o).all()): nonfinite += 1
            res = o[:, :4]; mask = o[:, 4:5]
            effA = mask * res; effB = res
            tb = T[i:i+1].float()
            eA = (effA - tb).abs(); eB = (effB - tb).abs(); e0 = tb.abs()
            dAB = (effA - effB).abs()
            per.append({'frame_id': i, 'rel_A': float(1 - eA.mean()/e0.mean()), 'rel_B': float(1 - eB.mean()/e0.mean()),
                        'mae_A': float(eA.mean()), 'mae_B': float(eB.mean()), 'mae_zero': float(e0.mean()),
                        'rmse_A': float(((effA - tb)**2).mean()**0.5), 'rmse_B': float(((effB - tb)**2).mean()**0.5),
                        'mask_mean': float(mask.mean()), 'mean_abs_A_minus_B': float(dAB.mean())})
            S['absA'] += float(eA.sum()); S['absB'] += float(eB.sum()); S['abs0'] += float(e0.sum())
            S['sqA'] += float(((effA - tb)**2).sum()); S['sqB'] += float(((effB - tb)**2).sum()); S['sq0'] += float((tb**2).sum())
            S['diffAB'] += float(dAB.sum()); S['diffABmax'] = max(S['diffABmax'], float(dAB.max()))
            mnA = min(mnA, float(effA.min())); mxA = max(mxA, float(effA.max())); mnB = min(mnB, float(effB.min())); mxB = max(mxB, float(effB.max()))
            mnr = min(mnr, float(res.min())); mxr = max(mxr, float(res.max()))
            guide = X[i, 4].float(); gy = torch.zeros_like(guide); gx = torch.zeros_like(guide)
            gy[1:-1, :] = (guide[2:, :] - guide[:-2, :]).abs() * 0.5; gx[:, 1:-1] = (guide[:, 2:] - guide[:, :-2]).abs() * 0.5
            g = (gx + gy)[2:-2, 2:-2]; q90 = torch.quantile(g.reshape(-1), 0.90); q50 = torch.quantile(g.reshape(-1), 0.50)
            em = g >= q90; fm = g <= q50
            aEc = eA.mean(dim=1)[0, 2:-2, 2:-2]; bEc = eB.mean(dim=1)[0, 2:-2, 2:-2]; zc = e0.mean(dim=1)[0, 2:-2, 2:-2]
            S['edgeA'] += float(aEc[em].sum()); S['edgeB'] += float(bEc[em].sum()); S['edge0'] += float(zc[em].sum()); S['nEdge'] += int(em.sum())
            S['flatA'] += float(aEc[fm].sum()); S['flatB'] += float(bEc[fm].sum()); S['flat0'] += float(zc[fm].sum()); S['nFlat'] += int(fm.sum())
            n4 += tb.numel()
    mA = S['absA']/n4; mB = S['absB']/n4; m0 = S['abs0']/n4
    agg = {'frames': 12, 'source_frames': [start, start + 11], 'pixels_4ch': n4,
           'mae_A_original': mA, 'mae_B_mask1': mB, 'mae_zero_baseline': m0,
           'rmse_A': (S['sqA']/n4)**0.5, 'rmse_B': (S['sqB']/n4)**0.5, 'rmse_zero': (S['sq0']/n4)**0.5,
           'rel_A_vs_zero': 1 - S['absA']/S['abs0'], 'rel_B_vs_zero': 1 - S['absB']/S['abs0'],
           'delta_MAE_A_minus_B': mA - mB, 'mean_abs_A_minus_B': S['diffAB']/n4, 'max_abs_A_minus_B': S['diffABmax'],
           'residual_min': mnr, 'residual_max': mxr, 'effA_minmax': [mnA, mxA], 'effB_minmax': [mnB, mxB],
           'edge_mae_A': S['edgeA']/S['nEdge'], 'edge_mae_B': S['edgeB']/S['nEdge'], 'edge_mae_zero': S['edge0']/S['nEdge'],
           'flat_mae_A': S['flatA']/S['nFlat'], 'flat_mae_B': S['flatB']/S['nFlat'], 'flat_mae_zero': S['flat0']/S['nFlat'],
           'per_frame_rel_A': [round(x['rel_A'], 5) for x in per], 'per_frame_rel_B': [round(x['rel_B'], 5) for x in per],
           'positive_frames_A': sum(1 for x in per if x['rel_A'] > 0), 'positive_frames_B': sum(1 for x in per if x['rel_B'] > 0)}
    out_clips.append({'clip': name, 'aggregate': agg, 'per_frame': per})
    print('CLIP', name, json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in agg.items() if k not in ('per_frame_rel_A','per_frame_rel_B')}), flush=True)
# summary
Amean = float(np.mean([c['aggregate']['mae_A_original']/c['aggregate']['mae_zero_baseline'] for c in out_clips]))
Bmean = float(np.mean([c['aggregate']['mae_B_mask1']/c['aggregate']['mae_zero_baseline'] for c in out_clips]))
rep = {'run': 'A64.13_mask_ablation_UNCHANGED_checkpoint', 'checkpoint': str(CKPT), 'checkpoint_sha256': ck_sha,
       'clips': out_clips, 'summary': {'clips': 4, 'frames': 48, 'nonfinite_frames': nonfinite,
       'rel_A_each_clip': [c['aggregate']['rel_A_vs_zero'] for c in out_clips], 'rel_B_each_clip': [c['aggregate']['rel_B_vs_zero'] for c in out_clips],
       'A_better_clips': sum(1 for c in out_clips if c['aggregate']['mae_A_original'] < c['aggregate']['mae_B_mask1']),
       'B_better_clips': sum(1 for c in out_clips if c['aggregate']['mae_B_mask1'] < c['aggregate']['mae_A_original']),
       'positive_frames_A': sum(c['aggregate']['positive_frames_A'] for c in out_clips), 'positive_frames_B': sum(c['aggregate']['positive_frames_B'] for c in out_clips),
       'note': 'Inference ablation only; no training/loss/mask change/CoreML/shipping.'}}
Path('/mnt/e/pxplay/work/out/a64/a64_13_mask_ablation.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_13_mask_ablation.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_13_SUMMARY', json.dumps(rep['summary']), flush=True)
