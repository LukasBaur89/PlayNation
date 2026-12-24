"""A64.15: Holdout-Eval V2 (DVB60 2500-Step) vs V1-Original und Zero auf denselben 4 Holdout-Clips."""
import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train'); sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v1 import A64ResidualV1
from a64_model_v2 import A64ResidualV2
V1CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
V2CKPT = Path('/mnt/f/a64data/runs/a64_15_v2_overfit/A64ResidualV2_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
CLIPS = [('H12_f2500', 'dvb_holdout12', 2500), ('A_f1700', 'dvb_holdoutA', 1700), ('B_f2000', 'dvb_holdoutB', 2000), ('C_f2900', 'dvb_holdoutC', 2900)]
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
v1 = A64ResidualV1(); v1.load_state_dict(torch.load(V1CKPT, map_location='cpu')); v1 = v1.to(DEV).half().eval()
v2 = A64ResidualV2(); v2.load_state_dict(torch.load(V2CKPT, map_location='cpu')); v2 = v2.to(DEV).half().eval()
sh1 = hashlib.sha256(V1CKPT.read_bytes()).hexdigest(); sh2 = hashlib.sha256(V2CKPT.read_bytes()).hexdigest()
clips = []; nonfinite_total = 0
for name, dn, start in CLIPS:
    X = torch.from_numpy(np.stack([np.load(BASE / dn / ('input_%03d.npy' % i)) for i in range(12)])).to(DEV)
    T = torch.from_numpy(np.stack([np.load(BASE / dn / ('target_%03d.npy' % i)) for i in range(12)])).to(DEV)
    S = {k: 0.0 for k in ('abs0','absV1','absV2','sqV1','sqV2','sq0')}; n4 = 0; nonfinite = 0; per = []
    with torch.no_grad():
        for i in range(12):
            tb = T[i:i+1].float(); o1 = v1(X[i:i+1]).float(); e1 = o1[:, 4:5] * o1[:, :4]; o2 = v2(X[i:i+1]).float()
            assert o2.shape == (1, 4, 540, 960)
            if not (bool(torch.isfinite(e1).all()) and bool(torch.isfinite(o2).all())): nonfinite += 1
            E1 = (e1 - tb).abs(); E2 = (o2 - tb).abs(); E0 = tb.abs()
            S['abs0'] += float(E0.sum()); S['absV1'] += float(E1.sum()); S['absV2'] += float(E2.sum())
            S['sqV1'] += float(((e1-tb)**2).sum()); S['sqV2'] += float(((o2-tb)**2).sum()); S['sq0'] += float((tb**2).sum()); n4 += tb.numel()
            per.append({'frame': i, 'rel_V1': float(1-E1.mean()/E0.mean()), 'rel_V2': float(1-E2.mean()/E0.mean()),
                        'mae_V2': float(E2.mean()), 'mae_zero': float(E0.mean())})
    agg = {'frames': 12, 'source_frames': [start, start+11], 'pixels_4ch': n4, 'nonfinite': nonfinite,
           'mae_zero': S['abs0']/n4, 'mae_V1': S['absV1']/n4, 'mae_V2': S['absV2']/n4,
           'rmse_zero': (S['sq0']/n4)**0.5, 'rmse_V1': (S['sqV1']/n4)**0.5, 'rmse_V2': (S['sqV2']/n4)**0.5,
           'rel_V1': 1-S['absV1']/S['abs0'], 'rel_V2': 1-S['absV2']/S['abs0'],
           'delta_rel_V2_minus_V1': (1-S['absV2']/S['abs0']) - (1-S['absV1']/S['abs0']),
           'delta_mae_V2_minus_V1': S['absV2']/n4 - S['absV1']/n4,
           'positive_frames_V1': sum(1 for x in per if x['rel_V1'] > 0), 'positive_frames_V2': sum(1 for x in per if x['rel_V2'] > 0),
           'per_frame_rel_V2': [round(x['rel_V2'], 5) for x in per]}
    nonfinite_total += nonfinite; clips.append({'clip': name, 'aggregate': agg, 'per_frame': per})
    print('CLIP', name, json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in agg.items() if k != 'per_frame_rel_V2'}), flush=True)
rel1 = [c['aggregate']['rel_V1'] for c in clips]; rel2 = [c['aggregate']['rel_V2'] for c in clips]
rep = {'run': 'A64.15_v2_holdout_eval', 'v1_checkpoint': str(V1CKPT), 'v1_sha256': sh1, 'v2_checkpoint': str(V2CKPT), 'v2_sha256': sh2,
       'clips': clips, 'summary': {'clips': 4, 'frames': 48, 'v1_rel': rel1, 'v2_rel': rel2,
       'v2_minus_v1_rel_mean_pp': float(np.mean(np.array(rel2)-np.array(rel1))*100.0),
       'v2_better_clips': sum(1 for a,b in zip(rel2,rel1) if a > b), 'v2_positive_frames': sum(c['aggregate']['positive_frames_V2'] for c in clips),
       'nonfinite_frames': nonfinite_total,
       'criterion_holdout_gain_at_least_v1': all(a >= b - 1e-9 for a,b in zip(rel2,rel1)),
       'criterion_no_clip_degradation': all(a >= b - 1e-9 for a,b in zip(rel2,rel1)),
       'criterion_no_nan_inf': nonfinite_total == 0}}
Path('/mnt/e/pxplay/work/out/a64/a64_15_v2_holdout_eval.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_15_v2_holdout_eval.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_15_EVAL_SUMMARY', json.dumps(rep['summary']), flush=True)
