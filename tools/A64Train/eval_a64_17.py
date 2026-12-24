"""A64.17: V2-Init (V1-Scale) vs V1-Original vs Zero auf den 5 neuen unabhaengigen
DVB-Holdout-Clips E..I (je 12 Frames, 60 Frames gesamt), float32, unveraenderte Gewichte."""
import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train'); sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v1 import A64ResidualV1
from a64_model_v2 import A64ResidualV2, transfer_from_v1
V1CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
CLIPS = [('E_f1600','dvb_holdoutE',1600),('F_f1650','dvb_holdoutF',1650),('G_f1750','dvb_holdoutG',1750),('H_f1900','dvb_holdoutH',1900),('I_f2100','dvb_holdoutI',2100)]
MASK_SCALE = 0.9882413958011831
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
v1sd = torch.load(V1CKPT, map_location='cpu')
v1 = A64ResidualV1(); v1.load_state_dict(v1sd); v1 = v1.to(DEV).half().eval()
v2 = A64ResidualV2(); v2.load_state_dict(transfer_from_v1(v1sd, MASK_SCALE)); v2 = v2.to(DEV).half().eval()
sh = hashlib.sha256(V1CKPT.read_bytes()).hexdigest()
clips = []; nonfinite_total = 0
for name, dn, start in CLIPS:
    X = torch.from_numpy(np.stack([np.load(BASE / dn / ('input_%03d.npy' % i)) for i in range(12)])).to(DEV)
    T = torch.from_numpy(np.stack([np.load(BASE / dn / ('target_%03d.npy' % i)) for i in range(12)])).to(DEV)
    S = {k: 0.0 for k in ('abs0','absV1','absV2','sqV1','sqV2','sq0','diffV1V2')}; n4 = 0; nf = 0; per = []
    with torch.no_grad():
        for i in range(12):
            tb = T[i:i+1].float(); o1 = v1(X[i:i+1]).float(); e1 = o1[:, 4:5] * o1[:, :4]; o2 = v2(X[i:i+1]).float()
            assert o2.shape == (1, 4, 540, 960)
            if not (bool(torch.isfinite(e1).all()) and bool(torch.isfinite(o2).all())): nf += 1
            E1 = (e1 - tb).abs(); E2 = (o2 - tb).abs(); E0 = tb.abs()
            S['abs0'] += float(E0.sum()); S['absV1'] += float(E1.sum()); S['absV2'] += float(E2.sum())
            S['sqV1'] += float(((e1-tb)**2).sum()); S['sqV2'] += float(((o2-tb)**2).sum()); S['sq0'] += float((tb**2).sum())
            S['diffV1V2'] += float((o2-e1).abs().sum()); n4 += tb.numel()
            rel1 = float(1 - E1.mean()/E0.mean()); rel2 = float(1 - E2.mean()/E0.mean())
            per.append({'frame': i, 'source_frame': start+i, 'rel_V1': rel1, 'rel_V2': rel2, 'delta_rel_V2_minus_V1': rel2-rel1,
                        'mae_V1': float(E1.mean()), 'mae_V2': float(E2.mean()), 'mae_zero': float(E0.mean()),
                        'rmse_V1': float((((e1-tb)**2).mean())**0.5), 'rmse_V2': float((((o2-tb)**2).mean())**0.5),
                        'mean_abs_V2_minus_V1': float((o2-e1).abs().mean())})
    rel1 = 1 - S['absV1']/S['abs0']; rel2 = 1 - S['absV2']/S['abs0']
    worst = min(per, key=lambda x: x['rel_V2']); best = max(per, key=lambda x: x['rel_V2'])
    agg = {'frames': 12, 'source_frames': [start, start+11], 'pixels_4ch': n4, 'nonfinite': nf,
           'mae_zero': S['abs0']/n4, 'mae_V1': S['absV1']/n4, 'mae_V2': S['absV2']/n4,
           'rmse_zero': (S['sq0']/n4)**0.5, 'rmse_V1': (S['sqV1']/n4)**0.5, 'rmse_V2': (S['sqV2']/n4)**0.5,
           'rel_V1': rel1, 'rel_V2': rel2, 'delta_rel_V2_minus_V1': rel2-rel1,
           'delta_mae_V2_minus_V1': S['absV2']/n4 - S['absV1']/n4,
           'mean_abs_V2_minus_V1': S['diffV1V2']/n4,
           'positive_frames_V1': sum(1 for x in per if x['rel_V1'] > 0), 'positive_frames_V2': sum(1 for x in per if x['rel_V2'] > 0),
           'negative_frames_V2': [x['source_frame'] for x in per if x['rel_V2'] <= 0],
           'worst_frame_V2': {'source_frame': worst['source_frame'], 'rel_V2': worst['rel_V2'], 'rel_V1': worst['rel_V1']},
           'best_frame_V2': {'source_frame': best['source_frame'], 'rel_V2': best['rel_V2'], 'rel_V1': best['rel_V1']}}
    nonfinite_total += nf; clips.append({'clip': name, 'aggregate': agg, 'per_frame': per})
    print('CLIP', name, json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in agg.items() if k not in ('worst_frame_V2','best_frame_V2')}), 'worst', json.dumps(agg['worst_frame_V2']), flush=True)
rel1 = np.array([c['aggregate']['rel_V1'] for c in clips]); rel2 = np.array([c['aggregate']['rel_V2'] for c in clips])
allper = [f for c in clips for f in c['per_frame']]
summary = {'clips': 5, 'frames': 60, 'v1_rel': rel1.tolist(), 'v2_rel': rel2.tolist(),
           'v2_minus_v1_rel_mean_pp': float(np.mean(rel2-rel1)*100.0),
           'v2_better_clips': int(np.sum(rel2 > rel1)), 'v2_worse_clips': int(np.sum(rel2 < rel1)),
           'v2_positive_frames': sum(c['aggregate']['positive_frames_V2'] for c in clips),
           'v1_positive_frames': sum(c['aggregate']['positive_frames_V1'] for c in clips),
           'v2_negative_outliers': [{'source_frame': f['source_frame'], 'rel_V2': f['rel_V2'], 'rel_V1': f['rel_V1']} for f in allper if f['rel_V2'] <= 0],
           'v2_worst_frame_overall': min(allper, key=lambda x: x['rel_V2']),
           'v2_best_frame_overall': max(allper, key=lambda x: x['rel_V2']),
           'v2_rel_min': float(rel2.min()), 'v2_rel_max': float(rel2.max()), 'v2_rel_mean': float(rel2.mean()),
           'v1_rel_mean': float(rel1.mean()),
           'nonfinite_frames': nonfinite_total,
           'criterion_no_nan_inf': nonfinite_total == 0,
           'criterion_v2_beats_v1_each_clip': bool(all(rel2 >= rel1 - 1e-9)),
           'criterion_all_frames_positive': all(f['rel_V2'] > 0 for f in allper)}
rep = {'run': 'A64.17_v2init_holdout5', 'v1_checkpoint': str(V1CKPT), 'v1_sha256': sh,
       'v2_init_definition': 'A64ResidualV2 with V1 weights transferred, tail x 0.9882413958011831 (V1-Scale); no further training',
       'clips': clips, 'summary': summary}
Path('/mnt/e/pxplay/work/out/a64/a64_17_v2init_holdout5.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_17_v2init_holdout5.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_17_EVAL_SUMMARY', json.dumps(summary), flush=True)
