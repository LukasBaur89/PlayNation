"""A64.14: Offline-Transferanalyse V1->V2 (keine Trainings-/CoreML-/Shipping-Aktion)."""
import json, hashlib, sys, shutil
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train'); sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v1 import A64ResidualV1
from a64_model_v2 import A64ResidualV2, transfer_from_v1, report as v2report
CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
CLIPS = [('H12_f2500', 'dvb_holdout12', 2500), ('A_f1700', 'dvb_holdoutA', 1700), ('B_f2000', 'dvb_holdoutB', 2000), ('C_f2900', 'dvb_holdoutC', 2900)]
V1_MASK_MEAN_TRAIN = 0.9882413958011831  # aus A64.10-Trainingseval (Netz, nicht Holdout)
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ck_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
# 1) V1-Checkpoint unveraendert archivieren (Kopie + SHA + Hinweis)
ARCH = Path('/mnt/f/a64data/runs/archive_v1'); ARCH.mkdir(parents=True, exist_ok=True)
arc = ARCH / 'A64ResidualV1_step2500_checkpoint_7e365462490ad230.pt'
if not arc.exists(): shutil.copy2(CKPT, arc)
arc_sha = hashlib.sha256(arc.read_bytes()).hexdigest()
(ARCH / 'README_ARCHIVE.txt').write_text(
    'V1 Step-2500 overfit checkpoint (DVB60, CC BY 4.0 fixture). Technical/non-final; SHA256=%s\n'
    'Archived unchanged for A64.14/A64.15 traceability. Not commercial/final weights.\n' % ck_sha, encoding='utf-8')
v1sd = torch.load(CKPT, map_location='cpu')
v1 = A64ResidualV1(); v1.load_state_dict(v1sd); v1 = v1.to(DEV).half().eval()
def mk_v2(scale):
    m = A64ResidualV2(); m.load_state_dict(transfer_from_v1(v1sd, scale)); return m.to(DEV).half().eval()
v2_copy = mk_v2(1.0); v2_scaled = mk_v2(V1_MASK_MEAN_TRAIN)
report = {'run': 'A64.14_v2_weight_transfer_analysis', 'checkpoint_sha256': ck_sha,
          'archived_checkpoint': str(arc), 'archived_sha256': arc_sha,
          'v2_arch': v2report(), 'mask_scale_used_train': V1_MASK_MEAN_TRAIN, 'clips': []}
for name, dn, start in CLIPS:
    xs, ts = [], []
    for i in range(12):
        xs.append(np.load(BASE / dn / ('input_%03d.npy' % i))); ts.append(np.load(BASE / dn / ('target_%03d.npy' % i)))
    X = torch.from_numpy(np.stack(xs)).to(DEV); T = torch.from_numpy(np.stack(ts)).to(DEV)
    S = {k: 0.0 for k in ('abs0','absV1','absCopy','absScale','sqV1','sqCopy','sqScale','diffCS','diffV1C','diffV1S')}; n4 = 0; nonfinite = 0; per = []
    with torch.no_grad():
        for i in range(12):
            tb = T[i:i+1].float()
            o1 = v1(X[i:i+1]).float(); eff1 = o1[:, 4:5] * o1[:, :4]
            c = v2_copy(X[i:i+1]).float(); s = v2_scaled(X[i:i+1]).float()
            if not (bool(torch.isfinite(o1).all()) and bool(torch.isfinite(c).all()) and bool(torch.isfinite(s).all())): nonfinite += 1
            e0 = tb.abs(); e1 = (eff1 - tb).abs(); ec = (c - tb).abs(); es = (s - tb).abs()
            S['abs0'] += float(e0.sum()); S['absV1'] += float(e1.sum()); S['absCopy'] += float(ec.sum()); S['absScale'] += float(es.sum())
            S['sqV1'] += float(((eff1-tb)**2).sum()); S['sqCopy'] += float(((c-tb)**2).sum()); S['sqScale'] += float(((s-tb)**2).sum())
            S['diffCS'] += float((c-s).abs().sum()); S['diffV1C'] += float((eff1-c).abs().sum()); S['diffV1S'] += float((eff1-s).abs().sum())
            n4 += tb.numel()
            per.append({'frame': i, 'rel_V1': float(1-e1.mean()/e0.mean()), 'rel_V2copy': float(1-ec.mean()/e0.mean()), 'rel_V2scale': float(1-es.mean()/e0.mean())})
    agg = {'frames': 12, 'source_frames': [start, start+11], 'pixels_4ch': n4, 'nonfinite': nonfinite,
           'mae_zero': S['abs0']/n4, 'mae_V1_orig': S['absV1']/n4, 'mae_V2_copy': S['absCopy']/n4, 'mae_V2_scale': S['absScale']/n4,
           'rmse_V1': (S['sqV1']/n4)**0.5, 'rmse_V2_copy': (S['sqCopy']/n4)**0.5, 'rmse_V2_scale': (S['sqScale']/n4)**0.5,
           'rel_V1': 1-S['absV1']/S['abs0'], 'rel_V2_copy': 1-S['absCopy']/S['abs0'], 'rel_V2_scale': 1-S['absScale']/S['abs0'],
           'mean_abs_V2_copy_minus_scale': S['diffCS']/n4, 'mean_abs_V1_minus_V2copy': S['diffV1C']/n4, 'mean_abs_V1_minus_V2scale': S['diffV1S']/n4,
           'per_frame': per}
    report['clips'].append({'clip': name, 'aggregate': agg})
    print('CLIP', name, json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in agg.items() if k != 'per_frame'}), flush=True)
relv1 = [c['aggregate']['rel_V1'] for c in report['clips']]; relc = [c['aggregate']['rel_V2_copy'] for c in report['clips']]; rels = [c['aggregate']['rel_V2_scale'] for c in report['clips']]
report['summary'] = {'clips': 4, 'frames': 48, 'v1_rel': relv1, 'v2_copy_rel': relc, 'v2_scale_rel': rels,
                     'v2_copy_vs_v1_mean_delta_rel': float(np.mean(np.array(relc)-np.array(relv1))),
                     'v2_scale_vs_v1_mean_delta_rel': float(np.mean(np.array(rels)-np.array(relv1))),
                     'v2_copy_vs_scale_mean_abs_diff': float(np.mean([c['aggregate']['mean_abs_V2_copy_minus_scale'] for c in report['clips']])),
                     'zero_training_transfer': True}
Path('/mnt/e/pxplay/work/out/a64/a64_14_v2_transfer.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_14_v2_transfer.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
print('A64_14_SUMMARY', json.dumps(report['summary']), flush=True)
