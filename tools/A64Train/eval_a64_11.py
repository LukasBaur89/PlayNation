"""A64.11: Holdout-Evaluation des unveraenderten A64.10-Step-2500-Checkpoints auf separatem DVB-Clip (12 Frames)."""
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch
MAT = Path('/mnt/e/pxplay/work/a64_materialized/dvb_holdout12')
CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
OUT = Path('/mnt/f/a64data/runs/a64_11_holdout_eval.json'); OUT2 = Path('/mnt/e/pxplay/work/out/a64/a64_11_holdout_eval.json')
sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64'); from a64_model_v1 import A64ResidualV1
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
xs, ts = [], []
for i in range(12):
    a = np.load(MAT / ('input_%03d.npy' % i)); b = np.load(MAT / ('target_%03d.npy' % i))
    assert a.shape == (5, 540, 960) and b.shape == (4, 540, 960) and a.dtype == np.float16 and b.dtype == np.float16
    assert np.isfinite(a).all() and np.isfinite(b).all(); xs.append(a); ts.append(b)
X = torch.from_numpy(np.stack(xs)).to(DEV); T = torch.from_numpy(np.stack(ts)).to(DEV)
model = A64ResidualV1(); model.load_state_dict(torch.load(CKPT, map_location='cpu')); model = model.to(DEV).half().eval()
sums = {k: 0.0 for k in ('abs_eff','abs_res','abs_zero','sq_eff','mask_sum','mask_sq')}
mn = mnr = 1e9; mx = mxr = -1e9; n4 = 0; npm = 0; per = []
with torch.no_grad():
    for i in range(12):
        xb = X[i:i+1]; tb = T[i:i+1].float(); o = model(xb).float()
        res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
        a = {'frame_id': i, 'mae_effective': float((eff - tb).abs().mean()), 'mae_residual_only': float((res - tb).abs().mean()),
             'mae_zero_baseline': float(tb.abs().mean()), 'rmse_effective': float(((eff - tb) ** 2).mean() ** 0.5),
             'mask_mean': float(mask.mean()), 'mask_min': float(mask.min()), 'mask_max': float(mask.max()),
             'residual_min': float(res.min()), 'residual_max': float(res.max())}
        a['rel_improvement_vs_zero'] = 1.0 - a['mae_effective'] / max(1e-12, a['mae_zero_baseline']); per.append(a)
        sums['abs_eff'] += float((eff - tb).abs().sum()); sums['abs_res'] += float((res - tb).abs().sum())
        sums['abs_zero'] += float(tb.abs().sum()); sums['sq_eff'] += float(((eff - tb) ** 2).sum())
        sums['mask_sum'] += float(mask.sum()); sums['mask_sq'] += float((mask ** 2).sum())
        mn = min(mn, float(mask.min())); mx = max(mx, float(mask.max())); mnr = min(mnr, float(res.min())); mxr = max(mxr, float(res.max()))
        n4 += tb.numel(); npm += mask.numel()
mm = sums['mask_sum'] / npm
agg = {'frames': 12, 'pixels_4ch': n4, 'pixels_mask': npm, 'mae_effective': sums['abs_eff']/n4, 'mae_residual_only': sums['abs_res']/n4,
       'mae_zero_baseline': sums['abs_zero']/n4, 'rmse_effective': (sums['sq_eff']/n4) ** 0.5,
       'rel_improvement_vs_zero': 1.0 - sums['abs_eff']/sums['abs_zero'],
       'mask_mean': mm, 'mask_std': max(0.0, sums['mask_sq']/npm - mm*mm) ** 0.5, 'mask_min': mn, 'mask_max': mx,
       'residual_min': mnr, 'residual_max': mxr}
ck_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
rep = {'run': 'A64.11_holdout_eval_UNCHANGED_step2500_checkpoint', 'checkpoint': str(CKPT), 'checkpoint_sha256': ck_sha,
       'holdout': 'DVB CC BY 4.0, separate clip source frames 2500..2511 (12 frames @50fps), never in DVB60 training (frames 1500..1559)',
       'pipeline_run': 'a648_20261221_232315', 'aggregate': agg, 'per_frame': per,
       'note': 'Holdout generalization diagnostic only; no training/loss change/CoreML export/shipping. Mask still ~0.99 like overfit.'}
for p in (OUT, OUT2): p.write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_11_RESULT', json.dumps({'checkpoint_sha256': ck_sha[:16], 'aggregate': agg}, indent=1))
print('per_frame_rel', [round(x['rel_improvement_vs_zero'], 4) for x in per])
