"""A64.10: Erster echter Trainingslauf (Technischer 60-Frame-Overfit-Test, NICHT final).
Nutzt unveraendertes V1-Datenformat / A64.8-Pipeline-Materialisierung (input/target 000..059).
Kein CoreML-Export, kein Shipping; Checkpoint ausdruecklich technischer Overfit, keine kommerziellen Gewichte.
"""
import json, hashlib, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
MAT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/mnt/e/pxplay/work/a64_materialized/dvb60')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('/mnt/f/a64data/runs/a64_10_overfit')
STEPS = int(os.environ.get('A64_STEPS', '800')); B = 8; PS = 128; LR = 1e-3; EPS = 1e-4; SEED = 20261221
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v1 import A64ResidualV1

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
DEV = torch.device('cuda')
assert torch.cuda.is_available(), 'CUDA unavailable'
t0 = time.time()
xs, ts = [], []
for i in range(60):
    a = np.load(MAT / ('input_%03d.npy' % i)); b = np.load(MAT / ('target_%03d.npy' % i))
    assert a.shape == (5, 540, 960) and a.dtype == np.float16, (i, a.shape, a.dtype)
    assert b.shape == (4, 540, 960) and b.dtype == np.float16, (i, b.shape, b.dtype)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    xs.append(torch.from_numpy(a)); ts.append(torch.from_numpy(b))
X = torch.stack(xs, 0).to(DEV).contiguous(); T = torch.stack(ts, 0).to(DEV).contiguous(); del xs, ts
print('data', tuple(X.shape), tuple(T.shape), 'prep_s', round(time.time() - t0, 2), 'cuda', torch.cuda.get_device_name(0), flush=True)

model = A64ResidualV1(); model.load_state_dict(torch.load('/mnt/e/pxplay/work/ml_a64/A64ResidualV1_init.pt', map_location='cpu'))
model = model.to(DEV).half()
opt = torch.optim.Adam(model.parameters(), lr=LR, eps=EPS)

def full_eval(tag):
    model.eval(); sums = {k: 0.0 for k in ('abs_eff','abs_res','abs_zero','sq_eff','mask_sum','mask_sq')}
    mn = mnr = 1e9; mx = mxr = -1e9; n4 = 0; npm = 0
    with torch.no_grad():
        for i in range(0, 60, 4):
            xb = X[i:i+4]; tb = T[i:i+4].float(); o = model(xb).float()
            res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
            sums['abs_eff'] += float((eff - tb).abs().sum()); sums['abs_res'] += float((res - tb).abs().sum())
            sums['abs_zero'] += float(tb.abs().sum()); sums['sq_eff'] += float(((eff - tb) ** 2).sum())
            sums['mask_sum'] += float(mask.sum()); sums['mask_sq'] += float((mask ** 2).sum())
            mn = min(mn, float(mask.min())); mx = max(mx, float(mask.max()))
            mnr = min(mnr, float(res.min())); mxr = max(mxr, float(res.max()))
            n4 += tb.numel(); npm += mask.numel()
    mm = sums['mask_sum']/max(1,npm)
    m = {'step': tag, 'pixels_4ch': n4, 'pixels_mask': npm, 'mae_effective': sums['abs_eff']/max(1,n4), 'mae_residual_only': sums['abs_res']/max(1,n4),
         'mae_zero_baseline': sums['abs_zero']/max(1,n4), 'rmse_effective': (sums['sq_eff']/max(1,n4)) ** 0.5,
         'rel_improvement_vs_zero': 1.0 - sums['abs_eff']/max(1e-12, sums['abs_zero']),
         'mask_mean': mm, 'mask_std': max(0.0, sums['mask_sq']/max(1,npm) - mm*mm) ** 0.5,
         'mask_min': mn, 'mask_max': mx, 'residual_min': mnr, 'residual_max': mxr}
    model.train(); print('EVAL', json.dumps(m), flush=True); return m

evals = [full_eval(0)]
losses = []; step_ms = []; nonfinite = 0
for step in range(1, STEPS + 1):
    model.train()
    ys = torch.randint(0, 540 - PS + 1, (B,), device=DEV); xs_ = torch.randint(0, 960 - PS + 1, (B,), device=DEV)
    idx = torch.randint(0, 60, (B,), device=DEV)
    xb = torch.stack([X[int(idx[i]), :, int(ys[i]):int(ys[i])+PS, int(xs_[i]):int(xs_[i])+PS] for i in range(B)]).contiguous()
    tb = torch.stack([T[int(idx[i]), :, int(ys[i]):int(ys[i])+PS, int(xs_[i]):int(xs_[i])+PS] for i in range(B)]).contiguous()
    torch.cuda.synchronize(); ts0 = time.time()
    o = model(xb); res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
    l_res = F.l1_loss(eff, tb); l_mask = (1.0 - mask).abs().mean(); loss = l_res + 0.02 * l_mask
    if not bool(torch.isfinite(loss)):
        nonfinite += 1; print('NONFINITE step', step, flush=True); break
    opt.zero_grad(set_to_none=True); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize(); step_ms.append((time.time() - ts0) * 1000.0); losses.append(float(loss.item()))
    if step % 50 == 0 or step == 1:
        print('step', step, 'loss', round(float(loss.item()), 6), 'l1', round(float(l_res.item()), 6),
              'mask', round(float(mask.mean().item()), 4), 'gn', round(float(gn), 4), 'ms', round(step_ms[-1], 1), flush=True)
    if step % 100 == 0:
        evals.append(full_eval(step))

final = evals[-1]; init = evals[0]
config = {
    'run': 'A64.10_dvb60_overfit_TECHNICAL_NOT_FINAL', 'license_note': 'DVB CC BY 4.0 fixture; overfit test only; no LIVE/PS5 data',
    'code_commit': os.popen('git -C /mnt/e/pxplay/work/pylux-repo rev-parse HEAD').read().strip(),
    'script': str(Path(__file__)), 'script_sha256': sha(Path(__file__)),
    'profile': 'tools/A64Train/v1_data_profile.json v1.0-frozen', 'schema_addendum': 'v1_schema_addendum1.md',
    'materialized_dir': str(MAT), 'materialized_input_sha256': [sha(MAT / ('input_%03d.npy' % i)) for i in range(60)],
    'materialized_target_sha256': [sha(MAT / ('target_%03d.npy' % i)) for i in range(60)],
    'seed': SEED, 'steps': STEPS, 'batch': B, 'patch_lowres': PS, 'optimizer': 'Adam', 'lr': LR, 'eps': EPS,
    'dtype': 'float16', 'grad_clip': 1.0, 'loss': 'L1(mask*residual, target) + 0.02*L1(mask, 1)',
    'gpu': torch.cuda.get_device_name(0), 'gpu_capability': list(torch.cuda.get_device_capability(0)),
    'torch': torch.__version__, 'cuda_version': torch.version.cuda, 'python': sys.version.split()[0],
    'model': 'A64ResidualV1 C=24', 'params': sum(p.numel() for p in model.parameters()),
    'data_prep_seconds': round(time.time() - t0, 2),
    'final_checkpoint': str(OUT / 'A64ResidualV1_dvb60_overfit.pt'),
    'limitations': ['60-frame in-sample overfit only; proves learnability, not generalization/temporal stability/quality',
                    'no holdout evaluated; separate clip holdout must be prepared/exported later',
                    'technical checkpoint, not final/commercial weights; no CoreML export, no shipping integration']
}
config['loss_history'] = losses; config['eval_history'] = evals
config['gpu_memory_allocated_MB'] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
sm = sorted(step_ms) if step_ms else [0.0]
config['step_ms_p50'] = round(sm[len(sm)//2], 2); config['step_ms_p95'] = round(sm[int(0.95 * (len(sm)-1))], 2)
config['nonfinite_steps'] = nonfinite
config['loss_first'] = losses[0] if losses else None; config['loss_last'] = losses[-1] if losses else None
config['summary'] = {'init': {k: init[k] for k in ('mae_effective','mae_zero_baseline','rel_improvement_vs_zero','mask_mean','mask_std')},
                     'final': {k: final[k] for k in ('mae_effective','mae_zero_baseline','rel_improvement_vs_zero','mask_mean','mask_std','mae_residual_only','rmse_effective')}}
# checkpoint: fp32 state for reproducibility
state32 = {k: v.float().cpu() for k, v in model.state_dict().items()}
torch.save(state32, OUT / 'A64ResidualV1_dvb60_overfit.pt')
(OUT / 'config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')
(OUT / 'metrics.json').write_text(json.dumps({'summary': config['summary'], 'evals': evals, 'loss_history': losses}, indent=1), encoding='utf-8')
Path('/mnt/e/pxplay/work/out/a64/a64_10_training_config.json').write_text(json.dumps({k: v for k, v in config.items() if k not in ('loss_history',)}, indent=1), encoding='utf-8')
print('A64_10_DONE', json.dumps({'summary': config['summary'], 'loss_first': config['loss_first'], 'loss_last': config['loss_last'],
      'step_ms_p50': config['step_ms_p50'], 'step_ms_p95': config['step_ms_p95'], 'gpu_mem_mb': config['gpu_memory_allocated_MB'],
      'nonfinite': nonfinite, 'checkpoint': config['final_checkpoint']}), flush=True)
