"""A64.15: V2-Training (DVB60, 2500 Steps, Initialisierung V1 Scale, keine Maske). Kein CoreML/Shipping."""
import json, sys, time, hashlib, os
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
REPO = Path('/mnt/e/pxplay/work/pylux-repo'); MAT = Path('/mnt/e/pxplay/work/a64_materialized/dvb60')
OUT = Path('/mnt/f/a64data/runs/a64_15_v2_overfit'); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / 'tools/A64Train')); from a64_model_v2 import A64ResidualV2, transfer_from_v1, report as v2report
V1CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt'); MASK_SCALE = 0.9882413958011831
STEPS = 2500; B = 8; PS = 128; LR = 1e-3; EPS = 1e-4; SEED = 20261221
torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.benchmark = False
DEV = torch.device('cuda'); assert torch.cuda.is_available()
t0 = time.time(); xs, ts = [], []
for i in range(60):
    a = np.load(MAT / ('input_%03d.npy' % i)); b = np.load(MAT / ('target_%03d.npy' % i))
    assert a.shape == (5, 540, 960) and b.shape == (4, 540, 960) and a.dtype == np.float16 and b.dtype == np.float16
    assert np.isfinite(a).all() and np.isfinite(b).all(); xs.append(a); ts.append(b)
X = torch.from_numpy(np.stack(xs)).to(DEV).contiguous(); T = torch.from_numpy(np.stack(ts)).to(DEV).contiguous(); del xs, ts
v1sd = torch.load(V1CKPT, map_location='cpu'); model = A64ResidualV2(); model.load_state_dict(transfer_from_v1(v1sd, MASK_SCALE)); model = model.to(DEV).half()
opt = torch.optim.Adam(model.parameters(), lr=LR, eps=EPS)
def full_eval(tag):
    model.eval(); se = 0.0; s0 = 0.0; sq = 0.0; n = 0; mn = 9e9; mx = -9e9
    with torch.no_grad():
        for i in range(0, 60, 4):
            xb = X[i:i+4]; tb = T[i:i+4].float(); o = model(xb).float()
            assert o.shape == (xb.shape[0], 4, 540, 960)
            se += float((o - tb).abs().sum()); s0 += float(tb.abs().sum()); sq += float(((o - tb) ** 2).sum())
            mn = min(mn, float(o.min())); mx = max(mx, float(o.max())); n += tb.numel()
    m = {'step': tag, 'pixels_4ch': n, 'mae_effective': se/n, 'mae_zero_baseline': s0/n, 'rmse_effective': (sq/n)**0.5,
         'rel_improvement_vs_zero': 1.0 - se/s0, 'output_min': mn, 'output_max': mx}
    model.train(); print('EVAL', json.dumps(m), flush=True); return m
evals = [full_eval(0)]; losses = []; step_ms = []; nonfinite = 0
for step in range(1, STEPS + 1):
    model.train(); ys = torch.randint(0, 540 - PS + 1, (B,), device=DEV); xs_ = torch.randint(0, 960 - PS + 1, (B,), device=DEV); idx = torch.randint(0, 60, (B,), device=DEV)
    xb = torch.stack([X[int(idx[i]), :, int(ys[i]):int(ys[i])+PS, int(xs_[i]):int(xs_[i])+PS] for i in range(B)]).contiguous()
    tb = torch.stack([T[int(idx[i]), :, int(ys[i]):int(ys[i])+PS, int(xs_[i]):int(xs_[i])+PS] for i in range(B)]).contiguous()
    torch.cuda.synchronize(); ts0 = time.time(); o = model(xb); loss = F.l1_loss(o, tb)
    if not bool(torch.isfinite(loss)): nonfinite += 1; print('NONFINITE', step, flush=True); break
    opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize(); step_ms.append((time.time()-ts0)*1000.0); losses.append(float(loss.item()))
    if step % 100 == 0 or step == 1: print('step', step, 'loss', round(float(loss.item()), 6), 'gn', round(float(gn), 4), 'ms', round(step_ms[-1], 1), flush=True)
    if step % 100 == 0: evals.append(full_eval(step))
sm = sorted(step_ms)
cfg = {'run': 'A64.15_v2_dvb60_overfit_TECHNICAL_NOT_FINAL', 'model': 'A64ResidualV2 C=24 (4ch, no mask)', 'arch': v2report(),
       'init': 'V1 step2500 transferred scale 0.9882413958011831 (tails x scale); V1 checkpoint sha256=' + hashlib.sha256(V1CKPT.read_bytes()).hexdigest(),
       'seed': SEED, 'steps': STEPS, 'batch': B, 'patch': PS, 'optimizer': 'Adam', 'lr': LR, 'eps': EPS, 'dtype': 'float16', 'grad_clip': 1.0,
       'loss': 'L1(prediction, target)', 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda,
       'python': sys.version.split()[0], 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'train_input_sha256_head': [hashlib.sha256((MAT/('input_%03d.npy'%i)).read_bytes()).hexdigest()[:16] for i in range(3)],
       'data_prep_s': round(time.time()-t0,2), 'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None,
       'step_ms_p50': round(sm[len(sm)//2],2), 'step_ms_p95': round(sm[int(0.95*(len(sm)-1))],2), 'nonfinite_steps': nonfinite,
       'gpu_mem_mb': round(torch.cuda.max_memory_allocated()/1048576.0,1), 'eval_history': evals, 'per_frame_loss': losses}
state32 = {k: v.float().cpu() for k, v in model.state_dict().items()}; torch.save(state32, OUT / 'A64ResidualV2_dvb60_overfit.pt')
(OUT / 'config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8'); (OUT / 'metrics.json').write_text(json.dumps({'evals': evals, 'losses': losses}, indent=1), encoding='utf-8')
print('A64_15_TRAIN_DONE', json.dumps({'init_rel': evals[0]['rel_improvement_vs_zero'], 'final_rel': evals[-1]['rel_improvement_vs_zero'],
      'loss_first': cfg['loss_first'], 'loss_last': cfg['loss_last'], 'nonfinite': nonfinite, 'checkpoint': str(OUT / 'A64ResidualV2_dvb60_overfit.pt')}), flush=True)
