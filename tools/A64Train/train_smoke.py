import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v1 import A64ResidualV1

FRAMES = Path('/mnt/f/a64data/frames')
OUT_F = Path('/mnt/f/a64data/runs')
OUT_E = Path('/mnt/e/pxplay/work/out/a64')
OUT_F.mkdir(parents=True, exist_ok=True); OUT_E.mkdir(parents=True, exist_ok=True)

CLIPS = {
    'train': ['02c3ffe518d2a7511077ca2c1221b236', '09fbab74b767d864bfcee81b03fcc2c5'],
    'val':   ['0b9d7294500a05f0a5bd79bce9e7ff89'],
    'test':  ['05e02d3fc5f0ebd75a1afeb7714798ed'],
}
RES = 0.12
DEV = torch.device('cuda')
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)

def build_pairs(clips, max_frames=30):
    xs, ts = [], []
    for cid in clips:
        files = sorted((FRAMES / cid).glob('*.npy'))[:max_frames]
        for fp in files:
            y16 = np.load(fp)
            y = torch.from_numpy(y16.astype(np.float32) / 1023.0).to(DEV)[None, None]  # [1,1,1080,1920] PQ code normalized
            ref = F.interpolate(y, size=(1537, 2732), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            # Simulierter Remote-Play-Stream: native 1080p -> 720p -> 1080p (weicher Decode)
            s720 = F.interpolate(y, size=(720, 1280), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            stream = F.interpolate(s720, size=(1080, 1920), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            # Spatial-Surrogat im Smoke-Run: bilineare 1080p->2732x1537-Basis (kein MetalFX auf GTX 1060)
            spatial = F.interpolate(stream, size=(1537, 2732), mode='bilinear', align_corners=False).clamp(0.0, 1.0)
            target_hi = (ref - spatial).clamp(-RES, RES)
            target_low = F.pixel_unshuffle(F.interpolate(target_hi, size=(1080, 1920), mode='bilinear', align_corners=False), 2)[0].half()
            in4 = F.pixel_unshuffle(stream, 2)[0]
            guide = F.interpolate(spatial, size=(540, 960), mode='bilinear', align_corners=False)[0]
            xin = torch.cat([in4, guide], dim=0).half()
            xs.append(xin); ts.append(target_low)
    return torch.stack(xs, dim=0).contiguous(), torch.stack(ts, dim=0).contiguous()

t0 = time.time()
with torch.no_grad():
    xtr, ttr = build_pairs(CLIPS['train'], 30)
    xva, tva = build_pairs(CLIPS['val'], 30)
    xte, tte = build_pairs(CLIPS['test'], 30)
torch.cuda.synchronize()
prep_s = time.time() - t0
print('pairs', tuple(xtr.shape), tuple(ttr.shape), tuple(xva.shape), tuple(xte.shape),
      'prep_s', round(prep_s, 2), 'x range', float(xtr.min()), float(xtr.max()), 't range', float(ttr.min()), float(ttr.max()), flush=True)

def sample_batch(x, t, B, ps, train=True, gen=None):
    N, C, H, W = x.shape
    if train:
        ys = torch.randint(0, H - ps + 1, (B,), device=x.device)
        xs = torch.randint(0, W - ps + 1, (B,), device=x.device)
        idx = torch.randint(0, N, (B,), device=x.device)
    else:
        gen = gen or torch.Generator(device=x.device).manual_seed(1234)
        ys = torch.randint(0, H - ps + 1, (B,), device=x.device, generator=gen)
        xs = torch.randint(0, W - ps + 1, (B,), device=x.device, generator=gen)
        idx = torch.randint(0, N, (B,), device=x.device, generator=gen)
    xb = torch.stack([x[int(idx[i]), :, int(ys[i]):int(ys[i]) + ps, int(xs[i]):int(xs[i]) + ps] for i in range(B)])
    tb = torch.stack([t[int(idx[i]), :, int(ys[i]):int(ys[i]) + ps, int(xs[i]):int(xs[i]) + ps] for i in range(B)])
    if train:
        flip = torch.rand(B, device=x.device) < 0.5
        for i in range(B):
            if flip[i]:
                xb[i] = torch.flip(xb[i], dims=[2]); tb[i] = torch.flip(tb[i], dims=[2])
        flip2 = torch.rand(B, device=x.device) < 0.5
        for i in range(B):
            if flip2[i]:
                xb[i] = torch.flip(xb[i], dims=[1]); tb[i] = torch.flip(tb[i], dims=[1])
    return xb.contiguous(), tb.contiguous()

def eval_patches(model, x, t, n=8, B=8, ps=128):
    model.eval()
    with torch.no_grad():
        gen = torch.Generator(device=x.device).manual_seed(4321)
        xb, tb = sample_batch(x, t, B, ps, train=False, gen=gen)
        out = model(xb)
        eff = out[:, :4] * out[:, 4:5]
        l1 = F.l1_loss(eff, tb).item()
        l1_unmasked = F.l1_loss(out[:, :4], tb).item()
        mask_mean = out[:, 4:5].mean().item()
    return {'val_l1_masked': l1, 'val_l1_residual_only': l1_unmasked, 'val_mask_mean': mask_mean}

model = A64ResidualV1()
sd = torch.load('/mnt/e/pxplay/work/ml_a64/A64ResidualV1_init.pt', map_location='cpu')
model.load_state_dict(sd)
model = model.to(DEV).half()
print('params', sum(p.numel() for p in model.parameters()), flush=True)
init_val = eval_patches(model, xva, tva)
init_test = eval_patches(model, xte, tte)
print('init_val', init_val, 'init_test', init_test, flush=True)

opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
STEPS = 100; B = 8; PS = 128
losses = []; step_ms = []; nonfinite = 0
ones = torch.ones((), device=DEV, dtype=torch.float16)
for step in range(1, STEPS + 1):
    model.train()
    xb, tb = sample_batch(xtr, ttr, B, PS, train=True)
    torch.cuda.synchronize(); ts = time.time()
    out = model(xb)
    eff = out[:, :4] * out[:, 4:5]
    l_res = F.l1_loss(eff, tb)
    l_mask = (1.0 - out[:, 4:5]).abs().mean()
    loss = l_res + 0.02 * l_mask
    if not bool(torch.isfinite(loss)):
        nonfinite += 1; print('NONFINITE step', step, flush=True); break
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize(); dt = (time.time() - ts) * 1000.0
    step_ms.append(dt); losses.append(float(loss.item()))
    if step % 10 == 0 or step == 1:
        print('step', step, 'loss', round(float(loss.item()), 5), 'l_res', round(float(l_res.item()), 5),
              'mask', round(float(out[:, 4:5].mean().item()), 4), 'gn', round(float(gn), 4), 'ms', round(dt, 1), flush=True)

final_val = eval_patches(model, xva, tva)
final_test = eval_patches(model, xte, tte)
model_fp32 = A64ResidualV1()
model_fp32.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
torch.save(model_fp32.state_dict(), OUT_F / 'A64ResidualV1_smoke.pt')
step_sorted = sorted(step_ms)
rep = {
    'run': 'A64.6_smoke_train_only_not_for_shipping',
    'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0), 'gpu_capability': list(torch.cuda.get_device_capability(0)),
    'model': 'A64ResidualV1 (C=24)', 'params': sum(p.numel() for p in model.parameters()),
    'train_frames': int(xtr.shape[0]), 'val_frames': int(xva.shape[0]), 'test_frames': int(xte.shape[0]),
    'train_clips': CLIPS['train'], 'val_clips': CLIPS['val'], 'test_clips': CLIPS['test'],
    'patch_lowres': PS, 'batch': B, 'steps': STEPS, 'optimizer': 'Adam lr=1e-3 eps=1e-4', 'dtype': 'float16',
    'loss': 'L1(mask*res, target) + 0.02*L1(mask, 1)', 'res_scale': RES,
    'data_surrogate': 'native 1080p PQ -> bicubic 2732x1537 ref; stream 1080p->720p->1080p bicubic; Spatial surrogate bilinear 1080p->2732x1537; target residual downsampled+pixel_unshuffle',
    'prep_seconds': round(prep_s, 2),
    'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None,
    'loss_last10_mean': round(float(np.mean(losses[-10:])), 6) if losses else None,
    'step_ms_p50': round(step_sorted[len(step_sorted)//2], 2) if step_sorted else None,
    'step_ms_p95': round(step_sorted[int(0.95 * (len(step_sorted)-1))], 2) if step_sorted else None,
    'nonfinite_steps': nonfinite,
    'val_init': init_val, 'val_final': final_val, 'test_init': init_test, 'test_final': final_test,
    'max_memory_allocated_MB': round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
    'weights': str(OUT_F / 'A64ResidualV1_smoke.pt'),
}
(OUT_E / 'train_smoke.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
(OUT_F / 'train_smoke.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps(rep, indent=1))
