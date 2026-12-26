# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration v1 Training (GPU WSL). Patch 192, Batch 8, Adam 1e-3.
Dev-Eval alle 250 Steps: 4 Dev-Gruppen, je 4 Frames, zentrale 540x960 Region, MAE vs Zero-Baseline."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hevc_restore_v1 import HevcRestoreV1, count_params

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/mnt/e/pxplay/work/hevc_restore_data/groups')
ap.add_argument('--out', default='/mnt/e/pxplay/work/hevc_restore_out')
ap.add_argument('--seed', type=int, default=20261226)
ap.add_argument('--steps', type=int, default=9000)
ap.add_argument('--patch', type=int, default=192)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--width', type=int, default=1920)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed % (2**31))
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
TRAIN_G = ['netflix_sparks','netflix_meridian','netflix_chimera','live_hdr_Bonfire','live_hdr_Furniture','live_hdr_Daylight1']
DEV_G = ['netflix_nocturne','live_hdr_CourtYard','live_hdr_Flowers','live_hdr_Chasing4']
NF = 12

def load(groups, n_w=1920, n_h=1080):
    X, T = [], []
    for g in groups:
        d = Path(a.root) / g
        for i in range(NF):
            x = np.load(d / ('input_%03d.npy' % i)).astype(np.float16)
            t = np.load(d / ('target_%03d.npy' % i)).astype(np.float16)
            if x.shape != (n_h, n_w): raise RuntimeError((g, i, x.shape))
            X.append(x); T.append(t)
    return torch.from_numpy(np.stack(X)[:, None]), torch.from_numpy(np.stack(T)[:, None])

t0 = time.time()
print('loading data...', flush=True)
Xtr, Ttr = load(TRAIN_G)
Xdv, Tdv = load(DEV_G)
print('train', tuple(Xtr.shape), 'dev', tuple(Xdv.shape), 'load %.1fs' % (time.time() - t0), flush=True)

def eval_full(model, x, t):
    model.eval()
    with torch.no_grad():
        n = x.shape[0]; o = []
        for i in range(0, n, 2):
            xb = x[i:i+2].float().to(dev); ob = model(xb); o.append(ob.float().cpu())
        o = torch.cat(o)
    mae_out = (o - t.float()).abs().mean().item()
    mae_zero = (x.float() - t.float()).abs().mean().item()
    return mae_out, mae_zero

def eval_crop(model, x, t):
    # zentrale 540x960 Region, schneller Dev-Check
    model.eval(); res = {}
    with torch.no_grad():
        for i in range(x.shape[0]):
            xb = x[i:i+1, :, :, 480:1440].float().to(dev)
            ob = model(xb).float().cpu()
            tb = t[i:i+1, :, :, 480:1440].float()
            res.setdefault(i // NF, []).append(((ob - tb).abs().mean().item(), (xb.float().cpu() - tb).abs().mean().item()))
    out = [float(np.mean([r[0] for r in v])) for v in res.values()]
    zero = [float(np.mean([r[1] for r in v])) for v in res.values()]
    return out, zero

model = HevcRestoreV1().to(dev)
print('params', count_params(model), 'device', dev, flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
best = 1e9; best_state = None; log = []
rng = np.random.default_rng(a.seed)
NT = Xtr.shape[0]
t0 = time.time()
for step in range(1, a.steps + 1):
    model.train()
    # balanced batch across 6 train groups
    idx = rng.integers(0, NT, size=a.batch)
    ys = rng.integers(0, 1080 - a.patch + 1, size=a.batch)
    xs = rng.integers(0, 1920 - a.patch + 1, size=a.batch)
    xb = torch.stack([Xtr[int(i), 0:1, int(y):int(y)+a.patch, int(x):int(x)+a.patch] for i, y, x in zip(idx, ys, xs)])
    tb = torch.stack([Ttr[int(i), 0:1, int(y):int(y)+a.patch, int(x):int(x)+a.patch] for i, y, x in zip(idx, ys, xs)])
    xb = xb.float().to(dev); tb = tb.float().to(dev)
    out = model(xb)
    loss = F.l1_loss(out, tb)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == 1:
        mae, zero = eval_crop(model, Xdv, Tdv)
        dm = float(np.mean(mae)); dz = float(np.mean(zero)); rel = (dm - dz) / dz * 100.0
        rec = {'step': step, 'loss': float(loss.item()), 'dev_mae': dm, 'dev_zero': dz, 'rel_pct': rel, 'elapsed_s': round(time.time() - t0, 1)}
        log.append(rec); print(json.dumps(rec), flush=True)
        if dm < best:
            best = dm; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'step': step, 'state': best_state, 'dev_mae': dm, 'dev_zero': dz}, OUT / 'best.pt')
        if step % 1000 == 0:
            torch.save({'step': step, 'state': model.state_dict(), 'dev_mae': dm}, OUT / ('ckpt_%d.pt' % step))
torch.save({'step': a.steps, 'state': model.state_dict()}, OUT / 'final.pt')
if best_state is not None: model.load_state_dict(best_state)
# full-frame eval on dev + blind
BLIND_G = ['live_hdr_firework','live_hdr_football1','live_hdr_Porsche']
summary = {'best_dev_crop_mae': best, 'log': log, 'dev': {}, 'blind': {}}
for name, groups in (('dev', DEV_G), ('blind', BLIND_G)):
    for g in groups:
        try:
            X, T = load([g])
            mo, mz = eval_full(model, X, T)
            summary[name][g] = {'mae_out': mo, 'mae_zero': mz, 'rel_pct': (mo - mz) / mz * 100.0}
            print(name, g, 'mae_out=%.6f zero=%.6f rel=%.2f%%' % (mo, mz, (mo - mz) / mz * 100.0), flush=True)
        except Exception as e:
            print('eval fail', g, e, flush=True)
(OUT / 'train_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print('TRAIN_DONE', flush=True)
