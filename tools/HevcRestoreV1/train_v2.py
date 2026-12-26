# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration Trainingsstufe 2 (ChatGPT Runde 62/66):
Mehr unabhaengige Szenenfenster (LIVE-HDR, variierende Bitraten) + Regularisierung (weight decay,
horizontale Spiegelung), gleiche Architektur (5250 Param). Ziel: Dev+Blind < Zero-Baseline."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hevc_restore_v1 import HevcRestoreV1, count_params

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/mnt/e/pxplay/work/hevc_restore_data/groups')
ap.add_argument('--out', default='/mnt/e/pxplay/work/hevc_restore_v2')
ap.add_argument('--seed', type=int, default=20261226)
ap.add_argument('--steps', type=int, default=16000)
ap.add_argument('--patch', type=int, default=192)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--eval-every', type=int, default=500)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed % (2**31))
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
NF = 12

# Gruppen aus meta.json einsammeln
allg = {}
for d in sorted(Path(a.root).iterdir()):
    m = d / 'meta.json'
    if d.is_dir() and m.exists():
        try: meta = json.loads(m.read_text(encoding='utf-8'))
        except Exception: continue
        if len(list(d.glob('target_*.npy'))) == NF: allg[d.name] = meta
TRAIN_G = sorted([k for k, v in allg.items() if v.get('split') == 'train'])
DEV_G = sorted([k for k in allg if allg[k].get('split') == 'dev'])
BLIND_G = sorted([k for k in allg if allg[k].get('split') == 'blind'])
# DEV_EVAL: nur Basis-Dev-Gruppen (ohne _wN) fuer Vergleich mit v1
DEV_BASE = [g for g in DEV_G if '_w' not in g and not g.startswith('ugc_')]  # 4 Basis-Dev wie v1 (Vergleichbarkeit)
BLIND_BASE = [g for g in BLIND_G if '_w' not in g]
print('TRAIN', len(TRAIN_G), 'DEV', len(DEV_G), 'BLIND', len(BLIND_G), '| DEV_BASE', DEV_BASE, flush=True)

def load(groups):
    X, T = [], []
    for g in groups:
        d = Path(a.root) / g
        for i in range(NF):
            X.append(np.load(d / ('input_%03d.npy' % i)))
            T.append(np.load(d / ('target_%03d.npy' % i)))
    return torch.from_numpy(np.stack(X)[:, None]), torch.from_numpy(np.stack(T)[:, None])

t0 = time.time()
print('loading train/dev...', flush=True)
Xtr, Ttr = load(TRAIN_G)
Xdv, Tdv = load(DEV_BASE)
print('train', tuple(Xtr.shape), 'dev_base', tuple(Xdv.shape), 'load %.1fs' % (time.time() - t0), flush=True)

def ssim_loss(a, b, w=0.05):
    # einfacher lokaler SSIM-Term (7x7-Fenster) auf PQ-Luma; kleine Gewichtung
    C1 = 0.01 ** 2; C2 = 0.03 ** 2
    mu_a = F.avg_pool2d(a, 7, stride=1, padding=3); mu_b = F.avg_pool2d(b, 7, stride=1, padding=3)
    sa = F.avg_pool2d(a * a, 7, stride=1, padding=3) - mu_a * mu_a
    sb = F.avg_pool2d(b * b, 7, stride=1, padding=3) - mu_b * mu_b
    sab = F.avg_pool2d(a * b, 7, stride=1, padding=3) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a * mu_a + mu_b * mu_b + C1) * (sa + sb + C2))
    return w * (1.0 - s.mean())

def eval_crop(model, x, t):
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

def eval_full(model, x, t):
    model.eval(); o = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 2):
            Xb = x[i:i+2].float().to(dev); ob = model(Xb); o.append(ob.float().cpu())
    o = torch.cat(o)
    mo = (o - t.float()).abs().mean().item(); mz = (x.float() - t.float()).abs().mean().item()
    return mo, mz

model = HevcRestoreV1().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
best = 1e9; best_step = -1; best_state = None; log = []
rng = np.random.default_rng(a.seed)
NT = Xtr.shape[0]
t0 = time.time()
for step in range(1, a.steps + 1):
    model.train()
    idx = rng.integers(0, NT, size=a.batch)
    ys = rng.integers(0, 1080 - a.patch + 1, size=a.batch)
    xs = rng.integers(0, 1920 - a.patch + 1, size=a.batch)
    flips = rng.random(size=a.batch) < 0.5
    xb_l, tb_l = [], []
    for k, (i, y, x) in enumerate(zip(idx, ys, xs)):
        xi = Xtr[int(i), 0, int(y):int(y)+a.patch, int(x):int(x)+a.patch]
        ti = Ttr[int(i), 0, int(y):int(y)+a.patch, int(x):int(x)+a.patch]
        if flips[k]: xi = torch.flip(xi, dims=[1]); ti = torch.flip(ti, dims=[1])
        xb_l.append(xi); tb_l.append(ti)
    xb = torch.stack(xb_l).unsqueeze(1); tb = torch.stack(tb_l).unsqueeze(1)
    xb = xb.float().to(dev); tb = tb.float().to(dev)
    out = model(xb)
    loss = F.l1_loss(out, tb) + ssim_loss(out, tb, 0.05)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % a.eval_every == 0 or step == 1:
        mae, zero = eval_crop(model, Xdv, Tdv)
        dm = float(np.mean(mae)); dz = float(np.mean(zero)); rel = (dm - dz) / dz * 100.0
        rec = {'step': step, 'loss': float(loss.item()), 'dev_mae': dm, 'dev_zero': dz, 'rel_pct': rel, 'elapsed_s': round(time.time() - t0, 1)}
        log.append(rec); print(json.dumps(rec), flush=True)
        if dm < best:
            best = dm; best_step = step; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'step': step, 'state': best_state, 'dev_mae': dm, 'dev_zero': dz}, OUT / 'best.pt')
        if step % 2000 == 0:
            torch.save({'step': step, 'state': model.state_dict(), 'dev_mae': dm}, OUT / ('ckpt_%d.pt' % step))
torch.save({'step': a.steps, 'state': model.state_dict()}, OUT / 'final.pt')
if best_state is not None: model.load_state_dict(best_state)
summary = {'best_step': best_step, 'best_dev_mae': best, 'train_groups': TRAIN_G, 'dev_groups': DEV_G, 'log': log, 'dev': {}, 'blind': {}}
print('best step', best_step, 'dev_mae', best, flush=True)
for name, groups in (('dev', DEV_G), ('blind', BLIND_G)):
    for g in groups:
        try:
            X, T = load([g]); mo, mz = eval_full(model, X, T)
            summary[name][g] = {'mae_out': mo, 'mae_zero': mz, 'rel_pct': (mo - mz) / mz * 100.0}
            print(name, g, 'mae_out=%.6f zero=%.6f rel=%+.2f%%' % (mo, mz, (mo - mz) / mz * 100.0), flush=True)
        except Exception as e:
            print('eval fail', g, e, flush=True)
(OUT / 'train_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print('TRAIN_V2_DONE', flush=True)
