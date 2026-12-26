# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration v3 (Feintuning auf erweiterter Datenbasis, ChatGPT Runde 67):
Start vom v2-best.pt; Trainingsdaten = alle train-Gruppen inkl. neuer UGC-Fenster;
LR 2e-4 cosine -> 2e-5; wd 1e-4; Flip; L1 + 0.05*(1-SSIM). Dev-Eval identisch (4 Basisgruppen)."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hevc_restore_v1 import HevcRestoreV1, count_params

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/mnt/e/pxplay/work/hevc_restore_data/groups')
ap.add_argument('--init', default='/mnt/e/pxplay/work/hevc_restore_v2/best.pt')
ap.add_argument('--out', default='/mnt/e/pxplay/work/hevc_restore_v3')
ap.add_argument('--seed', type=int, default=20261227)
ap.add_argument('--steps', type=int, default=8000)
ap.add_argument('--patch', type=int, default=192)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--eval-every', type=int, default=500)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed % (2**31))
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
NF = 12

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
DEV_BASE = [g for g in DEV_G if '_w' not in g and not g.startswith('ugc_')]
print('TRAIN', len(TRAIN_G), 'DEV', len(DEV_G), 'BLIND', len(BLIND_G), '| DEV_BASE', DEV_BASE, flush=True)

def load(groups):
    # speichereffizient: direkt in vorallokierte Arrays (WSL-RAM 7.9 GB; np.stack(list) verdoppelte -> OOM)
    n = len(groups) * NF
    X = np.empty((n, 1, 1080, 1920), dtype=np.float16)
    T = np.empty((n, 1, 1080, 1920), dtype=np.float16)
    i = 0
    for g in groups:
        d = Path(a.root) / g
        for k in range(NF):
            X[i, 0] = np.load(d / ('input_%03d.npy' % k))
            T[i, 0] = np.load(d / ('target_%03d.npy' % k))
            i += 1
    return torch.from_numpy(X), torch.from_numpy(T)

t0 = time.time()
print('loading train/dev...', flush=True)
Xtr, Ttr = load(TRAIN_G)
Xdv, Tdv = load(DEV_BASE)
print('train', tuple(Xtr.shape), 'dev_base', tuple(Xdv.shape), 'load %.1fs' % (time.time() - t0), flush=True)

def ssim_term(a, b):
    C1 = 0.01 ** 2; C2 = 0.03 ** 2
    mu_a = F.avg_pool2d(a, 7, stride=1, padding=3); mu_b = F.avg_pool2d(b, 7, stride=1, padding=3)
    sa = F.avg_pool2d(a * a, 7, stride=1, padding=3) - mu_a * mu_a
    sb = F.avg_pool2d(b * b, 7, stride=1, padding=3) - mu_b * mu_b
    sab = F.avg_pool2d(a * b, 7, stride=1, padding=3) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a * mu_a + mu_b * mu_b + C1) * (sa + sb + C2))
    return 1.0 - s.mean()

def eval_crop(model, x, t):
    model.eval(); res = {}
    with torch.no_grad():
        for i in range(x.shape[0]):
            xb = x[i:i+1, :, :, 480:1440].float().to(dev)
            ob = model(xb).float().cpu()
            tb = t[i:i+1, :, :, 480:1440].float()
            res.setdefault(i // NF, []).append(((ob - tb).abs().mean().item(), (xb.float().cpu() - tb).abs().mean().item()))
    return [float(np.mean([r[0] for r in v])) for v in res.values()], [float(np.mean([r[1] for r in v])) for v in res.values()]

def eval_full(model, x, t):
    model.eval(); o = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 2):
            ob = model(x[i:i+2].float().to(dev)); o.append(ob.float().cpu())
    o = torch.cat(o)
    return (o - t.float()).abs().mean().item(), (x.float() - t.float()).abs().mean().item()

model = HevcRestoreV1().to(dev)
if a.init and Path(a.init).exists():
    ck = torch.load(a.init, map_location='cpu')
    model.load_state_dict(ck['state'])
    print('init from', a.init, 'step', ck.get('step'), 'dev_mae', ck.get('dev_mae'), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.1)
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
    xb = torch.stack(xb_l).unsqueeze(1).float().to(dev); tb = torch.stack(tb_l).unsqueeze(1).float().to(dev)
    out = model(xb)
    loss = F.l1_loss(out, tb) + 0.05 * ssim_term(out, tb)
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
print('TRAIN_V3_DONE', flush=True)
