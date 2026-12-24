import json, time, math, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

torch.backends.cudnn.benchmark = True
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')

ROOT = Path('/mnt/d/a64data/iq_ai')
TEMPORAL = Path('/mnt/d/a64data/iq_temporal')
CLIPS = {
 'flowers': TEMPORAL / 'flowers', 'courtyard': TEMPORAL / 'courtyard',
 'bonfire': ROOT / 'bonfire', 'daylight1': ROOT / 'daylight1',
 'chasing4': ROOT / 'chasing4', 'furniture': ROOT / 'furniture',
}
TRAIN = ['flowers', 'courtyard', 'bonfire', 'daylight1']
VAL = ['chasing4', 'furniture']
N = 16

def load_y(p, key):
    a = np.load(p / (key + '.npy'))[:N].astype(np.float32)
    return (a - 64.0) / 876.0  # normalize

print('loading data...', flush=True)
data = {n: (load_y(p, 'srcY'), load_y(p, 'decY')) for n, p in CLIPS.items()}
print('loaded', {n: data[n][0].shape for n in data}, flush=True)

class DSResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
    def forward(self, x):
        return x + self.pw(F.relu(self.dw(x)))

class TinyRestore(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        self.head = nn.Conv2d(1, 16, 3, padding=1)
        self.b1 = DSResBlock(16)
        self.mid = nn.Conv2d(16, c, 1)
        self.b2 = DSResBlock(c)
        self.b3 = DSResBlock(c)
        self.tail = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
    def forward(self, x):
        h = F.relu(self.head(x))
        h = self.b1(h)
        h = F.relu(self.mid(h))
        h = self.b2(h)
        h = self.b3(h)
        return self.tail(h)

model = TinyRestore(24).to(DEV)
print('params', sum(p.numel() for p in model.parameters()), 'macs/px ~', 1*16*9 + 9*16 + 16*16 + 9*24 + 24*24 + 2*(9*24+24*24) + 9*24+24 + 9*24, flush=True)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
STEPS = 2500; BATCH = 12; PATCH = 128
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-4)
rng = np.random.default_rng(12345)

def sample_batch():
    xs = np.empty((BATCH, 1, PATCH, PATCH), np.float32); ys = np.empty((BATCH, 1, PATCH, PATCH), np.float32)
    for b in range(BATCH):
        clip = TRAIN[rng.integers(0, len(TRAIN))]
        src, dec = data[clip]
        f = rng.integers(0, N)
        y = rng.integers(0, 1080 - PATCH + 1); x = rng.integers(0, 1920 - PATCH + 1)
        xs[b, 0] = dec[f, y:y + PATCH, x:x + PATCH]; ys[b, 0] = src[f, y:y + PATCH, x:x + PATCH]
        if rng.integers(0, 2): xs[b, 0] = xs[b, 0, :, ::-1]; ys[b, 0] = ys[b, 0, :, ::-1]
        if rng.integers(0, 2): xs[b, 0] = xs[b, 0, ::-1, :]; ys[b, 0] = ys[b, 0, ::-1, :]
    return torch.from_numpy(xs).to(DEV), torch.from_numpy(ys).to(DEV)

def charb(a, b, eps=1e-4): return torch.sqrt((a - b) ** 2 + eps)
def loss_fn(pred, target):
    l1 = charb(pred, target).mean()
    gx1 = pred[:, :, :, 1:] - pred[:, :, :, :-1]; gx2 = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy1 = pred[:, :, 1:, :] - pred[:, :, :-1, :]; gy2 = target[:, :, 1:, :] - target[:, :, :-1, :]
    lg = (gx1 - gx2).abs().mean() + (gy1 - gy2).abs().mean()
    res = (pred - target).abs().mean()
    return l1 + 0.5 * lg + 0.005 * res

@torch.no_grad()
def evaluate(tag):
    model.eval(); res = {}
    for clip in VAL:
        src, dec = data[clip]
        # normalize in code units for metrics
        mae_dec = 0.0; mae_out = 0.0; se_dec = 0.0; se_out = 0.0; npx = 0
        g_out = 0.0; g_ref = 0.0; g_dec = 0.0
        crops = None
        for f in range(N):
            d = torch.from_numpy(dec[f][None, None]).to(DEV); s = torch.from_numpy(src[f][None, None]).to(DEV)
            out = d + model(d)
            out = torch.clamp(out, -0.073, 1.0)  # approx code clamp
            dd = (d - s).abs(); oo = (out - s).abs()
            mae_dec += float(dd.sum()); mae_out += float(oo.sum()); se_dec += float(((d - s) ** 2).sum()); se_out += float(((out - s) ** 2).sum()); npx += d.numel()
            if f == 0:
                gx = lambda z: (z[:, :, :, 2:] - z[:, :, :, :-2]).abs().mean() + (z[:, :, 2:, :] - z[:, :, :-2, :]).abs().mean()
                g_out += float(gx(out)); g_ref += float(gx(s)); g_dec += float(gx(d))
            if f == 8:
                outn = torch.clamp(out, 0, 1)[0, 0].cpu().numpy(); sn = src[f]; dn = dec[f]
                def to8(a): return (np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
                # pick textured crop
                H, W = dn.shape; x0, y0, w, h = 640, 320, 520, 360
                sheet = np.full((h, w * 3 + 12), 20, np.uint8)
                for i, arr in enumerate((sn, dn, outn)):
                    c = to8(arr[y0:y0 + h, x0:x0 + w]); sheet[:, i * (w + 6):i * (w + 6) + w] = c
                Image.fromarray(sheet).save(ROOT / f'restore_val_{clip}_{tag}.png')
        mae_dec /= npx; mae_out /= npx
        psnr = lambda mse_norm: float(10 * math.log10(876.0 ** 2 / (mse_norm * 876.0 ** 2)))
        r = {'MAE_dec_codes': mae_dec * 876, 'MAE_out_codes': mae_out * 876,
             'PSNR_dec': float(10 * math.log10(1.0 / (se_dec / npx))), 'PSNR_out': float(10 * math.log10(1.0 / (se_out / npx))),
             'grad_out_over_ref': g_out / g_ref, 'grad_dec_over_ref': g_dec / g_ref}
        res[clip] = r
    model.train(); return res

best = None; t0 = time.time()
for step in range(1, STEPS + 1):
    x, y = sample_batch()
    pred = x + model(x)
    loss = loss_fn(pred, y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 250 == 0 or step == STEPS:
        with torch.no_grad():
            model.eval(); xv, yv = sample_batch(); lv = float(loss_fn(xv + model(xv), yv)); model.train()
        print(f'step {step} loss {float(loss):.5f} valpatch {lv:.5f} lr {sched.get_last_lr()[0]:.5f} elapsed {time.time()-t0:.1f}s', flush=True)
        if step in (1000, 2000, STEPS):
            ev = evaluate(f's{step}')
            print('EVAL', step, json.dumps(ev), flush=True)
            avg_gain = sum(v['MAE_dec_codes'] - v['MAE_out_codes'] for v in ev.values()) / len(ev)
            avg_psnr = sum(v['PSNR_out'] - v['PSNR_dec'] for v in ev.values()) / len(ev)
            if best is None or avg_psnr > best[0]:
                best = (avg_psnr, step, {k: {kk: float(vv) for kk, vv in v.items()} for k, v in ev.items()})
                torch.save(model.state_dict(), ROOT / 'tiny_restore_best.pt')
            print('  avg PSNR gain dB %.4f  avg MAE gain codes %.4f' % (avg_psnr, avg_gain), flush=True)
(ROOT / 'restore_results.json').write_text(json.dumps({'best_psnr_gain': best[0], 'best_step': best[1], 'eval': best[2], 'steps': STEPS, 'params': sum(p.numel() for p in model.parameters())}, indent=1))
print('RESTORE_DONE', flush=True)

