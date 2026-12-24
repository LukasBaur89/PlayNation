import json, time, math, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, '/mnt/e/pxplay/work')
from iq003_utils import (DEV, W, H, TW, TH, SX, SY, resize_lanczos, to_dev_norm, psnr_codes, mae_codes,
                         hf_error, halo_stats, grad_energy)

torch.backends.cudnn.benchmark = True
ROOT = Path('/mnt/f/a64data/iq003')
CLIPS = ROOT / 'clips'
TRAIN = ['Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework']
VAL = ['Daylight1']
TEST = ['Flowers', 'Porsche']
FRAMES = 12
IN_P, TGT_P = 192, 273
STEPS = 12000
BATCH = 16
EVAL_EVERY = 500
EARLY_STOP_EVALS = 4

class RFDB(nn.Module):
    """RFDN-lite residual block: depthwise 3x3 + pointwise 1x1 (+2 px RF per block)."""
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
    def forward(self, x):
        return x + self.pw(F.relu(self.dw(x)))

class RFDNLite(nn.Module):
    """C=24, 6 residual blocks (DW3x3+PW1x1), pre-tail DW3x3 -> RF >= 17 input px; output residual + confidence at target res."""
    def __init__(self, c=24, blocks=6):
        super().__init__()
        self.head = nn.Conv2d(1, c, 3, padding=1)
        self.blocks = nn.ModuleList([RFDB(c) for _ in range(blocks)])
        self.pre_tail = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.tail = nn.Conv2d(c, 2, 3, padding=1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
        self.rmax = 0.10
    def features(self, x):
        h = self.head(x)
        for b in self.blocks:
            h = b(h)
        return F.relu(self.pre_tail(h))
    def forward(self, x, base, out_size):
        f = self.features(x)
        up = F.interpolate(f, size=out_size, mode='bilinear', align_corners=False)
        o = self.tail(up)
        resid = torch.tanh(o[:, 0:1]) * self.rmax
        conf = torch.sigmoid(o[:, 1:2])
        return base + conf * resid, conf, resid

def charb(a, b, eps=1e-4):
    return torch.sqrt((a - b) ** 2 + eps)

def grad_multi(a, b):
    tot = 0.0
    for s in (1, 2, 4):
        if s > 1:
            aa = F.avg_pool2d(a, s, s); bb = F.avg_pool2d(b, s, s)
        else:
            aa, bb = a, b
        gx = (aa[:, :, :, 1:] - aa[:, :, :, :-1]).abs().mean() + (aa[:, :, 1:, :] - aa[:, :, :-1, :]).abs().mean()
        gx_t = (bb[:, :, :, 1:] - bb[:, :, :, :-1]).abs().mean() + (bb[:, :, 1:, :] - bb[:, :, :-1, :]).abs().mean()
        tot = tot + (gx - gx_t).abs()
    return tot / 3.0

def lap_loss(a, b):
    def lap(x):
        return (4 * x[:, :, 1:-1, 1:-1] - x[:, :, :-2, 1:-1] - x[:, :, 2:, 1:-1] - x[:, :, 1:-1, :-2] - x[:, :, 1:-1, 2:]).abs()
    la, lb = lap(a), lap(b)
    # normalized per-channel contrast
    return (la - lb).abs().mean()

def halo_loss(pred, target, k=7):
    pad = k // 2
    mx = F.max_pool2d(target, k, 1, pad)
    mn = -F.max_pool2d(-target, k, 1, pad)
    over = torch.relu(pred - mx) + torch.relu(mn - pred)
    return over.mean()

def loss_fn(pred, target):
    l_ch = charb(pred, target).mean()
    l_gr = grad_multi(pred, target)
    l_ha = halo_loss(pred, target)
    l_pe = lap_loss(pred, target)
    return 1.0 * l_ch + 0.10 * l_gr + 0.02 * l_ha + 0.02 * l_pe, {'charb': float(l_ch.detach()), 'grad': float(l_gr.detach()), 'halo': float(l_ha.detach()), 'perc_proxy': float(l_pe.detach())}

# ---------------- data ----------------
_cache = {}
def get_arrays(name):
    if name not in _cache:
        dec = np.load(CLIPS / name / 'dec.npy', mmap_mode='r')
        tgt = np.load(CLIPS / name / 'target.npy', mmap_mode='r')
        # copy into RAM (uint16; ~150 MB per clip) to avoid random HDD reads in the sampling loop
        _cache[name] = (np.array(dec), np.array(tgt))
    return _cache[name]

rng = np.random.default_rng(20261224)

def sample_batch():
    xs = np.empty((BATCH, 1, IN_P, IN_P), np.float32)
    ys = np.empty((BATCH, 1, TGT_P, TGT_P), np.float32)
    # exact aligned target grid for a 192-px input patch upsampled to 273 px (full-frame scale SX/SY, align_corners=False)
    gi = np.arange(TGT_P, dtype=np.float32)
    for b in range(BATCH):
        name = TRAIN[rng.integers(0, len(TRAIN))]
        dec, tgt = get_arrays(name)
        f = rng.integers(0, FRAMES)
        y = rng.integers(0, H - IN_P + 1); x = rng.integers(0, W - IN_P + 1)
        d = dec[f, y:y + IN_P, x:x + IN_P].astype(np.float32)
        # target patch: bilinear sample target at the exact coordinates the full-frame model would reconstruct
        gy = np.clip((y + (gi + 0.5) * (IN_P / TGT_P)) * SY - 0.5, 0, TH - 1.001)
        gx = np.clip((x + (gi + 0.5) * (IN_P / TGT_P)) * SX - 0.5, 0, TW - 1.001)
        x0 = gx.astype(np.int32); y0 = gy.astype(np.int32)
        wx = (gx - x0)[None, :]; wy = (gy - y0)[:, None]
        tf = tgt[f]
        t00 = tf[np.ix_(y0, x0)].astype(np.float32)
        t01 = tf[np.ix_(y0, x0 + 1)].astype(np.float32)
        t10 = tf[np.ix_(y0 + 1, x0)].astype(np.float32)
        t11 = tf[np.ix_(y0 + 1, x0 + 1)].astype(np.float32)
        t = (t00 * (1 - wx) + t01 * wx) * (1 - wy) + (t10 * (1 - wx) + t11 * wx) * wy
        if rng.integers(0, 2):
            d = d[:, ::-1]; t = t[:, ::-1]
        if rng.integers(0, 2):
            d = d[::-1, :]; t = t[::-1, :]
        xs[b, 0] = (d - 64.0) / 876.0
        ys[b, 0] = (t - 64.0) / 876.0
    return torch.from_numpy(xs).to(DEV), torch.from_numpy(ys).to(DEV)

@torch.no_grad()
def infer_full(model, d_norm, base_norm=None):
    model.eval()
    if base_norm is None:
        base_norm = resize_lanczos(d_norm, TH, TW)
    f = model.features(d_norm)
    up = F.interpolate(f, size=(TH, TW), mode='bilinear', align_corners=False)
    o = model.tail(up)
    resid = torch.tanh(o[:, 0:1]) * model.rmax
    conf = torch.sigmoid(o[:, 1:2])
    out = base_norm + conf * resid
    return out, conf, resid, base_norm

@torch.no_grad()
def eval_clip(model, name, frames, save_crops=None):
    model.eval()
    dec, tgt = get_arrays(name)
    rows = []; outs = []; tgts = []
    for f in frames:
        d = to_dev_norm(dec[f]); t = to_dev_norm(tgt[f])
        out, conf, resid, base = infer_full(model, d)
        row = {
            'frame': int(f),
            'psnr_base': psnr_codes(base, t), 'psnr_out': psnr_codes(out, t),
            'mae_base': mae_codes(base, t), 'mae_out': mae_codes(out, t),
            'grad_base': grad_energy(base) / max(grad_energy(t), 1e-9),
            'grad_out': grad_energy(out) / max(grad_energy(t), 1e-9),
            'conf_mean': float(conf.mean()), 'resid_abs_mean_codes': float((resid * conf).abs().mean() * 876.0),
        }
        hf_b, hf_t = hf_error(base, t); hf_o, _ = hf_error(out, t)
        row['hf_target_rms_codes'] = hf_t
        row['hf_err_base_codes'] = hf_b; row['hf_err_out_codes'] = hf_o
        row['hf_err_ratio'] = hf_o / max(hf_b, 1e-9)
        row['hf_err_base_rel_target'] = hf_b / max(hf_t, 1e-9)
        hb = halo_stats(base, t); ho = halo_stats(out, t)
        row['halo_base_p95'] = hb['p95']; row['halo_out_p95'] = ho['p95']
        row['halo_base_mean'] = hb['mean']; row['halo_out_mean'] = ho['mean']
        rows.append(row)
        if save_crops is not None and f == save_crops:
            outs.append(out); tgts.append((t, base))
    agg = {}
    for k in rows[0]:
        if k == 'frame': continue
        agg[k] = float(np.mean([r[k] for r in rows]))
    agg['n_frames'] = len(rows)
    agg['hf_err_reduction_pct'] = (1.0 - agg['hf_err_ratio']) * 100.0
    # temporal flicker: consecutive frames in frames list if contiguous
    if len(frames) >= 2 and all(frames[i + 1] == frames[i] + 1 for i in range(len(frames) - 1)):
        # recompute outputs for contiguity
        fl_out = 0.0; fl_base = 0.0; fl_tgt = 0.0; n = 0
        prev = None
        for f in frames:
            d = to_dev_norm(dec[f]); t = to_dev_norm(tgt[f])
            out, _, _, base = infer_full(model, d)
            if prev is not None:
                fl_out += float(((out - prev[0]) - (t - prev[2])).abs().mean() * 876.0)
                fl_base += float(((base - prev[1]) - (t - prev[2])).abs().mean() * 876.0)
                fl_tgt += float((t - prev[2]).abs().mean() * 876.0); n += 1
            prev = (out, base, t)
        agg['flicker_err_vs_tgt_base'] = fl_base / n; agg['flicker_err_vs_tgt_out'] = fl_out / n; agg['flicker_motion_ref'] = fl_tgt / n
        agg['flicker_ratio_out_over_base'] = agg['flicker_err_vs_tgt_out'] / max(agg['flicker_err_vs_tgt_base'], 1e-9)
    if save_crops is not None and outs:
        out = outs[0]; t, base = tgts[0]
        def to8(a):
            v = (torch.clamp(a, 0, 1)[0, 0].cpu().numpy())
            # display-referred approx: PQ code domain -> gamma 2.2 preview
            return (v ** (1 / 2.2) * 255.0).astype(np.uint8)
        # textured crop
        crop = init_crop(name)
        y0, x0, h, w = crop
        panels = [to8(t)[y0:y0 + h, x0:x0 + w], to8(base)[y0:y0 + h, x0:x0 + w], to8(out)[y0:y0 + h, x0:x0 + w]]
        gap = 6
        sheet = np.full((h, w * 3 + gap * 2), 20, np.uint8)
        for i, p in enumerate(panels):
            sheet[:, i * (w + gap):i * (w + gap) + w] = p
        Image.fromarray(sheet).save(ROOT / f'sr_{name}_f{save_crops}_crop.png')
    return agg, rows

def init_crop(name):
    # textured region approx center-right; fixed per clip
    return {'Flowers': (380, 700, 420, 600), 'Porsche': (360, 760, 420, 600), 'Daylight1': (320, 640, 420, 600)}.get(name, (360, 700, 420, 600))

def main():
    model = RFDNLite(c=24, blocks=6).to(DEV)
    nparams = sum(p.numel() for p in model.parameters())
    print('params', nparams, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=5e-5)
    val_frames_quick = [0, 2, 4, 6, 8, 10]
    best = {'val_psnr': -1e9, 'step': 0}
    bad_evals = 0; t0 = time.time(); history = []
    work = ROOT / 'sr'; work.mkdir(exist_ok=True)
    for step in range(1, STEPS + 1):
        model.train()
        x, y = sample_batch()
        base = resize_lanczos(x, TGT_P, TGT_P)
        pred, conf, resid = model(x, base, (TGT_P, TGT_P))
        loss, parts = loss_fn(pred, y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0:
            print(f'step {step} loss {float(loss):.5f} parts {parts} lr {sched.get_last_lr()[0]:.5f} elapsed {time.time()-t0:.1f}s', flush=True)
        if step % EVAL_EVERY == 0:
            ev, _ = eval_clip(model, VAL[0], val_frames_quick)
            gain = ev['psnr_out'] - ev['psnr_base']
            rec = {'step': step, 'val_psnr_base': ev['psnr_base'], 'val_psnr_out': ev['psnr_out'], 'psnr_gain': gain,
                   'hf_err_ratio': ev['hf_err_ratio'], 'mae_base': ev['mae_base'], 'mae_out': ev['mae_out'],
                   'conf_mean': ev['conf_mean'], 'grad_base': ev['grad_base'], 'grad_out': ev['grad_out'],
                   'loss': float(loss), 'elapsed_s': time.time() - t0}
            history.append(rec)
            print('EVAL', json.dumps(rec), flush=True)
            if gain > best['val_psnr']:
                best = {'val_psnr': gain, 'step': step, 'val': ev}
                torch.save(model.state_dict(), work / 'rfdn_lite_best.pt')
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= EARLY_STOP_EVALS:
                    print('EARLY STOP at', step, 'no val improvement for', bad_evals * EVAL_EVERY, 'steps', flush=True)
                    break
    # load best & final eval
    model.load_state_dict(torch.load(work / 'rfdn_lite_best.pt', map_location=DEV))
    final = {'params': nparams, 'best_step': best['step'], 'best_val_psnr_gain': best['val_psnr'],
             'steps_run': step, 'history': history, 'val_full': {}, 'test': {}}
    ev_val, _ = eval_clip(model, VAL[0], list(range(FRAMES)), save_crops=6)
    final['val_full'][VAL[0]] = ev_val
    print('VAL_FULL', json.dumps(ev_val), flush=True)
    for name in TEST:
        ev, rows = eval_clip(model, name, list(range(FRAMES)), save_crops=6)
        final['test'][name] = ev
        print('TEST', name, json.dumps(ev), flush=True)
    # HUD negative test on TEST clips: synthetic HUD/text overlay on frame 6
    final['hud_test'] = {}
    for name in TEST:
        r = hud_test(model, name, frame=6)
        final['hud_test'][name] = r
        print('HUD', name, json.dumps(r), flush=True)
    (work / 'sr_results.json').write_text(json.dumps(final, indent=1))
    print('SR_TRAIN_DONE', flush=True)

@torch.no_grad()
def hud_test(model, name, frame=6):
    """Overlay synthetic HUD/text (white 203 nits PQ code) on target and (downsampled) input; check SR does not alter HUD."""
    model.eval()
    dec, tgt = get_arrays(name)
    d_codes = dec[frame].astype(np.float32)
    t_codes = tgt[frame].astype(np.float32)
    # create overlay mask at target resolution using PIL
    im = Image.new('L', (TW, TH), 0); dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=44)
        font_s = ImageFont.load_default(size=26)
    except Exception:
        font = ImageFont.load_default(); font_s = font
    dr.rectangle([60, 60, 560, 190], outline=255, width=5)
    dr.text((80, 78), 'HP 100/100  AMMO 30', fill=255, font=font)
    dr.text((80, 138), 'SCORE 1234567  TIME 12:45', fill=255, font=font_s)
    dr.rectangle([TW - 560, TH - 150, TW - 60, TH - 60], outline=255, width=4)
    dr.text((TW - 540, TH - 132), 'MINIMAP  N  E  S  W', fill=255, font=font_s)
    for i in range(9):
        dr.rectangle([TW // 2 - 70 + i * 16, TH // 2 - 3, TW // 2 - 60 + i * 16, TH // 2 + 3], fill=255)
    dr.ellipse([TW // 2 - 22, TH // 2 - 22, TW // 2 + 22, TH // 2 + 22], outline=255, width=4)
    mask_t = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).to(DEV)
    # HUD target opacity 50% (text edges softer)
    # PQ code for 203 nits: normalized signal = ST2084 inverse
    m1 = 2610.0 / 16384.0; m2 = 2523.0 / 4096.0 * 128.0; c1 = 3424.0 / 4096.0; c2 = 2413.0 / 4096.0 * 32.0; c3 = 2392.0 / 4096.0 * 32.0
    L = 203.0 / 10000.0
    Y = ((c1 + c2 * L ** (1 / m2)) / (1 + c3 * L ** (1 / m2))) ** (1 / m1)
    hud_norm = float(Y)  # normalized PQ signal ~0.58
    alpha_t = mask_t * 0.90
    t_codes = t_codes * (1 - alpha_t.cpu().numpy()) + (hud_norm * 876.0 + 64.0) * alpha_t.cpu().numpy()
    # downsampled overlay for input (area-average the mask to 1080p then apply)
    mask_i = F.interpolate(mask_t[None, None], size=(H, W), mode='area')[0, 0] * 0.90
    d_codes = d_codes * (1 - mask_i.cpu().numpy()) + (hud_norm * 876.0 + 64.0) * mask_i.cpu().numpy()
    d = torch.from_numpy((d_codes - 64.0) / 876.0).to(DEV)[None, None]
    t = torch.from_numpy((t_codes - 64.0) / 876.0).to(DEV)[None, None]
    out, conf, resid, base = infer_full(model, d)
    hud_mask_t = (mask_t > 0.5)
    # dilate HUD region? use soft mask weighting
    wmask = mask_t.clamp_min(0.0)
    def wmae(a, b):
        return float((((a - b) * 876.0).abs() * wmask).sum() / wmask.sum().clamp_min(1.0))
    def over(a, b):
        # overshoot beyond local target range inside HUD
        return float((((a - b) * 876.0).abs() * wmask).sum() / wmask.sum().clamp_min(1.0))
    res = {
        'hud_pixels_target': int(hud_mask_t.sum().item()),
        'hud_wmae_base_codes': wmae(base, t), 'hud_wmae_out_codes': wmae(out, t),
        'hud_wmae_base_vs_clean_target_codes': wmae(base, torch.from_numpy((tgt[frame].astype(np.float32) - 64.0) / 876.0).to(DEV)[None, None]),
        'hud_wmae_out_vs_clean_target_codes': wmae(out, torch.from_numpy((tgt[frame].astype(np.float32) - 64.0) / 876.0).to(DEV)[None, None]),
        'hud_conf_mean': float((conf * wmask).sum() / wmask.sum().clamp_min(1.0)),
        'hud_resid_abs_mean_codes': float((((out - base) * 876.0).abs() * wmask).sum() / wmask.sum().clamp_min(1.0)),
    }
    # save HUD crops: top-left text region at 1:1
    def to8(a):
        v = torch.clamp(a, 0, 1)[0, 0].cpu().numpy()
        return (v ** (1 / 2.2) * 255).astype(np.uint8)
    y0, x0, h, w = 40, 40, 190, 560
    panels = [to8(t)[y0:y0 + h, x0:x0 + w], to8(base)[y0:y0 + h, x0:x0 + w], to8(out)[y0:y0 + h, x0:x0 + w]]
    gap = 6
    sheet = np.full((h, w * 3 + gap * 2), 20, np.uint8)
    for i, p in enumerate(panels):
        sheet[:, i * (w + gap):i * (w + gap) + w] = p
    Image.fromarray(sheet).save(ROOT / f'hud_{name}_crop.png')
    return res

if __name__ == '__main__':
    main()
