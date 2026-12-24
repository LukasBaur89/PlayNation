import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')

def box(x, k):
    return F.avg_pool2d(x[None, None], k, k)[0, 0]

def shift_sample(img, dy, dx):
    # warp(img) sampled at (y+dy, x+dx) integer via pad+crop
    H, W = img.shape
    p = F.pad(img[None, None], (3, 3, 3, 3), mode='replicate')[0, 0]
    return p[3 + dy:3 + dy + H, 3 + dx:3 + dx + W]

def mc_filter(dec, alpha_max=0.5, sigma=4.0, sr=3, bs=8):
    N, H, W = dec.shape
    prev_state = None
    outs = []
    gx = torch.arange(W, device=DEV, dtype=torch.float32)
    gy = torch.arange(H, device=DEV, dtype=torch.float32)
    for t in range(N):
        cur = dec[t]
        if t == 0 or prev_state is None:
            st = cur.clone(); outs.append(st); prev_state = st; continue
        # block matching on prev_state
        best = None; best_dy = None; best_dx = None
        for dy in range(-sr, sr + 1):
            for dx in range(-sr, sr + 1):
                sh = shift_sample(prev_state, dy, dx)
                sad = box((cur - sh).abs(), bs)  # (bh,bw)
                if best is None:
                    best = sad.clone(); best_dy = torch.full_like(sad, float(dy)); best_dx = torch.full_like(sad, float(dx))
                else:
                    m = sad < best
                    best[m] = sad[m]; best_dy[m] = dy; best_dx[m] = dx
        # upsample MV to full res
        mv_y = F.interpolate(best_dy[None, None], size=(H, W), mode='nearest')[0, 0]
        mv_x = F.interpolate(best_dx[None, None], size=(H, W), mode='nearest')[0, 0]
        # warp prev_state via grid_sample: sample at (x+mv_x, y+mv_y)
        X = gx[None, :].expand(H, W) + mv_x
        Y = gy[:, None].expand(H, W) + mv_y
        nx = (X + 0.5) / W * 2 - 1
        ny = (Y + 0.5) / H * 2 - 1
        grid = torch.stack([nx, ny], dim=-1)[None]
        warped = F.grid_sample(prev_state[None, None], grid, mode='bilinear', padding_mode='border', align_corners=False)[0, 0]
        # reliability-weighted blend
        resid = (cur - warped).abs()
        # smooth residual slightly over 3x3 to make alpha spatially coherent
        rs = F.avg_pool2d(resid[None, None], 3, 1, 1)[0, 0]
        alpha = alpha_max * torch.exp(-(rs / sigma) * (rs / sigma))
        # blocky alpha smooth (7x7) to avoid blockiness
        alpha = F.avg_pool2d(alpha[None, None], 7, 1, 3)[0, 0]
        st = cur + alpha * (warped - cur)
        st = st.clamp(0, 1023)
        outs.append(st); prev_state = st
    return torch.stack(outs, 0)

def no_motion_filter(dec, alpha=0.5, sigma=4.0):
    N, H, W = dec.shape; prev = None; outs = []
    for t in range(N):
        cur = dec[t]
        if prev is None: st = cur.clone()
        else:
            r = F.avg_pool2d((cur - prev).abs()[None, None], 3, 1, 1)[0, 0]
            a = alpha * torch.exp(-(r / sigma) ** 2)
            a = F.avg_pool2d(a[None, None], 7, 1, 3)[0, 0]
            st = (cur + a * (prev - cur)).clamp(0, 1023)
        outs.append(st); prev = st
    return torch.stack(outs, 0)

def metrics(out, ref, dec, label):
    out_full = out; dec_full = dec
    out = out_full[1:]; ref = ref[1:]; dec = dec_full[1:]  # skip first frame (identical)
    def psnr(a, b): return float(10 * torch.log10(torch.tensor(1023.0 ** 2) / ((a - b) ** 2).mean()))
    def mae(a, b): return float((a - b).abs().mean())
    res = {'MAE_codes': mae(out, ref), 'PSNR_dB': psnr(out, ref), 'dec_MAE': mae(dec, ref), 'dec_PSNR': psnr(dec, ref)}
    # moving/static masks based on decoded temporal diff (pairs 1..N-1)
    dif = (dec_full[1:] - dec_full[:-1]).abs()
    # align: out/dec index i corresponds original frame i+1; temporal diff between original i and i+1 -> use dif[i-1]? use local spatial diff simpler:
    loc = F.avg_pool2d(dif[:, None], 3, 1, 1)[:, 0]
    moving = loc > 8.0; static = loc < 2.0
    if moving.any():
        res['moving_MAE_out'] = float((out - ref).abs()[moving].mean()); res['moving_MAE_dec'] = float((dec - ref).abs()[moving].mean())
    if static.any():
        res['static_MAE_out'] = float((out - ref).abs()[static].mean()); res['static_MAE_dec'] = float((dec - ref).abs()[static].mean())
    # gradient energy (detail) on reference strong-gradient pixels
    def grad(x):
        gx = x[:, :, 2:] - x[:, :, :-2]; gy = x[:, 2:, :] - x[:, :-2, :]
        return gx.abs().mean(), gy.abs().mean()
    # compare mean abs gradients globally
    def gmag(x): return float(((x[:, :, 2:] - x[:, :, :-2]).abs().mean() + (x[:, 2:, :] - x[:, :-2, :]).abs().mean()) / 2)
    res['grad_out'] = gmag(out); res['grad_ref'] = gmag(ref); res['grad_dec'] = gmag(dec)
    # temporal flicker: mean abs frame-to-frame diff
    res['temporal_diff_out'] = float((out[1:] - out[:-1]).abs().mean()); res['temporal_diff_dec'] = float((dec[1:] - dec[:-1]).abs().mean()); res['temporal_diff_ref'] = float((ref[1:] - ref[:-1]).abs().mean())
    print(label, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}), flush=True)
    return res

for name in ['flowers', 'courtyard']:
    d = Path('/mnt/d/a64data/iq_temporal') / name
    dec = torch.from_numpy(np.load(d / 'decY.npy')).float().to(DEV)
    ref = torch.from_numpy(np.load(d / 'srcY.npy')).float().to(DEV)
    # only first 16 frames to limit time
    dec = dec[:16]; ref = ref[:16]
    base = metrics(dec, ref, dec, name + ' decode_only')
    t0 = time.time(); nm = no_motion_filter(dec, alpha=0.5, sigma=4.0); t_nm = time.time() - t0
    m_nm = metrics(nm, ref, dec, name + ' noMotion_a0.5')
    print('  time noMotion %.2fs (%.1f ms/frame)' % (t_nm, 1000 * t_nm / 16), flush=True)
    res = {'decode': base, 'noMotion_a0.5': m_nm}
    for tag, (amax, sig) in {'mc_a0.35_s3': (0.35, 3.0), 'mc_a0.5_s3': (0.5, 3.0), 'mc_a0.5_s4': (0.5, 4.0)}.items():
        torch.cuda.synchronize(); t0 = time.time()
        mo = mc_filter(dec, alpha_max=amax, sigma=sig, sr=3, bs=8)
        torch.cuda.synchronize(); dt = time.time() - t0
        res[tag] = metrics(mo, ref, dec, name + ' ' + tag)
        res[tag]['ms_per_frame_gtx1060'] = 1000 * dt / 16
        print('  time %s %.2fs (%.1f ms/frame GTX1060)' % (tag, dt, 1000 * dt / 16), flush=True)
        if tag == 'mc_a0.5_s3':
            # save npz/preview for frame 10 crop
            out10 = mo[10].detach().cpu().numpy(); ref10 = ref[10].detach().cpu().numpy(); dec10 = dec[10].detach().cpu().numpy()
            np.save(d / 'out_mc_f10.npy', out10)
            # save crops as png via PIL 16-bit -> 8-bit scale codes 64..940
            from PIL import Image
            def to8(a):
                v = np.clip((a - 64.0) / 876.0, 0, 1) ** (1 / 2.2) * 255.0
                return v.astype(np.uint8)
            # pick textured crop 640x420 around center
            H, W = 1080, 1920; x0, y0 = 640, 320; w, h = 640, 420
            panels = []
            for lab, arr in [('ref', ref10), ('dec', dec10), ('mc', out10)]:
                c = to8(arr[y0:y0 + h, x0:x0 + w])
                panels.append(c)
            gap = 6
            sheet = np.full((h, w * 3 + gap * 2), 20, np.uint8)
            for i, p in enumerate(panels): sheet[:, i * (w + gap):i * (w + gap) + w] = p
            Image.fromarray(sheet).save(d / 'temporal_crop_f10.png')
    (d / 'temporal_results.json').write_text(json.dumps(res, indent=1))
print('TEMPORAL_PROTO_DONE')
