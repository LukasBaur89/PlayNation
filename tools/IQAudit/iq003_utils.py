import math, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
W, H = 1920, 1080
TW, TH = 2732, 1537
SX = TW / W
SY = TH / H
PEAK = 1023.0

_mat_cache = {}

def _lanczos_mat(in_len, out_len, device, a=3.0):
    key = (in_len, out_len, str(device))
    if key in _mat_cache:
        return _mat_cache[key]
    i = torch.arange(out_len, dtype=torch.float64, device=device)
    center = (i + 0.5) * (in_len / out_len) - 0.5
    j = torch.arange(in_len, dtype=torch.float64, device=device)
    d = center[:, None] - j[None, :]
    ad = d.abs()
    w = torch.where(ad < 1e-8, torch.ones_like(d),
                    torch.where(ad < a, torch.sinc(d) * torch.sinc(d / a), torch.zeros_like(d)))
    # torch.sinc(x) = sin(pi x)/(pi x) -> lanczos = sinc(d)*sinc(d/a)
    w = w / w.sum(dim=1, keepdim=True)
    w = w.to(torch.float32)
    _mat_cache[key] = w
    return w

_tap_cache = {}

def _tap_tables(in_len, out_len, device, a=3.0):
    key = (in_len, out_len, str(device))
    if key in _tap_cache:
        return _tap_cache[key]
    taps = 6
    i = torch.arange(out_len, dtype=torch.float64, device=device)
    center = (i + 0.5) * (in_len / out_len) - 0.5
    j0 = torch.floor(center).long() - (taps // 2 - 1)
    offs = torch.arange(taps, device=device)
    idx = (j0[:, None] + offs[None, :]).clamp(0, in_len - 1)  # (out, taps)
    d = center[:, None] - idx.to(torch.float64)
    ad = d.abs()
    w = torch.where(ad < 1e-8, torch.ones_like(d),
                    torch.where(ad < a, torch.sinc(d) * torch.sinc(d / a), torch.zeros_like(d)))
    w = (w / w.sum(dim=1, keepdim=True)).to(torch.float32)
    _tap_cache[key] = (idx, w)
    return idx, w

def resize_lanczos(x, out_h, out_w):
    """x: (B,C,H,W) float tensor -> (B,C,out_h,out_w) using separable tap-based Lanczos-3."""
    B, C, Hh, Ww = x.shape
    if Hh == out_h and Ww == out_w:
        return x
    idx_x, w_x = _tap_tables(Ww, out_w, x.device)
    y = (x[..., idx_x] * w_x[None, None, None, :, :]).sum(dim=-1)  # (B,C,H,out_w)
    if Hh == out_h:
        return y
    idx_y, w_y = _tap_tables(Hh, out_h, x.device)
    z = (y[:, :, idx_y, :] * w_y[None, None, :, :, None]).sum(dim=3)  # (B,C,out_h,out_w)
    return z

def resize_bicubic(x, out_h, out_w):
    return F.interpolate(x, size=(out_h, out_w), mode='bicubic', align_corners=False)

def resize_bilinear(x, out_h, out_w):
    return F.interpolate(x, size=(out_h, out_w), mode='bilinear', align_corners=False)

def load_clip(clip_dir, frames=None):
    clip_dir = Path(clip_dir)
    dec = np.load(clip_dir / 'dec.npy', mmap_mode='r')
    tgt = np.load(clip_dir / 'target.npy', mmap_mode='r')
    if frames is not None:
        dec = dec[:frames]; tgt = tgt[:frames]
    return dec, tgt

def norm_codes(a):
    return (a.astype(np.float32) - 64.0) / 876.0

def to_dev_norm(a):
    return torch.from_numpy(np.ascontiguousarray(norm_codes(a))).to(DEV)[None, None]

def to_codes(x):
    return x * 876.0 + 64.0

def psnr_codes(out, tgt):
    # out, tgt normalized tensors
    diff = (out - tgt) * 876.0
    mse = (diff * diff).mean()
    return float(10.0 * torch.log10(torch.tensor(PEAK * PEAK, device=diff.device) / mse.clamp_min(1e-12)))

def mae_codes(out, tgt):
    return float(((out - tgt) * 876.0).abs().mean())

def hf_mask(Hh, Ww, device, cutoff=0.5):
    fy = torch.fft.fftfreq(Hh, device=device)[:, None] * (Hh / 1080.0)
    fx = torch.fft.rfftfreq(Ww, device=device)[None, :] * (Ww / 1920.0)
    r = torch.sqrt(fx * fx + fy * fy)
    return (r >= cutoff)

def hf_energy(x):
    """x: (H,W) normalized; returns RMS amplitude of components > 0.5 cyc/1080p px and fraction of total AC energy"""
    Hh, Ww = x.shape
    z = x - x.mean()
    Fz = torch.fft.rfft2(z)
    m = hf_mask(Hh, Ww, x.device)
    P = (Fz.real ** 2 + Fz.imag ** 2)
    tot = P.sum().clamp_min(1e-12)
    frac_hf = float(P[m].sum() / tot)
    # RMS amplitude via Parseval: sum |F|^2 / N^2 = sum z^2/N  (for rfft need weight 2 for non-DC/Nyquist; approximate with mask weights)
    # build full-weight mask from rfft: weight 2 except first/last col in each row
    wmask = torch.ones_like(P) * 2.0
    wmask[:, 0] = 1.0
    if Ww % 2 == 0:
        wmask[:, -1] = 1.0
    sig_pow = float((P[m] * wmask[m]).sum() / (Hh * Ww) ** 2 * 2.0)
    # note: sum over rfft of w*|F|^2 = N * sum z^2 (Parseval for 2D FFT with weights)
    rms = math.sqrt(max(sig_pow, 0.0)) * (Hh * Ww) / (Hh * Ww)  # keep normalized amplitude in code units after *876
    return frac_hf, rms

def hf_error(out, tgt, cutoff=0.5):
    """RMS of (out-tgt) > cutoff cyc/1080p px, in code units; and relative to target HF rms"""
    Hh, Ww = out.shape[-2:]
    err = out - tgt
    Fe = torch.fft.rfft2(err[0, 0])
    ft = torch.fft.rfft2(tgt[0, 0])
    m = hf_mask(Hh, Ww, out.device, cutoff)
    def band_rms(F):
        w = torch.ones_like(F) * 2.0
        w[:, 0] = 1.0
        if Ww % 2 == 0:
            w[:, -1] = 1.0
        # Parseval: mean(z^2) = (1/N^2) * sum_{full} |F|^2 = (1/N^2) * sum_rfft w|F|^2
        return torch.sqrt(((F.real ** 2 + F.imag ** 2)[m] * w[m]).sum() / (Hh * Ww) ** 2)
    return float(band_rms(Fe) * 876.0), float(band_rms(ft) * 876.0)

def halo_stats(out, tgt, k=7):
    """overshoot beyond local min/max of reference (k x k), code units"""
    pad = k // 2
    mx = F.max_pool2d(tgt, k, stride=1, padding=pad)
    mn = -F.max_pool2d(-tgt, k, stride=1, padding=pad)
    d_out = (out - tgt) * 876.0
    over = torch.relu((out - mx) * 876.0)
    under = torch.relu((mn - out) * 876.0)
    halo = over + under
    flat = halo.flatten()
    if flat.numel() > 2_000_000:
        idx = torch.linspace(0, flat.numel() - 1, 2_000_000, device=flat.device).long()
        flat = flat[idx]
    return {'mean': float(halo.mean()), 'p95': float(torch.quantile(flat.float(), 0.95)), 'p99': float(torch.quantile(flat.float(), 0.99)),
            'signed_mean_overshoot': float(over.mean()), 'signed_mean_undershoot': float(under.mean())}

def grad_energy(x):
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return float(gx.abs().mean() + gy.abs().mean())

# ---------------- flow & warp ----------------
def _shift_img(img, dy, dx):
    # integer shift: output(y,x) = img(y+dy, x+dx) with border replicate
    pad = max(abs(dy), abs(dx)) + 1
    p = F.pad(img[None, None], (pad, pad, pad, pad), mode='replicate')[0, 0]
    Hh, Ww = img.shape
    return p[pad + dy: pad + dy + Hh, pad + dx: pad + dx + Ww]

def estimate_flow(cur, prev, coarse_radius=6, block=4, smooth=5):
    """Estimate flow (dy,dx) mapping prev -> cur: warp(prev, flow) approx cur.
    cur, prev: (H,W) float tensors on DEV."""
    Hh, Ww = cur.shape
    # pyramid: 1/4, 1/2, 1 (use avg_pool)
    c4 = F.avg_pool2d(cur[None, None], 4, 4)[0, 0]
    p4 = F.avg_pool2d(prev[None, None], 4, 4)[0, 0]
    # coarse cost volume
    best = None; bdy = None; bdx = None
    for dy in range(-coarse_radius, coarse_radius + 1):
        for dx in range(-coarse_radius, coarse_radius + 1):
            sh = _shift_img(p4, dy, dx)
            sad = F.avg_pool2d((c4 - sh).abs()[None, None], block, block)[0, 0]
            if best is None:
                best = sad.clone(); bdy = torch.full_like(sad, float(dy)); bdx = torch.full_like(sad, float(dx))
            else:
                m = sad < best
                best[m] = sad[m]; bdy[m] = dy; bdx[m] = dx
    # smooth coarse flow
    bdy = F.avg_pool2d(bdy[None, None], smooth, 1, smooth // 2, count_include_pad=False)[0, 0]
    bdx = F.avg_pool2d(bdx[None, None], smooth, 1, smooth // 2, count_include_pad=False)[0, 0]
    flow = torch.stack([bdy * 4.0, bdx * 4.0], 0)

    def refine_level(cur_l, prev_l, fl0, radius, smooth_k=5):
        """fl0: flow at this level (2,h,w) mapping prev_l -> cur_l approx. Returns refined flow."""
        wprev = warp(prev_l, fl0)
        best = None; bdy = None; bdx = None
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                sh = _shift_img(wprev, dy, dx)
                lap = (cur_l - sh).abs()
                sad = F.avg_pool2d(lap[None, None], 3, 1, 1)[0, 0]
                if best is None:
                    best = sad.clone(); bdy = torch.full_like(sad, float(dy)); bdx = torch.full_like(sad, float(dx))
                else:
                    m = sad < best
                    best[m] = sad[m]; bdy[m] = dy; bdx[m] = dx
        bdy = F.avg_pool2d(bdy[None, None], smooth_k, 1, smooth_k // 2, count_include_pad=False)[0, 0]
        bdx = F.avg_pool2d(bdx[None, None], smooth_k, 1, smooth_k // 2, count_include_pad=False)[0, 0]
        return fl0 + torch.stack([bdy, bdx], 0)

    def upsample_flow(fl, out_h, out_w):
        return F.interpolate(fl[None], size=(out_h, out_w), mode='bilinear', align_corners=False)[0]

    # refine at 1/2
    c2 = F.avg_pool2d(cur[None, None], 2, 2)[0, 0]
    p2 = F.avg_pool2d(prev[None, None], 2, 2)[0, 0]
    fl2 = upsample_flow(flow, c2.shape[0], c2.shape[1]) / 2.0
    fl2 = refine_level(c2, p2, fl2, radius=2)
    fl2 = F.avg_pool2d(fl2[None], 5, 1, 2, count_include_pad=False)[0]
    # refine at full res
    flf = upsample_flow(fl2, Hh, Ww) * 2.0
    flf = refine_level(cur, prev, flf, radius=1)
    flf = F.avg_pool2d(flf[None], 5, 1, 2, count_include_pad=False)[0]
    flf = F.avg_pool2d(flf[None], 3, 1, 1, count_include_pad=False)[0]
    return flf

def warp(img, flow):
    """warp img (H,W) with flow (2,H,W): out(y,x)=img(y+dy,x+dx)"""
    Hh, Ww = img.shape
    gy = torch.arange(Hh, device=img.device, dtype=torch.float32)[:, None] + flow[0]
    gx = torch.arange(Ww, device=img.device, dtype=torch.float32)[None, :] + flow[1]
    nx = (gx + 0.5) / Ww * 2 - 1; ny = (gy + 0.5) / Hh * 2 - 1
    grid = torch.stack([nx, ny], dim=-1)[None]
    return F.grid_sample(img[None, None], grid, mode='bilinear', padding_mode='border', align_corners=False)[0, 0]

def compose_flow(f_ab, f_bc):
    """f_ab maps b->a? Define flow f maps src->dst sampling: dst(y,x)=src(y+f_dy,x+f_dx).
    compose flow t<-t+1 (f1) and t+1<-t+2 (f2): flow t<-t+2 at (y,x) = f1(y,x) + f2(y+f1)"""
    Hh, Ww = f_ab.shape[1:]
    gy = torch.arange(Hh, device=f_ab.device, dtype=torch.float32)[:, None] + f_ab[0]
    gx = torch.arange(Ww, device=f_ab.device, dtype=torch.float32)[None, :] + f_ab[1]
    nx = (gx + 0.5) / Ww * 2 - 1; ny = (gy + 0.5) / Hh * 2 - 1
    grid = torch.stack([nx, ny], dim=-1)[None]
    w = F.grid_sample(f_bc[None], grid, mode='bilinear', padding_mode='border', align_corners=False)[0]
    return f_ab + w

def downsample_flow(flow, factor):
    return F.avg_pool2d(flow[None], factor, factor)[0] / factor

def fuse_window(frames, flow_map, t, ks=(-2, -1, 0, 1, 2), sigma=0.03):
    """Weighted temporal fusion of frames around t. flow_map is dict (t,k)->flow mapping frame t+k -> t."""
    center = frames[t]
    acc = center.clone()
    wsum = torch.ones_like(center)
    for k in ks:
        if k == 0: continue
        tt = t + k
        if tt < 0 or tt >= len(frames): continue
        fl = flow_map[(t, k)]
        wp = warp(frames[tt], fl)
        diff = (wp - center).abs()
        diff = F.avg_pool2d(diff[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        w = torch.exp(-(diff / sigma) ** 2)
        # erode reliability a bit to reject occlusions near motion boundaries
        w = F.avg_pool2d(w[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        acc = acc + w * wp
        wsum = wsum + w
    return acc / wsum
