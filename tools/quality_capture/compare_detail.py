#!/usr/bin/env python3
"""Detail / edge / halo / colour metrics for IQ-AUDIT-007 pair evaluation (pure numpy, offline).

All functions operate on numpy arrays:
  - luma arrays: 2D float in a declared working domain/range (pass data_range accordingly)
  - RGB code arrays: (H,W,3) float in [0,1] in the reference transfer domain (for colour bias proxies)

LPIPS rule: this module NEVER substitutes a proxy for LPIPS. `lpips_status()` returns
{"lpips": None, "status": "NOT_MEASURED"} unless a real LPIPS backend callable is supplied.
"""
import numpy as np


def _as2d(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        return x.mean(axis=2)
    return x


def mse(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(np.mean(d * d))


def psnr(a, b, data_range=1.0):
    m = mse(a, b)
    if m <= 0:
        return float('inf')
    return float(10.0 * np.log10((data_range * data_range) / m))


def box_blur(x, k=3):
    x = _as2d(x)
    pad = k // 2
    p = np.pad(x, pad, mode='edge')
    # integral-image box filter
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    H, W = x.shape
    s = c[k:k + H, k:k + W] - c[0:H, k:k + W] - c[k:k + H, 0:W] + c[0:H, 0:W]
    return s / float(k * k)


def ssim(a, b, data_range=1.0, win=8):
    """Global mean SSIM using a win x win uniform window (valid region)."""
    a = _as2d(a); b = _as2d(b)
    if a.shape != b.shape:
        raise ValueError('ssim shape mismatch %s vs %s' % (a.shape, b.shape))
    k1, k2 = 0.01, 0.03
    C1 = (k1 * data_range) ** 2; C2 = (k2 * data_range) ** 2
    mu1 = box_blur(a, win); mu2 = box_blur(b, win)
    s1 = box_blur(a * a, win) - mu1 * mu1
    s2 = box_blur(b * b, win) - mu2 * mu2
    s12 = box_blur(a * b, win) - mu1 * mu2
    num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
    den = (mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2)
    smap = num / den
    pad = win // 2
    if a.shape[0] > 2 * pad and a.shape[1] > 2 * pad:
        smap = smap[pad:-pad, pad:-pad]
    return float(smap.mean())


def grad_mag(x):
    x = _as2d(x)
    gx = np.zeros_like(x); gy = np.zeros_like(x)
    gx[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2])
    gy[1:-1, :] = 0.5 * (x[2:, :] - x[:-2, :])
    return np.sqrt(gx * gx + gy * gy)


def local_minmax(x, k=5):
    x = _as2d(x)
    pad = k // 2
    p = np.pad(x, pad, mode='edge')
    H, W = x.shape
    mx = np.full((H, W), -np.inf, dtype=x.dtype)
    mn = np.full((H, W), np.inf, dtype=x.dtype)
    for dy in range(k):
        for dx in range(k):
            s = p[dy:dy + H, dx:dx + W]
            np.maximum(mx, s, out=mx); np.minimum(mn, s, out=mn)
    return mn, mx


def hf_error(eval_l, ref_l, k=3):
    """High-pass (Laplacian-of-box) error RMS and relative to reference HF energy; data units of luma."""
    e = _as2d(eval_l); r = _as2d(ref_l)
    hpe = e - box_blur(e, k); hpr = r - box_blur(r, k)
    err = float(np.sqrt(np.mean((hpe - hpr) ** 2)))
    en_ref = float(np.sqrt(np.mean(hpr ** 2)))
    return {'hf_err_rms': err, 'hf_energy_ref_rms': en_ref, 'hf_err_rel_ref': err / max(en_ref, 1e-12)}


def halo_metrics(eval_l, ref_l, k=5):
    """Overshoot/undershoot of eval beyond local min/max of reference (k x k); units of luma."""
    e = _as2d(eval_l); r = _as2d(ref_l)
    mn, mx = local_minmax(r, k)
    over = np.maximum(e - mx, 0.0); under = np.maximum(mn - e, 0.0)
    halo = over + under
    return {'halo_mean': float(halo.mean()), 'halo_p95': float(np.percentile(halo, 95)), 'halo_p99': float(np.percentile(halo, 99)),
            'overshoot_mean': float(over.mean()), 'undershoot_mean': float(under.mean())}


def lpips_status(value=None, backend=None):
    """LPIPS is only reported when a real backend produced a value; otherwise NOT_MEASURED."""
    if value is None or backend is None:
        return {'lpips': None, 'status': 'NOT_MEASURED', 'backend': None,
                'note': 'No LPIPS backend/package/weights were available offline; no proxy is reported as LPIPS.'}
    return {'lpips': float(value), 'status': 'MEASURED', 'backend': str(backend)}


def detail_metrics(eval_l, ref_l, data_range=1.0, peak_lpips=None, lpips_backend=None):
    """Complete detail/edge/halo metric set for one aligned frame pair (luma arrays)."""
    e = _as2d(eval_l); r = _as2d(ref_l)
    if e.shape != r.shape:
        raise ValueError('detail metrics shape mismatch %s vs %s' % (e.shape, r.shape))
    ge = grad_mag(e); gr = grad_mag(r)
    thr = np.percentile(gr, 90.0)
    strong = gr >= thr
    mn, mx = local_minmax(r, 5)
    hlp = (mn < 0)  # placeholder never used
    # ringing: abs of eval overshoot relative to local ref range; normalized by data_range
    halos = halo_metrics(e, r, 5)
    hf = hf_error(e, r, 3)
    return {
        'mse': mse(e, r), 'psnr_db': psnr(e, r, data_range), 'ssim': ssim(e, r, data_range),
        'hf_err_rms': hf['hf_err_rms'], 'hf_energy_ref_rms': hf['hf_energy_ref_rms'], 'hf_err_rel_ref': hf['hf_err_rel_ref'],
        'grad_mean_eval': float(ge.mean()), 'grad_mean_ref': float(gr.mean()), 'grad_energy_ratio': float(ge.mean() / max(gr.mean(), 1e-12)),
        'grad_p95_eval': float(np.percentile(ge, 95)), 'grad_p99_eval': float(np.percentile(ge, 99)),
        'edge_sharpness_ratio_top10pct': float(ge[strong].mean() / max(gr[strong].mean(), 1e-12)) if strong.any() else None,
        'halo_mean': halos['halo_mean'], 'halo_p95': halos['halo_p95'], 'halo_p99': halos['halo_p99'],
        'halo_mean_rel_range': float(halos['halo_mean'] / max(data_range, 1e-12)),
        'lpips': lpips_status(peak_lpips, lpips_backend),
    }


def color_metrics(eval_rgb_code, ref_rgb_code):
    """Colour bias proxies on RGB code arrays (H,W,3) in the reference transfer domain. No colorimetric reference claim."""
    e = np.asarray(eval_rgb_code, np.float64); r = np.asarray(ref_rgb_code, np.float64)
    if e.ndim != 3 or r.ndim != 3 or e.shape != r.shape or e.shape[2] != 3:
        raise ValueError('color_metrics expects (H,W,3) matching arrays')
    def ycc(x):
        Y = 0.2627 * x[..., 0] + 0.6780 * x[..., 1] + 0.0593 * x[..., 2]
        Cb = (x[..., 2] - Y) / 1.8814; Cr = (x[..., 0] - Y) / 1.4746
        return Y, Cb, Cr
    Ye, Cbe, Cre = ycc(e); Yr, Cbr, Crr = ycc(r)
    out = {}
    for i, cn in enumerate('RGB'):
        out['rgb_mean_bias_%s_codes' % cn] = float((e[..., i] - r[..., i]).mean() * 1023.0)
        out['rgb_rmse_%s_codes' % cn] = float(np.sqrt(np.mean((e[..., i] - r[..., i]) ** 2)) * 1023.0)
    out.update({
        'luma_bias_codes': float((Ye - Yr).mean() * 1023.0), 'luma_rmse_codes': float(np.sqrt(np.mean((Ye - Yr) ** 2)) * 1023.0),
        'cb_bias_codes': float((Cbe - Cbr).mean() * 1023.0), 'cr_bias_codes': float((Cre - Crr).mean() * 1023.0),
        'cb_rmse_codes': float(np.sqrt(np.mean((Cbe - Cbr) ** 2)) * 1023.0), 'cr_rmse_codes': float(np.sqrt(np.mean((Cre - Crr) ** 2)) * 1023.0),
        'chroma_magnitude_ratio': float(np.sqrt(Cbe ** 2 + Cre ** 2).mean() / max(np.sqrt(Cbr ** 2 + Crr ** 2).mean(), 1e-12)),
        'deltaE_ITP': None, 'deltaE_ITP_status': 'NOT_IMPLEMENTED (colour bias proxies only; no colorimetric reference claim)',
    })
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    a = rng.random((64, 64)).astype(np.float32)
    b = np.clip(a + rng.normal(0, 0.02, a.shape), 0, 1).astype(np.float32)
    print('ssim identical', ssim(a, a), 'ssim noisy', ssim(b, a), 'psnr identical', psnr(a, a), 'psnr noisy', psnr(b, a))
    print('detail', {k: v for k, v in detail_metrics(b, a).items() if k != 'lpips'})
