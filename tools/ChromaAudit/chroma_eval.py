import json, sys, time, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/mnt/d/a64data/chroma_audit')
W, H = 1920, 1080
WC, HC = W // 2, H // 2
gx = np.arange(W, dtype=np.float64)
gy = np.arange(H, dtype=np.float64)
CROPS = ROOT / 'crops'; CROPS.mkdir(exist_ok=True)
VARIANT_NAMES = ['bilinear_center', 'bilinear_left', 'lanczos3_center', 'lanczos3_left',
                 'bilateral_current', 'bilateral_left_all', 'bilateral_left_chromaonly']

# ---------------- samplers ----------------
def bilinear_grid(C, tx, ty):
    """C (HC,WC) float32; tx (W,), ty (H,) texel-center index coords (texel i center at i)."""
    HC0, WC0 = C.shape
    Cp = np.pad(C, ((1, 1), (1, 1)), mode='edge')
    x0 = np.floor(tx).astype(np.int64); fx = (tx - x0).astype(np.float32)
    y0 = np.floor(ty).astype(np.int64); fy = (ty - y0).astype(np.float32)
    x0c = np.clip(x0, -1, WC0 - 1); y0c = np.clip(y0, -1, HC0 - 1)
    hx = Cp[:, x0c + 1] * (1.0 - fx)[None, :] + Cp[:, x0c + 2] * fx[None, :]
    return hx[y0c + 1, :] * (1.0 - fy)[:, None] + hx[y0c + 2, :] * fy[:, None]

def lanczos_axis_weights(coords):
    i0 = np.floor(coords).astype(np.int64)
    offs = np.arange(-2, 4)
    d = coords[:, None] - (i0[:, None] + offs[None, :])
    w = np.sinc(d) * np.sinc(d / 3.0) * (np.abs(d) < 3.0)
    w = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
    return (i0[:, None] + offs[None, :]), w

def lanczos3_grid(C, tx, ty):
    HC0, WC0 = C.shape
    Cp = np.pad(C, ((4, 4), (4, 4)), mode='edge')
    ix, wx = lanczos_axis_weights(tx)
    hx = np.zeros((HC0, tx.shape[0]), dtype=np.float32)
    body = Cp[4:4 + HC0, :]
    for k in range(6):
        hx += body[:, ix[:, k] + 4] * wx[None, :, k]
    iy, wy = lanczos_axis_weights(ty)
    hp = np.pad(hx, ((4, 4), (0, 0)), mode='edge')
    out = np.zeros((ty.shape[0], tx.shape[0]), dtype=np.float32)
    for k in range(6):
        out += hp[iy[:, k] + 4, :] * wy[:, k][:, None]
    return out

def bilateral5(Cb, Cr, Y, tx_c, ty_c, luma_x_off=0.0, luma_y_off=0.0):
    """Exact replica of px_yuv_to_rgba_lin chromaMode!=0 (chromaBilateral=true), jit=0.
    tx_c/ty_c are the center chroma sample coords (texel-center index); luma sampled at (gx+luma_x_off + 2*dx, gy+luma_y_off + 2*dy)."""
    lx = gx + luma_x_off; ly = gy + luma_y_off
    yc = bilinear_grid(Y, lx, ly).astype(np.float32)
    accb = np.zeros((H, W), dtype=np.float32); accr = np.zeros((H, W), dtype=np.float32); wsum = np.zeros((H, W), dtype=np.float32)
    for dx in (-0.25, 0.25):
        for dy in (-0.25, 0.25):
            cb = bilinear_grid(Cb, tx_c + dx, ty_c + dy)
            cr = bilinear_grid(Cr, tx_c + dx, ty_c + dy)
            yy = bilinear_grid(Y, lx + 2 * dx, ly + 2 * dy).astype(np.float32)
            d = (yy - yc) / np.float32(1023.984375)
            w = np.exp(-(d * d) / np.float32(0.0015))
            accb += cb * w; accr += cr * w; wsum += w
    return accb / np.maximum(wsum, 1e-4), accr / np.maximum(wsum, 1e-4)

def reconstruct(variant, Y, Cb, Cr):
    tx_c0 = gx / 2.0 - 0.25; ty_c = gy / 2.0 - 0.25
    tx_l = gx / 2.0
    if variant == 'bilinear_center':
        return bilinear_grid(Cb, tx_c0, ty_c), bilinear_grid(Cr, tx_c0, ty_c)
    if variant == 'bilinear_left':
        return bilinear_grid(Cb, tx_l, ty_c), bilinear_grid(Cr, tx_l, ty_c)
    if variant == 'lanczos3_center':
        return lanczos3_grid(Cb, tx_c0, ty_c), lanczos3_grid(Cr, tx_c0, ty_c)
    if variant == 'lanczos3_left':
        return lanczos3_grid(Cb, tx_l, ty_c), lanczos3_grid(Cr, tx_l, ty_c)
    if variant == 'bilateral_current':
        return bilateral5(Cb, Cr, Y, tx_c0, ty_c, 0.0, 0.0)
    if variant == 'bilateral_left_all':
        return bilateral5(Cb, Cr, Y, tx_l, ty_c, 0.5, 0.0)
    if variant == 'bilateral_left_chromaonly':
        return bilateral5(Cb, Cr, Y, tx_l, ty_c, 0.0, 0.0)
    raise ValueError(variant)

def yuv_to_rgb_codes(Y, Cb, Cr):
    y = (Y - 64.0) / 876.0; cb = (Cb - 512.0) / 896.0; cr = (Cr - 512.0) / 896.0
    R = (y + 1.4746 * cr) * 1023.0
    G = (y - 0.1646 * cb - 0.5714 * cr) * 1023.0
    B = (y + 1.8814 * cb) * 1023.0
    return np.stack([R, G, B], axis=-1).astype(np.float32)

def read_yuv420(path, N):
    raw = np.fromfile(path, dtype='<u2')
    n = W * H + 2 * WC * HC
    assert raw.size == N * n
    out = []
    for i in range(N):
        fr = raw[i * n:(i + 1) * n]
        Y = fr[:W * H].reshape(H, W).astype(np.float32)
        Cb = fr[W * H:W * H + WC * HC].reshape(HC, WC).astype(np.float32)
        Cr = fr[W * H + WC * HC:].reshape(HC, WC).astype(np.float32)
        out.append((Y, Cb, Cr))
    return out

def psnr(mse, peak=1023.0):
    return 10.0 * math.log10(peak * peak / max(mse, 1e-12))

_K9 = np.arange(-4, 5, dtype=np.float32)

def _profile(sig, ys, xs):
    return np.stack([sig[ys, xs + k].astype(np.float32) for k in range(-4, 5)], axis=1)

def _widths_from_prof(prof):
    n = prof.shape[0]
    if n == 0: return np.zeros((0,), dtype=np.float32)
    ge10 = prof >= 0.10; ge90 = prof >= 0.90
    has10 = ge10.any(1); has90 = ge90.any(1)
    ia = ge10.argmax(1); ib = 8 - ge90[:, ::-1].argmax(1)
    valid = has10 & has90 & (ia > 0) & (ib > 0)
    rows = np.arange(n)
    ia_c = np.clip(ia, 1, 8); ib_c = np.clip(ib, 1, 8)
    x10 = _K9[ia_c - 1] + (0.10 - prof[rows, ia_c - 1]) / np.maximum(prof[rows, ia_c] - prof[rows, ia_c - 1], 1e-6)
    x90 = _K9[ib_c - 1] + (0.90 - prof[rows, ib_c - 1]) / np.maximum(prof[rows, ib_c] - prof[rows, ib_c - 1], 1e-6)
    w = x90 - x10
    w[~valid] = np.nan
    return w

def edge_list(truth, thr=8.0, step_thr=25.0, max_w=7.8):
    """Horizontal chroma transitions in truth. Returns ys,xs,step,width_truth."""
    Hh, Ww = truth.shape
    g = np.abs(truth[:, 2:] - truth[:, :-2])  # x=1..W-2
    pad = np.pad(g, ((0, 0), (2, 2)), mode='constant')
    c = pad[:, 2:2 + Ww - 2]
    m = (c >= thr) & (c >= pad[:, 1:1 + Ww - 2]) & (c >= pad[:, 3:3 + Ww - 2]) & (c > pad[:, 0:Ww - 2]) & (c > pad[:, 4:4 + Ww - 2])
    ys, xs = np.where(m); xs = xs + 1
    ok = (xs >= 6) & (xs <= Ww - 7); ys = ys[ok]; xs = xs[ok]
    step = truth[ys, xs + 4] - truth[ys, xs - 4]
    ok = np.abs(step) > step_thr
    ys = ys[ok]; xs = xs[ok]; step = step[ok]
    prof = _profile(truth, ys, xs)
    prof = (prof - prof[:, :1]) / step[:, None]
    mono = np.all(np.diff(prof, axis=1) > -0.08, axis=1)
    ok = mono & (prof[:, 1] < 0.45) & (prof[:, 7] > 0.55) & (prof.min(1) > -0.15) & (prof.max(1) < 1.15)
    ys = ys[ok]; xs = xs[ok]; step = step[ok]; prof = prof[ok]
    widths = _widths_from_prof(prof).astype(np.float32)
    ok = np.isfinite(widths) & (widths > 0.2) & (widths < max_w)
    return ys[ok], xs[ok], step[ok], widths[ok]

def width_of(rec, ys, xs, truth_step):
    if len(ys) == 0: return np.zeros((0,), np.float32), np.zeros((0,), bool)
    raw = _profile(rec, ys, xs)
    denom = raw[:, 8] - raw[:, 0]
    good = np.abs(denom) > 0.35 * np.abs(truth_step)
    prof = np.zeros_like(raw)
    prof[good] = (raw[good] - raw[good, :1]) / denom[good, None]
    w = _widths_from_prof(prof[good]) if good.any() else np.zeros((0,), np.float32)
    w = w.astype(np.float32)
    w[(~np.isfinite(w)) | (w <= 0.05) | (w > 12.0)] = np.nan
    return w, good

def phase_shift_est(rec, truth):
    """rec(x) ~= truth(x - shift); estimate shift in luma px (positive = rec appears shifted right / truth left)."""
    r = rec[8:-8, 10:-10]; t = truth[8:-8, 10:-10]
    g = (truth[8:-8, 11:-9] - truth[8:-8, 9:-11]) * 0.5
    ag = np.abs(g)
    thr = max(3.0, float(np.percentile(ag, 95.0)))
    m = ag >= thr
    if m.sum() < 100: return float('nan')
    num = float(np.sum((r[m] - t[m]) * g[m])); den = float(np.sum(g[m] * g[m]))
    return -num / max(den, 1e-9)

def overshoot_stats(rec, truth, mask):
    ys, xs = np.where(mask)
    sel = (ys >= 2) & (ys < H - 2) & (xs >= 2) & (xs < W - 2)
    ys = ys[sel]; xs = xs[sel]
    if len(ys) == 0: return {'n': 0, 'mean': 0.0, 'p95': 0.0, 'p99': 0.0, 'max': 0.0, 'frac_gt4': 0.0, 'frac_gt8': 0.0}
    tmin = np.full(len(ys), 1e9, dtype=np.float32); tmax = np.full(len(ys), -1e9, dtype=np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            v = truth[ys + dy, xs + dx]
            tmin = np.minimum(tmin, v); tmax = np.maximum(tmax, v)
    rv = rec[ys, xs]
    over = np.maximum(rv - tmax, 0.0) + np.maximum(tmin - rv, 0.0)
    return {'n': int(len(ys)), 'mean': float(over.mean()), 'p95': float(np.percentile(over, 95)), 'p99': float(np.percentile(over, 99)),
            'max': float(over.max()), 'frac_gt4': float((over > 4.0).mean()), 'frac_gt8': float((over > 8.0).mean())}

def box_integral_max(arr, bw, bh):
    cs = np.pad(arr.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = cs[bh:, bw:] - cs[:-bh, bw:] - cs[bh:, :-bw] + cs[:-bh, :-bw]
    idx = np.unravel_index(np.argmax(s), s.shape)
    return int(idx[1]), int(idx[0]), float(s[idx] / (bw * bh))

def save_rgb_png(rgb_codes, path, size=None):
    a = np.clip(rgb_codes / 1023.0, 0.0, 1.0)
    u8 = (a ** 0.75 * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(u8, 'RGB')
    if size: img = img.resize(size, Image.NEAREST)
    img.save(path)

def summarize_clip(name):
    d = ROOT / name
    truth_y = np.load(d / 'truth_y.npy'); truth_cb = np.load(d / 'truth_cb.npy'); truth_cr = np.load(d / 'truth_cr.npy')
    N = truth_y.shape[0]
    meta = json.loads((d / 'meta.json').read_text())
    out = {'meta': meta, 'streams': {}}
    for stream in ('left', 'center'):
        frames = read_yuv420(d / ('dec_%s.yuv' % stream), N)
        agg = {v: {} for v in VARIANT_NAMES}
        n_acc = 0
        for fi in range(N):
            Yd, Cbd, Crd = frames[fi]
            ty, tcb, tcr = truth_y[fi], truth_cb[fi], truth_cr[fi]
            eval_mask = np.zeros((H, W), dtype=bool); eval_mask[8:-8, 8:-8] = True
            if name == 'hud_chart': eval_mask[788:892, :] = False
            # truth RGB
            rgb_truth = yuv_to_rgb_codes(ty, tcb, tcr)
            rgb_current = None
            # masks from truth (top 5% of positive gradients)
            luma_grad = np.abs(ty[:, 2:] - ty[:, :-2])
            lg_pos = luma_grad[8:-8, 8:-10]; lg_pos = lg_pos[lg_pos > 1.0]
            lg_thr = max(4.0, float(np.percentile(lg_pos, 95.0)) if lg_pos.size else 4.0)
            luma_edge = np.zeros((H, W), dtype=bool); luma_edge[:, 1:-1] = (luma_grad >= lg_thr)
            luma_edge[:8, :] = False; luma_edge[-8:, :] = False; luma_edge[:, :8] = False; luma_edge[:, -8:] = False
            cg = (np.abs(tcb[:, 2:] - tcb[:, :-2]) + np.abs(tcr[:, 2:] - tcr[:, :-2]))
            cg_pos = cg[8:-8, 8:-10]; cg_pos = cg_pos[cg_pos > 1.0]
            cg_thr = max(4.0, float(np.percentile(cg_pos, 95.0)) if cg_pos.size else 4.0)
            chroma_edge = np.zeros((H, W), dtype=bool); chroma_edge[:, 1:-1] = (cg >= cg_thr)
            chroma_edge[:8, :] = False; chroma_edge[-8:, :] = False; chroma_edge[:, :8] = False; chroma_edge[:, -8:] = False
            # truth edge widths (edges selected once per frame/plane)
            edge_sets = {}
            for plane_name, tplane in (('cb', tcb), ('cr', tcr)):
                ys, xs, step, wtruth = edge_list(tplane)
                edge_sets[plane_name] = (ys, xs, step)
                cur = agg.setdefault('_edges_' + plane_name, {})
                cur['width_truth_sum'] = cur.get('width_truth_sum', 0.0) + float(wtruth.sum())
                cur['width_truth_n'] = cur.get('width_truth_n', 0) + int(len(wtruth))
                cur['width_truth_sq'] = cur.get('width_truth_sq', 0.0) + float((wtruth ** 2).sum())
            variants_rgb = {}
            variants_cb = {}; variants_cr = {}
            for v in VARIANT_NAMES:
                rcb, rcr = reconstruct(v, Yd, Cbd, Crd)
                variants_cb[v] = rcb; variants_cr[v] = rcr
                rrgb = yuv_to_rgb_codes(Yd, rcb, rcr)
                variants_rgb[v] = rrgb
                if v == 'bilateral_current': rgb_current = rrgb
                m = agg[v]
                m.setdefault('count', 0)
                # chroma metrics
                ecb = (rcb - tcb)[eval_mask]; ecr = (rcr - tcr)[eval_mask]
                dcb = np.abs(ecb); dcr = np.abs(ecr)
                mse_c = float((ecb * ecb).mean() + (ecr * ecr).mean()) / 2.0
                m['chroma_mae_sum'] = m.get('chroma_mae_sum', 0.0) + float(dcb.mean() + dcr.mean()) / 2.0
                m['chroma_mse_sum'] = m.get('chroma_mse_sum', 0.0) + mse_c
                m['chroma_p99_sum'] = m.get('chroma_p99_sum', 0.0) + float(np.percentile(np.maximum(dcb, dcr), 99))
                # rgb metrics
                ergb = (rrgb - rgb_truth)[eval_mask]
                drgb = np.abs(ergb)
                m['rgb_mae_sum'] = m.get('rgb_mae_sum', 0.0) + float(drgb.mean())
                m['rgb_mse_sum'] = m.get('rgb_mse_sum', 0.0) + float((ergb * ergb).mean())
                m['rgb_p99_sum'] = m.get('rgb_p99_sum', 0.0) + float(np.percentile(drgb, 99))
                m['rgb_p999_sum'] = m.get('rgb_p999_sum', 0.0) + float(np.percentile(drgb, 99.9))
                m['rgb_max_sum'] = m.get('rgb_max_sum', 0.0) + float(drgb.max())
                m['rgb_frac_gt2_sum'] = m.get('rgb_frac_gt2_sum', 0.0) + float((drgb > 2.0).mean())
                m['rgb_frac_gt4_sum'] = m.get('rgb_frac_gt4_sum', 0.0) + float((drgb > 4.0).mean())
                m['rgb_frac_gt8_sum'] = m.get('rgb_frac_gt8_sum', 0.0) + float((drgb > 8.0).mean())
                # luma edge RGB error
                ler = np.abs(rrgb - rgb_truth)  # (H,W,3)
                m['rgb_edge_mae_sum'] = m.get('rgb_edge_mae_sum', 0.0) + float(ler[luma_edge].mean())
                m['rgb_edge_p99_sum'] = m.get('rgb_edge_p99_sum', 0.0) + float(np.percentile(ler[luma_edge], 99))
                # chroma-only RGB difference (truth luma, reconstructed chroma): isolates chroma reconstruction quality in RGB domain
                rgb_c = yuv_to_rgb_codes(ty, rcb, rcr)
                dc = np.abs(rgb_c - rgb_truth)[eval_mask]
                m['rgbc_mae_sum'] = m.get('rgbc_mae_sum', 0.0) + float(dc.mean())
                m['rgbc_p99_sum'] = m.get('rgbc_p99_sum', 0.0) + float(np.percentile(dc, 99))
                lerc = np.abs(rgb_c - rgb_truth)
                m['rgbc_edge_mae_sum'] = m.get('rgbc_edge_mae_sum', 0.0) + float(lerc[luma_edge].mean())
                m['rgbc_edge_p99_sum'] = m.get('rgbc_edge_p99_sum', 0.0) + float(np.percentile(lerc[luma_edge], 99))
                # phase shift estimate (chroma, horizontal)
                m['shift_cb_sum'] = m.get('shift_cb_sum', 0.0) + phase_shift_est(rcb, tcb)
                m['shift_cr_sum'] = m.get('shift_cr_sum', 0.0) + phase_shift_est(rcr, tcr)
                # chroma overshoot on chroma edges
                osb = overshoot_stats(rcb, tcb, chroma_edge); osr = overshoot_stats(rcr, tcr, chroma_edge)
                m['os_mean_sum'] = m.get('os_mean_sum', 0.0) + 0.5 * (osb['mean'] + osr['mean'])
                m['os_p99_sum'] = m.get('os_p99_sum', 0.0) + 0.5 * (osb['p99'] + osr['p99'])
                m['os_max'] = max(m.get('os_max', 0.0), osb['max'], osr['max'])
                # edge width per plane on common truth edges: need edges recomputed once per frame
                if '_edge_cache' not in agg:
                    agg['_edge_cache'] = None
                m['count'] += 1
            # edge widths after variants computed
            for plane_name in ('cb', 'cr'):
                ys, xs, step = edge_sets[plane_name]
                if len(ys) == 0: continue
                for v in VARIANT_NAMES:
                    rec = variants_cb[v] if plane_name == 'cb' else variants_cr[v]
                    wrec, good = width_of(rec, ys, xs, step)
                    valid = np.isfinite(wrec)
                    if not valid.any(): continue
                    key = 'edge_w_%s_sum' % plane_name; kn = 'edge_w_%s_n' % plane_name; ksq = 'edge_w_%s_sq' % plane_name; ka = 'edge_amp_%s_sum' % plane_name
                    m = agg[v]
                    m[key] = m.get(key, 0.0) + float(wrec[valid].sum())
                    m[kn] = m.get(kn, 0) + int(valid.sum())
                    m[ksq] = m.get(ksq, 0.0) + float((wrec[valid] ** 2).sum())
                    amp = np.abs(rec[ys, xs + 4] - rec[ys, xs - 4]) / np.abs(step)
                    m[ka] = m.get(ka, 0.0) + float(amp[good][valid].mean())
            # RGB diff vs current bilateral
            for v in VARIANT_NAMES:
                m = agg[v]
                diff = np.abs(variants_rgb[v] - rgb_current)[eval_mask]
                m['rgbdiff_vs_current_sum'] = m.get('rgbdiff_vs_current_sum', 0.0) + float(diff.mean())
                m['rgbdiff_vs_current_p99_sum'] = m.get('rgbdiff_vs_current_p99_sum', 0.0) + float(np.percentile(diff, 99))
                m['rgbdiff_vs_current_gt2_sum'] = m.get('rgbdiff_vs_current_gt2_sum', 0.0) + float((diff > 2.0).mean())
            n_acc += 1
        # normalize
        res_stream = {}
        for v in VARIANT_NAMES:
            m = agg[v]; cnt = m['count']
            r = {'chroma_mae': m['chroma_mae_sum'] / cnt,
                 'chroma_psnr_db': psnr(m['chroma_mse_sum'] / cnt),
                 'chroma_p99': m['chroma_p99_sum'] / cnt,
                 'rgb_mae': m['rgb_mae_sum'] / cnt,
                 'rgb_psnr_db': psnr(m['rgb_mse_sum'] / cnt),
                 'rgb_p99': m['rgb_p99_sum'] / cnt,
                 'rgb_p999': m['rgb_p999_sum'] / cnt,
                 'rgb_max': m['rgb_max_sum'] / cnt,
                 'rgb_frac_gt2': m['rgb_frac_gt2_sum'] / cnt,
                 'rgb_frac_gt4': m['rgb_frac_gt4_sum'] / cnt,
                 'rgb_frac_gt8': m['rgb_frac_gt8_sum'] / cnt,
                 'rgb_edge_mae': m['rgb_edge_mae_sum'] / cnt,
                 'rgb_edge_p99': m['rgb_edge_p99_sum'] / cnt,
                 'rgbc_mae': m.get('rgbc_mae_sum', 0.0) / cnt,
                 'rgbc_p99': m.get('rgbc_p99_sum', 0.0) / cnt,
                 'rgbc_edge_mae': m.get('rgbc_edge_mae_sum', 0.0) / cnt,
                 'rgbc_edge_p99': m.get('rgbc_edge_p99_sum', 0.0) / cnt,
                 'shift_cb_px': m['shift_cb_sum'] / cnt,
                 'shift_cr_px': m['shift_cr_sum'] / cnt,
                 'os_mean': m['os_mean_sum'] / cnt,
                 'os_p99': m['os_p99_sum'] / cnt,
                 'os_max': m['os_max'],
                 'rgbdiff_vs_current_mae': m['rgbdiff_vs_current_sum'] / cnt,
                 'rgbdiff_vs_current_p99': m['rgbdiff_vs_current_p99_sum'] / cnt,
                 'rgbdiff_vs_current_frac_gt2': m['rgbdiff_vs_current_gt2_sum'] / cnt}
            n = m.get('edge_w_cb_n', 0) + m.get('edge_w_cr_n', 0)
            if n > 0:
                r['edge_width_mean'] = (m.get('edge_w_cb_sum', 0.0) + m.get('edge_w_cr_sum', 0.0)) / n
                r['edge_amp_ratio_mean'] = (m.get('edge_amp_cb_sum', 0.0) + m.get('edge_amp_cr_sum', 0.0)) / n
                r['edge_n'] = n
            res_stream[v] = r
        # truth edge width
        tw_n = agg['_edges_cb']['width_truth_n'] + agg['_edges_cr']['width_truth_n']
        tw_sum = agg['_edges_cb']['width_truth_sum'] + agg['_edges_cr']['width_truth_sum']
        res_stream['truth_edge'] = {'edge_width_mean': tw_sum / max(tw_n, 1), 'edge_n': tw_n}
        out['streams'][stream] = res_stream
        print('  stream', stream, 'done; truth edge width %.3f px (n=%d)' % (tw_sum / max(tw_n, 1), tw_n), flush=True)
    # ---- visual crops for frame 1 (left stream) ----
    truth_y1, truth_cb1, truth_cr1 = truth_y[1], truth_cb[1], truth_cr[1]
    Yd, Cbd, Crd = read_yuv420(d / 'dec_left.yuv', N)[1]
    recs = {v: reconstruct(v, Yd, Cbd, Crd) for v in ['bilinear_center', 'bilateral_current', 'bilinear_left', 'bilateral_left_all', 'lanczos3_left']}
    rgb_truth = yuv_to_rgb_codes(truth_y1, truth_cb1, truth_cr1)
    rgb_map = {'truth': rgb_truth}
    for v, (rcb, rcr) in recs.items():
        rgb_map[v] = yuv_to_rgb_codes(Yd, rcb, rcr)
    eg = (np.abs(truth_cb1[:-1, :] - truth_cb1[1:, :]).mean(0) * 0 + 0)  # placeholder
    gx_e = np.abs(np.diff(truth_cb1, axis=1)).mean(0) + np.abs(np.diff(truth_cr1, axis=1)).mean(0)
    gy_e = np.abs(np.diff(truth_cb1, axis=0)).mean(1) + np.abs(np.diff(truth_cr1, axis=0)).mean(1)
    # 2D edge energy (smoothed via integral over 4 rows) : use subsampled gradient map
    gmap = np.zeros((H, W)); gmap[:, :-1] += np.abs(np.diff(truth_cb1, axis=1)) + np.abs(np.diff(truth_cr1, axis=1)); gmap[:-1, :] += np.abs(np.diff(truth_cb1, axis=0)) + np.abs(np.diff(truth_cr1, axis=0))
    bw, bh = 480, 360
    cx, cy, sc = box_integral_max(gmap[100:980, 100:1820], bw, bh)
    cx += 100; cy += 100
    panels = ['truth', 'bilateral_current', 'bilinear_left', 'bilateral_left_all', 'lanczos3_left']
    labels = {'truth': 'TRUTH 444', 'bilateral_current': 'CURRENT 6572 (bilat, center-assumed)', 'bilinear_left': 'bilinear left-corrected', 'bilateral_left_all': 'bilateral left-corrected', 'lanczos3_left': 'lanczos3 left-corrected'}
    strips = []
    for p in panels:
        crop = rgb_map[p][cy:cy + bh, cx:cx + bw]
        u8 = (np.clip(crop / 1023.0, 0, 1) ** 0.75 * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(u8, 'RGB')
        strips.append((labels[p], im))
    gap = 6
    sheet = Image.new('RGB', (len(panels) * bw + (len(panels) - 1) * gap, bh + 22), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for i, (lab, im) in enumerate(strips):
        sheet.paste(im, (i * (bw + gap), 22)); dr.text((i * (bw + gap) + 4, 4), lab, fill=(255, 255, 255))
    strip_path = CROPS / ('%s_strip.png' % name); sheet.save(strip_path)
    # zoomed 2x selected subcrop 240x180 at center of chosen window
    sx, sy, sw, sh = cx + 120, cy + 90, 240, 180
    sheetz = Image.new('RGB', (len(panels) * sw * 2 + (len(panels) - 1) * gap, sh * 2 + 22), (20, 20, 20))
    drz = ImageDraw.Draw(sheetz)
    for i, (lab, im) in enumerate(strips):
        sub = im.crop((sx - cx, sy - cy, sx - cx + sw, sy - cy + sh)).resize((sw * 2, sh * 2), Image.NEAREST)
        sheetz.paste(sub, (i * (sw * 2 + gap), 22)); drz.text((i * (sw * 2 + gap) + 4, 4), lab, fill=(255, 255, 255))
    zoom_path = CROPS / ('%s_zoom2x.png' % name); sheetz.save(zoom_path)
    out['crops'] = {'window': [cx, cy, bw, bh], 'strip': str(strip_path), 'zoom2x': str(zoom_path)}
    print('  crops', cx, cy, strip_path, flush=True)
    return out

if __name__ == '__main__':
    t0 = time.time()
    names = sys.argv[1:] if len(sys.argv) > 1 else ['hud_chart', 'ugc_concert', 'flowers', 'meridian', 'sparks', 'dvb_harbor']
    allres = {}
    for name in names:
        if not (ROOT / name / 'meta.json').exists():
            print('skip missing', name, flush=True); continue
        print('=== EVAL', name, flush=True)
        allres[name] = summarize_clip(name)
        (ROOT / 'offline_results_partial.json').write_text(json.dumps(allres, indent=1), encoding='utf-8')
    (ROOT / 'offline_results.json').write_text(json.dumps(allres, indent=1), encoding='utf-8')
    print('CHROMA_EVAL_DONE %.1fs' % (time.time() - t0), flush=True)
