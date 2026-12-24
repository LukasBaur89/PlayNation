#!/usr/bin/env python3
"""IQ-AUDIT-005 automatic image-feature synchronization + drift/quality report.

Usage:
  python align_pairs.py --ref ps5_reference_4k.* --cap remoteplay_pc.* [--json-out sync.json] [--analysis-fps 30]

Method (offline, pure numpy):
  1. decode both videos to small gray thumbnails (32x18) at a common analysis rate (default 30 fps);
  2. build per-frame feature vectors (mean-removed luma + horizontal/vertical gradients, L2 normalized);
  3. full temporal similarity matrix S = F_ref @ F_cap^T, global lag = best diagonal;
  4. per-2s-window local lag search around the global lag -> robust linear fit (start offset + drift ppm);
  5. per-frame matched correlation -> matched/unmatched fraction, low-correlation runs, candidate cuts;
  6. geometry check from thumbnail active-area bounding box/aspect.
No app changes, no build.
"""
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

FFMPEG = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'


def extract_thumbs(path, fps=30, w=32, h=18, max_frames=200000):
    cmd = [FFMPEG, '-v', 'error', '-i', str(path), '-map', '0:v:0', '-an',
           '-vf', 'fps=%s,scale=%d:%d:flags=area,format=gray' % (fps, w, h),
           '-vsync', '0', '-frames:v', str(max_frames), '-f', 'rawvideo', '-']
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError('thumbnail extract failed: %s' % r.stderr.decode('utf-8', 'replace')[-600:])
    n = len(r.stdout) // (w * h)
    a = np.frombuffer(r.stdout[:n * w * h], dtype=np.uint8).reshape(n, h, w).astype(np.float32) / 255.0
    return a


def make_feats(th):
    n, h, w = th.shape
    z = th - th.mean(axis=(1, 2), keepdims=True)
    gx = np.zeros_like(z); gy = np.zeros_like(z)
    gx[:, :, 1:-1] = z[:, :, 2:] - z[:, :, :-2]
    gy[:, 1:-1, :] = z[:, 2:, :] - z[:, :-2, :]
    f = np.concatenate([z.reshape(n, -1), 0.5 * gx.reshape(n, -1), 0.5 * gy.reshape(n, -1)], axis=1)
    nrm = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.maximum(nrm, 1e-6), nrm[:, 0]


def diag_stats(S, d, min_overlap=15):
    Nr, Nc = S.shape
    i0 = max(0, d); j0 = i0 - d
    n = min(Nr - i0, Nc - j0)
    if n < min_overlap:
        return None, 0
    vals = S[np.arange(i0, i0 + n), np.arange(j0, j0 + n)]
    return float(vals.mean()), n


def best_lag(S, d_lo, d_hi):
    best = None
    for d in range(int(d_lo), int(d_hi) + 1):
        m, n = diag_stats(S, d)
        if m is None:
            continue
        if best is None or m > best[0]:
            best = (m, d, n)
    return best


def active_bbox(th, thr=0.035):
    """mean-thumbnail active content bounding box fractions (detect letterbox/chrome)."""
    mean = th.mean(axis=0)
    h, w = mean.shape
    rows = np.where(mean.mean(axis=1) > thr)[0]
    cols = np.where(mean.mean(axis=0) > thr)[0]
    if len(rows) == 0 or len(cols) == 0:
        return {'x0': 0.0, 'x1': 1.0, 'y0': 0.0, 'y1': 1.0, 'width_frac': 1.0, 'height_frac': 1.0, 'aspect': w / h}
    x0, x1 = cols[0] / w, (cols[-1] + 1) / w
    y0, y1 = rows[0] / h, (rows[-1] + 1) / h
    return {'x0': float(x0), 'x1': float(x1), 'y0': float(y0), 'y1': float(y1),
            'width_frac': float(x1 - x0), 'height_frac': float(y1 - y0),
            'aspect': float((x1 - x0) * w / max((y1 - y0) * h, 1e-6))}


def align(ref_path, cap_path, analysis_fps=30, geometry=True):
    out = {'ref': str(ref_path), 'cap': str(cap_path), 'analysis_fps': analysis_fps}
    try:
        tr = extract_thumbs(ref_path, fps=analysis_fps)
        tc = extract_thumbs(cap_path, fps=analysis_fps)
    except Exception as e:
        out.update({'ok': False, 'error': str(e)})
        return out
    Nr, Nc = len(tr), len(tc)
    out['frames'] = {'ref_analysis_frames': int(Nr), 'cap_analysis_frames': int(Nc),
                     'ref_duration_s': round(Nr / analysis_fps, 3), 'cap_duration_s': round(Nc / analysis_fps, 3)}
    if Nr < 30 or Nc < 30:
        out.update({'ok': False, 'error': 'too few frames for synchronization (need >=30 analysis frames)'})
        return out
    fr, nr = make_feats(tr); fc, nc = make_feats(tc)
    # mask near-black/blank frames as invalid for correlation
    vr = nr > 1e-4; vc = nc > 1e-4
    fr2 = fr * vr[:, None]; fc2 = fc * vc[:, None]
    S = (fr2 @ fc2.T).astype(np.float32)  # Nr x Nc
    # zero invalid rows/cols contribution
    S[~vr, :] = 0.0; S[:, ~vc] = 0.0
    max_lag = max(abs(Nr - Nc) + 2 * analysis_fps, min(int(20 * analysis_fps), max(Nr, Nc)))
    gl = best_lag(S, -max_lag, max_lag)
    if gl is None:
        out.update({'ok': False, 'error': 'no valid overlap lag'})
        return out
    gcorr, d0, nover = gl
    # local window lag estimation for drift
    win = int(2.0 * analysis_fps); step = int(1.0 * analysis_fps); search = int(0.5 * analysis_fps)
    pts_t = []; pts_lag = []; pts_corr = []
    for w0 in range(0, max(Nr - win + 1, 1), step):
        w1 = min(Nr, w0 + win)
        if w1 - w0 < analysis_fps // 2:
            continue
        best = None
        for dd in range(d0 - search, d0 + search + 1):
            i0 = max(w0, dd); j0 = i0 - dd
            n = min(w1 - i0, Nc - j0)
            if n < analysis_fps // 2 or i0 < 0:
                continue
            m = float(S[np.arange(i0, i0 + n), np.arange(j0, j0 + n)].mean())
            if best is None or m > best[0]:
                best = (m, dd)
        if best is not None:
            pts_t.append((w0 + w1 - 1) * 0.5 / analysis_fps)
            pts_lag.append(best[1]); pts_corr.append(best[0])
    # robust linear fit lag(t) = lag_at_mid + b*(t - t_mid)  (lag in analysis frames, t in seconds)
    tmid = (Nr - 1) * 0.5 / analysis_fps
    drift_ppm = 0.0; offset_start_s = d0 / analysis_fps; offset_end_s = d0 / analysis_fps; fit_info = None
    if len(pts_t) >= 3:
        t = np.array(pts_t); lg = np.array(pts_lag, dtype=np.float64); cs = np.array(pts_corr)
        keep = cs >= max(0.60, float(np.median(cs)) - 0.15)
        if keep.sum() >= 3:
            t = t[keep]; lg = lg[keep]
            A = np.vstack([np.ones_like(t), t - tmid]).T
            coef, *_ = np.linalg.lstsq(A, lg, rcond=None)
            lag_mid, b_ps = coef  # b_ps = frames of lag change per second
            # one robust re-fit rejecting windows with residual > 2 frames
            resid = lg - (lag_mid + b_ps * (t - tmid))
            keep2 = np.abs(resid) <= 2.5
            if keep2.sum() >= 3:
                A2 = np.vstack([np.ones_like(t[keep2]), t[keep2] - tmid]).T
                coef, *_ = np.linalg.lstsq(A2, lg[keep2], rcond=None)
                lag_mid, b_ps = coef
            drift_ppm = float(b_ps / (analysis_fps) * 1e6)  # lag frames per ref frame * 1e6
            offset_start_s = float((lag_mid + b_ps * (0.0 - tmid)) / analysis_fps)
            offset_end_s = float((lag_mid + b_ps * ((Nr - 1) / analysis_fps - tmid)) / analysis_fps)
            fit_info = {'windows_used': int(len(t)), 'lag_at_mid_frames': float(lag_mid), 'lag_slope_frames_per_s': float(b_ps)}
    # matched correlation using fitted per-time lag
    idx_ref = np.arange(Nr)
    lag_i = (offset_start_s + (offset_end_s - offset_start_s) * (idx_ref / max(Nr - 1, 1))) * analysis_fps
    j_i = np.round(idx_ref - lag_i).astype(np.int64)
    inb = (j_i >= 0) & (j_i < Nc)
    corr = np.full(Nr, np.nan, dtype=np.float32)
    corr[inb & vr] = S[np.arange(Nr)[inb & vr], j_i[inb & vr]]
    valid_in = inb & vr & vc[np.clip(j_i, 0, Nc - 1)]
    cv = corr[valid_in]
    cv = cv[np.isfinite(cv)]
    def q(x, p):
        return float(np.quantile(x, p)) if len(x) else None
    # low-correlation runs (>=0.3 s)
    low = np.zeros(Nr, dtype=bool)
    low[inb & vr] = (corr[inb & vr] < 0.60)
    runs = []
    st = None
    for i, v in enumerate(low):
        if v and st is None: st = i
        if (not v) and st is not None:
            if i - st >= max(3, int(0.3 * analysis_fps)):
                runs.append({'start_s': round(st / analysis_fps, 3), 'end_s': round(i / analysis_fps, 3), 'duration_s': round((i - st) / analysis_fps, 3)})
            st = None
    if st is not None and Nr - st >= max(3, int(0.3 * analysis_fps)):
        runs.append({'start_s': round(st / analysis_fps, 3), 'end_s': round(Nr / analysis_fps, 3), 'duration_s': round((Nr - st) / analysis_fps, 3)})
    # candidate cuts: large consecutive thumbnail difference
    def cuts(th):
        if len(th) < 2: return []
        d = np.abs(np.diff(th, axis=0)).mean(axis=(1, 2))
        p95 = float(np.quantile(d, 0.95)) if len(d) else 0.0
        thr = max(0.15, 3.0 * p95)
        idx = np.where(d > thr)[0]
        return [round(float((i + 1) / analysis_fps), 3) for i in idx[:200]]
    cuts_ref = cuts(tr); cuts_cap = cuts(tc)
    # duplicates at analysis rate
    def dup_frac(th):
        if len(th) < 2: return 0.0, 0
        d = np.abs(np.diff(th, axis=0)).mean(axis=(1, 2))
        m = d < 0.002
        return float(m.mean()), int(m.sum())
    dr, dnr = dup_frac(tr); dc, dnc = dup_frac(tc)
    overlap_frames = int(inb.sum())
    stats = {
        'global_lag_frames': int(d0), 'global_lag_s': round(d0 / analysis_fps, 3), 'global_diag_mean_corr': float(gcorr),
        'offset_start_s': round(offset_start_s, 4), 'offset_end_s': round(offset_end_s, 4), 'offset_mid_s': round(0.5 * (offset_start_s + offset_end_s), 4),
        'drift_ppm': round(drift_ppm, 2), 'fit': fit_info,
        'overlap_frames': overlap_frames, 'overlap_fraction_of_ref': round(overlap_frames / max(Nr, 1), 4),
        'mean_corr': float(cv.mean()) if len(cv) else None, 'median_corr': q(cv, 0.5), 'p05_corr': q(cv, 0.05), 'p95_corr': q(cv, 0.95),
        'frac_corr_ge_0.85': float((cv >= 0.85).mean()) if len(cv) else None,
        'frac_corr_lt_0.60': float((cv < 0.60).mean()) if len(cv) else None,
        'unmatched_frames': int((~valid_in).sum()),
        'low_corr_runs': runs,
        'cuts_ref_s': cuts_ref, 'cuts_cap_s': cuts_cap,
        'duplicate_fraction_at_analysis_fps': {'ref': dr, 'cap': dc},
    }
    geo = None
    if geometry:
        br = active_bbox(tr); bc = active_bbox(tc)
        aspect_ref = 16.0 / 9.0
        aspect_diff_pct = abs(bc['aspect'] - br['aspect']) / max(br['aspect'], 1e-6) * 100.0 if bc['aspect'] and br['aspect'] else None
        geo = {'ref_active_bbox': br, 'cap_active_bbox': bc,
               'aspect_diff_pct': float(aspect_diff_pct) if aspect_diff_pct is not None else None,
               'geometry_ok': bool(aspect_diff_pct is not None and aspect_diff_pct <= 2.0 and bc['width_frac'] >= 0.80 and bc['height_frac'] >= 0.80)}
        out['geometry'] = geo
    thresholds = {'mean_corr_min': 0.85, 'overlap_fraction_min': 0.80, 'abs_drift_ppm_max': 2000.0,
                  'frac_corr_ge_0.85_min': 0.80, 'frac_corr_lt_0.60_max': 0.05, 'max_low_corr_run_s': 1.0,
                  'geometry_aspect_diff_pct_max': 2.0}
    sync_ok = bool(stats['mean_corr'] is not None and stats['mean_corr'] >= thresholds['mean_corr_min']
                   and stats['overlap_fraction_of_ref'] >= thresholds['overlap_fraction_min']
                   and abs(stats['drift_ppm']) <= thresholds['abs_drift_ppm_max']
                   and stats['frac_corr_ge_0.85'] is not None and stats['frac_corr_ge_0.85'] >= thresholds['frac_corr_ge_0.85_min']
                   and stats['frac_corr_lt_0.60'] is not None and stats['frac_corr_lt_0.60'] <= thresholds['frac_corr_lt_0.60_max']
                   and (len(runs) == 0 or max(r['duration_s'] for r in runs) <= thresholds['max_low_corr_run_s']))
    mismatch = bool(stats['mean_corr'] is not None and stats['mean_corr'] < 0.60)
    geometry_ok = True if geo is None else geo['geometry_ok']
    out.update({'ok': True, 'stats': stats, 'thresholds': thresholds,
                'sync_ok': bool(sync_ok and geometry_ok), 'mismatch_detected': mismatch, 'geometry_ok': bool(geometry_ok)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--cap', required=True)
    ap.add_argument('--analysis-fps', type=int, default=30)
    ap.add_argument('--json-out', default=None)
    a = ap.parse_args()
    res = align(a.ref, a.cap, analysis_fps=a.analysis_fps)
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(txt, encoding='utf-8')
    else:
        print(txt)


if __name__ == '__main__':
    main()
