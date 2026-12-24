#!/usr/bin/env python3
"""Temporal consistency metrics for IQ-AUDIT-007 pair evaluation (pure numpy, offline).

Evaluation frames are assumed already aligned in time and space (same frame index, same geometry).
Flicker: difference between evaluation temporal delta and reference temporal delta.
Ghosting/static flutter proxy: evaluation temporal delta inside regions that are static in the reference.
No optical flow / motion compensation is applied here; this is a frame-aligned temporal metric.
"""
import numpy as np


def _as2d(x):
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=2) if x.ndim == 3 else x


def _corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    da = float(np.sqrt(np.mean(a * a))); db = float(np.sqrt(np.mean(b * b)))
    if da < 1e-12 or db < 1e-12:
        return None
    return float(np.mean(a * b) / (da * db))


def temporal_metrics(eval_frames, ref_frames, code_scale=1023.0, static_thresh=0.002, return_per_frame=False):
    if len(eval_frames) != len(ref_frames):
        raise ValueError('frame count mismatch %d vs %d' % (len(eval_frames), len(ref_frames)))
    n = len(eval_frames)
    if n < 2:
        return {'frames_analyzed': n, 'status': 'INSUFFICIENT_FRAMES (need >=2 consecutive aligned frames)'}
    e = [_as2d(x).astype(np.float32) for x in eval_frames]
    r = [_as2d(x).astype(np.float32) for x in ref_frames]
    flick = []; ref_motion = []; static_ghost = []; corrs = []; per_frame = []
    for t in range(1, n):
        de = e[t] - e[t - 1]; dr = r[t] - r[t - 1]
        fl = float(np.abs(de - dr).mean())
        rm = float(np.abs(dr).mean())
        static = np.abs(dr) < static_thresh
        ghost = float(np.abs(de)[static].mean()) if static.any() else 0.0
        c = _corr(de, dr)
        flick.append(fl); ref_motion.append(rm); static_ghost.append(ghost)
        if c is not None: corrs.append(c)
        per_frame.append({'t': t, 'flicker_error_codes': fl * code_scale, 'ref_motion_codes': rm * code_scale,
                          'static_ref_fraction': float(static.mean()), 'static_ghosting_codes': ghost * code_scale,
                          'temporal_delta_corr': c})
    out = {
        'frames_analyzed': n,
        'flicker_error_mean_codes': float(np.mean(flick) * code_scale),
        'flicker_error_p95_codes': float(np.percentile(np.array(flick) * code_scale, 95)),
        'ref_motion_mean_codes': float(np.mean(ref_motion) * code_scale),
        'flicker_rel_motion': float(np.mean(flick) / max(np.mean(ref_motion), 1e-12)),
        'static_ghosting_mean_codes': float(np.mean(static_ghost) * code_scale),
        'temporal_delta_corr_mean': float(np.mean(corrs)) if corrs else None,
        'method': 'frame-aligned temporal difference (no optical flow); codes = normalized_delta * %.0f' % code_scale,
    }
    if return_per_frame:
        out['per_frame'] = per_frame
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    ref = [np.cumsum(rng.normal(0, 0.01, (64, 64)), axis=0).astype(np.float32) for _ in range(5)]
    ev = [x + rng.normal(0, 0.005, x.shape).astype(np.float32) for x in ref]
    print(temporal_metrics(ev, ref))
