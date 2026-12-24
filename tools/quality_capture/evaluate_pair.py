#!/usr/bin/env python3
"""IQ-AUDIT-007 Paired Reference Evaluation Framework (offline; pure numpy + ffmpeg/ffprobe).

Usage:
  python evaluate_pair.py --ref PS5_ref.* --cap PC_remoteplay.* --out out.json
         [--origin pc_proxy|ipad_pre_metalfx|ipad_original] [--grid 2732x1537]
         [--max-frames 6] [--temporal-frames 8] [--temporal-fps 10] [--production-approval]
  python evaluate_pair.py --synthetic-validation F:/a64data/iq007_out/synthetic_validation.json

Separated release flags (IQ-AUDIT-008; never automatically production):
  sdr_proxy_sr_evaluation_allowed : PS5 ref + PC proxy, both SDR with known metadata, sync/geometry reliable
  hdr_proxy_sr_evaluation_allowed : PS5 ref + PC proxy, both truly HDR (PQ+BT.2020+>=10bit), sync/geometry reliable
  hdr_quality_evaluation_allowed  : hdr_proxy + matching HDR primaries + known ranges (reliable HDR reference/normalization)
  ipad_pipeline_evaluation_allowed: iPad original/pre-MetalFX frames + PS5 ref, known non-mixed colour domain, sync/geometry
  production_training_approved    : only VALID_PAIR (iPad original frames, HDR verified) + explicit --production-approval; never automatic
LPIPS is reported only if a real LPIPS backend is provided; otherwise {"lpips": null, "status": "NOT_MEASURED"}.
No app/build changes; offline only.
"""
import argparse, json, subprocess, sys, tempfile, shutil, math, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_media
import align_pairs
import color_normalize as cn
import compare_detail as cd
import compare_temporal as ct

FF = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'
W_HDR = np.array([0.2627, 0.6780, 0.0593], dtype=np.float64)


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def _run_bytes(cmd, timeout=180):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError('ffmpeg failed: %s' % r.stderr.decode('utf-8', 'replace')[-800:])
    return r.stdout


def _crop_filter(active_bbox):
    """Build an ffmpeg crop filter from alignment geometry if letterbox/chrome is detected."""
    if not active_bbox:
        return None
    x0, x1 = active_bbox.get('x0', 0.0), active_bbox.get('x1', 1.0)
    y0, y1 = active_bbox.get('y0', 0.0), active_bbox.get('y1', 1.0)
    if (x1 - x0) >= 0.985 and (y1 - y0) >= 0.985:
        return None
    # guard tiny/zero boxes
    if x1 - x0 < 0.2 or y1 - y0 < 0.2:
        return None
    return 'crop=iw*%.6f:ih*%.6f:iw*%.6f:ih*%.6f' % (x1 - x0, y1 - y0, x0, y0)


def decode_frame_rgb16(path, t, grid, crop_filter=None):
    w, h = grid
    vf = []
    if crop_filter: vf.append(crop_filter)
    vf.append('scale=%d:%d:flags=lanczos' % (w, h))
    vf.append('format=rgb48le')
    raw = _run_bytes([FF, '-v', 'error', '-ss', '%.4f' % max(0.0, t), '-i', str(path), '-frames:v', '1', '-vf', ','.join(vf), '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'])
    n = w * h * 3 * 2
    if len(raw) < n:
        raise RuntimeError('decode_frame_rgb16: short frame (%d < %d)' % (len(raw), n))
    a = np.frombuffer(raw[:n], dtype='<u2').reshape(h, w, 3).astype(np.float32) / 65535.0
    return a


def decode_sequence_rgb(path, start, duration, fps, grid, crop_filter=None, max_frames=12):
    w, h = grid
    vf = []
    if crop_filter: vf.append(crop_filter)
    vf.append('fps=%s' % fps)
    vf.append('scale=%d:%d:flags=lanczos' % (w, h))
    vf.append('format=rgb48le')
    raw = _run_bytes([FF, '-v', 'error', '-ss', '%.4f' % max(0.0, start), '-t', '%.4f' % duration, '-i', str(path), '-an',
                      '-vf', ','.join(vf), '-frames:v', str(max_frames), '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'])
    fsz = w * h * 3 * 2
    n = min(len(raw) // fsz, max_frames)
    if n <= 0:
        return []
    a = np.frombuffer(raw[:n * fsz], dtype='<u2').reshape(n, h, w, 3).astype(np.float32) / 65535.0
    return [a[i] for i in range(n)]


def codes_from_linear(lin_working, ref_transfer, mixed, nits_scale_sdr):
    """Convert common working-space linear RGB to reference-transfer code domain for perceptual metrics."""
    if cn.transfer_class(ref_transfer) == 'pq':
        lin = lin_working
    else:
        lin = lin_working / nits_scale_sdr if mixed else lin_working
    return cn.from_linear(lin, ref_transfer)


def luma_from_rgb_code(rgb_code):
    return np.tensordot(np.asarray(rgb_code, dtype=np.float64), W_HDR, axes=([-1], [0]))


def evaluate_pair(ref_path, cap_path, grid=(2732, 1537), max_frames=6, temporal_frames=8, temporal_fps=10,
                  origin='pc_proxy', production_approval=False, do_dups=True, log=print):
    ref_path = str(ref_path); cap_path = str(cap_path)
    res = {'audit': 'IQ-AUDIT-007', 'framework': 'evaluate_pair.py v1', 'origin': origin,
           'inputs': {'ref': {'path': ref_path, 'sha256': sha256_file(ref_path), 'size_bytes': Path(ref_path).stat().st_size},
                      'cap': {'path': cap_path, 'sha256': sha256_file(cap_path), 'size_bytes': Path(cap_path).stat().st_size}},
           'evaluation_grid': list(grid), 'measurement_domains': {
               'alignment': 'visual feature correlation (not a quality metric)',
               'detail_metrics': 'reference-transfer code-domain luma, data_range=1.0 (computable metric; no claim until compared to 4K ref)',
               'colour_metrics': 'RGB code-domain bias proxies; deltaE_ITP not implemented',
               'lpips': 'NOT_MEASURED unless real backend available'},
           'warnings': []}
    # ---- probes & alignment ----
    pr = probe_media.probe(ref_path, do_dups=do_dups)
    pc = probe_media.probe(cap_path, do_dups=do_dups)
    al = align_pairs.align(ref_path, cap_path)
    res['probe'] = {'ref': pr, 'cap': pc}
    res['alignment'] = al
    probe_ok = bool(pr.get('ok') and pc.get('ok'))
    sync_ok = bool(al.get('ok') and al.get('sync_ok'))
    geom_ok = bool(al.get('ok') and al.get('geometry_ok', False))
    hdr_ok = bool(probe_ok and pr.get('hdr_check', {}).get('hdr_verified') and pc.get('hdr_check', {}).get('hdr_verified'))
    rmeta = cn.meta_from_probe(pr); cmeta = cn.meta_from_probe(pc)
    r_tc = cn.transfer_class(rmeta.get('transfer')); c_tc = cn.transfer_class(cmeta.get('transfer'))
    try:
        cn.check_meta(rmeta); cn.check_meta(cmeta); meta_ok = True; meta_errs = []
    except Exception as e:
        meta_ok = False; meta_errs = [str(e)]
    if not meta_ok or r_tc == 'unknown' or c_tc == 'unknown':
        color_domain = 'UNKNOWN'
    elif r_tc == 'pq' and c_tc == 'pq':
        color_domain = 'HDR_BOTH'
    elif r_tc == 'pq' or c_tc == 'pq':
        color_domain = 'MIXED_SDR_HDR'
    else:
        color_domain = 'SDR_BOTH'
    rp = str(rmeta.get('primaries') or '').lower(); cp = str(cmeta.get('primaries') or '').lower()
    both_bt2020 = rp in ('bt2020', 'bt.2020') and cp in ('bt2020', 'bt.2020')
    hdr_both = bool(meta_ok and color_domain == 'HDR_BOTH' and (rmeta.get('bit_depth') or 0) >= 10 and (cmeta.get('bit_depth') or 0) >= 10 and both_bt2020)
    sdr_both = bool(meta_ok and color_domain == 'SDR_BOTH')
    base_sync = bool(probe_ok and al.get('ok') and sync_ok and geom_ok)
    ranges_known = all((str(x.get('range') or '').lower() in ('tv', 'limited', 'pc', 'full', 'jpeg', 'mpeg')) for x in (rmeta, cmeta))
    # status (four IQ-005 labels; colour domain is reported separately)
    if not probe_ok or not al.get('ok') or not sync_ok:
        status = 'REJECTED'
    elif not hdr_both:
        status = 'HDR_UNVERIFIED'
    elif origin == 'ipad_original':
        status = 'VALID_PAIR'
    else:
        status = 'PROXY_ONLY'
    # --- separated release flags (IQ-AUDIT-008) ---
    hdr_common = bool(base_sync and hdr_both and origin == 'pc_proxy')
    hdr_quality_ok = bool(hdr_common and rp == cp and ranges_known)
    release_flags = {
        'sdr_proxy_sr_evaluation_allowed': bool(base_sync and sdr_both and origin == 'pc_proxy'),
        'hdr_proxy_sr_evaluation_allowed': bool(hdr_common),
        'hdr_quality_evaluation_allowed': bool(hdr_quality_ok),
        'ipad_pipeline_evaluation_allowed': bool(base_sync and origin in ('ipad_pre_metalfx', 'ipad_original') and (hdr_both or sdr_both)),
        'production_training_approved': bool(status == 'VALID_PAIR' and hdr_both and base_sync and origin == 'ipad_original' and production_approval),
    }
    release_flags_requirements = {
        'sdr_proxy_sr_evaluation_allowed': 'probe_ok + sync_ok + geometry_ok + both sources SDR with known colour metadata (transfer/primaries) + origin=pc_proxy; HDR claims NOT allowed',
        'hdr_proxy_sr_evaluation_allowed': 'probe_ok + sync_ok + geometry_ok + both sources truly HDR (PQ + BT.2020 + bit_depth>=10) + origin=pc_proxy',
        'hdr_quality_evaluation_allowed': 'hdr_proxy_sr_evaluation_allowed + matching HDR primaries + known colour ranges for reliable HDR reference/luminance normalization',
        'ipad_pipeline_evaluation_allowed': 'probe_ok + sync_ok + geometry_ok + origin in (ipad_pre_metalfx, ipad_original) + non-mixed known colour domain (SDR_BOTH or HDR_BOTH)',
        'production_training_approved': 'status=VALID_PAIR (origin=ipad_original + HDR verified both) + sync/geometry + explicit --production-approval; NEVER automatic',
    }
    release_gate_details = {
        'probe_ok': bool(probe_ok), 'sync_ok': bool(sync_ok), 'geometry_ok': bool(geom_ok), 'meta_ok': bool(meta_ok), 'meta_errors': meta_errs,
        'color_domain': color_domain, 'both_bt2020': bool(both_bt2020), 'hdr_both_verified': bool(hdr_both), 'sdr_both_verified': bool(sdr_both),
        'ranges_known': bool(ranges_known), 'primaries_equal': bool(rp == cp), 'origin': origin, 'production_approval_flag': bool(production_approval),
    }
    res['color_domain'] = color_domain
    res['status'] = status
    res['data_use_status'] = 'REAL_GAME_PROXY' if origin == 'pc_proxy' else ('IPAD_PRE_METALFX' if origin == 'ipad_pre_metalfx' else 'IPAD_ORIGINAL')
    res['release_flags'] = release_flags
    res['release_flags_requirements'] = release_flags_requirements
    res['release_gate_details'] = release_gate_details
    if status == 'REJECTED':
        res['detail'] = {'status': 'NOT_EVALUATED (REJECTED)'}
        res['colour'] = {'status': 'NOT_EVALUATED'}
        res['temporal'] = {'status': 'NOT_EVALUATED'}
        return res
    if not meta_ok:
        res['warnings'].append('colour metadata unsupported/incomplete: %s' % '; '.join(meta_errs))
        res['detail'] = {'status': 'NOT_EVALUATED (colour metadata unknown)'}
        res['colour'] = {'status': 'NOT_EVALUATED (colour metadata unknown)'}
        res['temporal'] = {'status': 'NOT_EVALUATED (colour metadata unknown)'}
        return res
    if color_domain == 'MIXED_SDR_HDR':
        res['warnings'].append('MIXED SDR/HDR pair: all proxy/quality/training flags remain false; metrics are diagnostic only')
    if not hdr_both:
        res['warnings'].append('HDR metadata not verified on both files (color_domain=%s): HDR proxy/quality/production flags remain false; SDR proxy flag depends on both SDR with known metadata' % color_domain)
    ref_tc = rmeta.get('transfer')
    # geometry crops (only when meaningful letterbox/chrome detected)
    geo = al.get('geometry', {})
    crop_ref = _crop_filter(geo.get('ref_active_bbox'))
    crop_cap = _crop_filter(geo.get('cap_active_bbox'))
    res['geometry_processing'] = {'ref_crop_filter': crop_ref, 'cap_crop_filter': crop_cap,
                                  'note': 'only active content area is cropped when letterbox/chrome >1.5% detected; then resized to evaluation grid'}
    # overlap timing
    st = al.get('stats', {})
    dur_ref = al.get('frames', {}).get('ref_duration_s', 0.0)
    dur_cap = al.get('frames', {}).get('cap_duration_s', 0.0)
    off0 = st.get('offset_start_s', 0.0); off1 = st.get('offset_end_s', 0.0)
    t_ref_lo = max(0.0, off0); t_ref_hi = min(dur_ref, dur_cap + off1) if dur_cap else dur_ref
    if t_ref_hi - t_ref_lo <= 0.1:
        t_ref_lo = 0.0; t_ref_hi = min(dur_ref, max(dur_ref, dur_cap))
    def cap_time_for_ref(tr):
        if dur_ref > 0:
            off = off0 + (off1 - off0) * (tr / dur_ref)
        else:
            off = off0
        return tr - off
    # sample times evenly in overlap
    n = max(1, int(max_frames))
    times_ref = [t_ref_lo + (t_ref_hi - t_ref_lo) * (i + 0.5) / n for i in range(n)]
    detail_list = []; color_list = []; frames_meta = []
    for i, tr in enumerate(times_ref):
        tc = cap_time_for_ref(tr)
        if tc < 0 or tc >= dur_cap and dur_cap > 0:
            res['warnings'].append('sample %d skipped: cap time %.3f out of range' % (i, tc)); continue
        ref_code = decode_frame_rgb16(ref_path, tr, grid, crop_ref)
        cap_code_raw = decode_frame_rgb16(cap_path, tc, grid, crop_cap)
        try:
            ref_lin, cap_lin, nrep = cn.normalize_pair(ref_code, cap_code_raw, rmeta, cmeta)
        except Exception as e:
            res['warnings'].append('normalization failed at sample %d: %s' % (i, e)); continue
        mixed = nrep.get('mixed_hdr_sdr', False); sdr_white = nrep.get('sdr_white_nits') or 203.0
        scale_sdr = sdr_white / 10000.0 if mixed else 1.0
        ref_eval_code = codes_from_linear(ref_lin, ref_tc, mixed, scale_sdr)
        cap_eval_code = codes_from_linear(cap_lin, ref_tc, mixed, scale_sdr)
        ref_l = np.clip(luma_from_rgb_code(ref_eval_code), 0.0, 1.0)
        cap_l = np.clip(luma_from_rgb_code(cap_eval_code), 0.0, 1.0)
        dm = cd.detail_metrics(cap_l, ref_l, data_range=1.0)
        cm = cd.color_metrics(np.clip(cap_eval_code, 0.0, 1.0), np.clip(ref_eval_code, 0.0, 1.0))
        detail_list.append(dm); color_list.append(cm)
        frames_meta.append({'ref_t': round(tr, 3), 'cap_t': round(tc, 3), 'psnr_db': dm['psnr_db'], 'ssim': dm['ssim'], 'color_luma_bias_codes': cm['luma_bias_codes']})
        if i == 0:
            res['normalization_report'] = nrep
    def agg(dicts, keys_skip=('lpips',)):
        out = {}
        if not dicts: return out
        for k, v in dicts[0].items():
            if k in keys_skip: continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals = [d[k] for d in dicts if isinstance(d.get(k), (int, float))]
                out[k] = float(np.mean(vals)) if vals else None
            elif k.endswith('_status') or k == 'deltaE_ITP' or k == 'lpips':
                out[k] = v
            else:
                out[k] = v
        return out
    res['detail'] = {'status': 'EVALUATED' if detail_list else 'NOT_EVALUATED (no frames)', 'frames': len(detail_list),
                     'mean': agg(detail_list), 'lpips': cd.lpips_status(), 'per_frame': frames_meta}
    res['colour'] = {'status': 'EVALUATED' if color_list else 'NOT_EVALUATED (no frames)', 'frames': len(color_list), 'mean': agg(color_list)}
    # ---- temporal segment (contiguous frames at temporal_fps, lower resolution for memory) ----
    if temporal_frames and int(temporal_frames) >= 2:
        t_mid = t_ref_lo + (t_ref_hi - t_ref_lo) * 0.5
        # choose start so segment lies in overlap
        seg_len = temporal_frames / float(temporal_fps)
        t_start = max(t_ref_lo, min(t_ref_hi - seg_len, t_mid - seg_len * 0.5))
        if t_start < t_ref_lo: t_start = t_ref_lo
        c_start = cap_time_for_ref(t_start)
        tw, th = (min(int(grid[0]), 960), int(round(min(int(grid[0]), 960) * grid[1] / grid[0]))) if int(grid[0]) > 960 else tuple(grid)
        tw -= tw % 2; th -= th % 2
        try:
            ref_seq = decode_sequence_rgb(ref_path, t_start, seg_len + 0.5, temporal_fps, (tw, th), crop_ref, max_frames=temporal_frames)
            cap_seq = decode_sequence_rgb(cap_path, c_start, seg_len + 0.5, temporal_fps, (tw, th), crop_cap, max_frames=temporal_frames)
            m = min(len(ref_seq), len(cap_seq), int(temporal_frames))
            ref_lums = []; cap_lums = []
            for j in range(m):
                rl, cl, nrep = cn.normalize_pair(ref_seq[j], cap_seq[j], rmeta, cmeta)
                mixed = nrep.get('mixed_hdr_sdr', False); sdr_white = nrep.get('sdr_white_nits') or 203.0
                scale_sdr = sdr_white / 10000.0 if mixed else 1.0
                rc = codes_from_linear(rl, ref_tc, mixed, scale_sdr); cc = codes_from_linear(cl, ref_tc, mixed, scale_sdr)
                ref_lums.append(np.clip(luma_from_rgb_code(rc), 0.0, 1.0)); cap_lums.append(np.clip(luma_from_rgb_code(cc), 0.0, 1.0))
            res['temporal'] = {'status': 'EVALUATED', 'start_ref_s': round(t_start, 3), 'start_cap_s': round(c_start, 3), 'fps': temporal_fps, 'size': [tw, th],
                               'metrics': ct.temporal_metrics(cap_lums, ref_lums, return_per_frame=True)}
        except Exception as e:
            res['temporal'] = {'status': 'NOT_EVALUATED', 'error': str(e)}
    else:
        res['temporal'] = {'status': 'SKIPPED'}
    return res


def run_synthetic_validation(out_path):
    """Synthetic tool validation ONLY: proves the evaluator works; never a real quality gain claim."""
    tmp = Path(tempfile.mkdtemp(prefix='iq007_syn_'))
    try:
        W, H, FPS, N = 256, 144, 30, 180
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        def make_frame(i):
            t = i / FPS
            bg = np.stack([0.18 + 0.25 * xx / W, 0.22 + 0.20 * yy / H, 0.30 + 0.15 * (1 - xx / W)], axis=-1)
            # moving textured circle + checker patch
            cx = 60 + 140 * (0.5 + 0.5 * math.sin(2 * math.pi * 0.45 * t))
            cy = 70 + 20 * math.sin(2 * math.pi * 0.7 * t)
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            disk = (r2 < 32 ** 2).astype(np.float32)
            pat = 0.5 + 0.5 * np.sin(xx * 0.55 + yy * 0.35 + t * 6.0)
            img = bg.copy()
            for c in range(3):
                img[..., c] = img[..., c] * (1 - disk) + disk * (0.25 + 0.65 * pat)
            # static small bright marker + moving bright dot
            img[10:18, 10:18, :] = 0.95
            return np.clip(img * 255.0, 0, 255).astype(np.uint8)
        frames = [make_frame(i) for i in range(N)]
        def enc(frames_list, path):
            p = subprocess.Popen([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                                  '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '10', '-pix_fmt', 'yuv420p',
                                  '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', str(path)],
                                 stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            for fr in frames_list:
                p.stdin.write(fr.tobytes())
            p.stdin.close(); err = p.stderr.read(); rc = p.wait()
            if rc != 0: raise RuntimeError(err.decode('utf-8', 'replace')[-500:])
        ref = tmp / 'syn_ref.mp4'; cap = tmp / 'syn_cap.mp4'
        enc(frames, ref)
        # cap starts 0.4 s later (frame 12); degraded: 3x3 blur, mild red/brightness bias, noise
        def degrade(fr):
            a = fr.astype(np.float32) / 255.0
            p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode='edge')
            blur = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0
            rng = np.random.default_rng(100 + 0)
            b = blur.copy(); b[..., 0] = b[..., 0] * 1.05 + 0.02; b[..., 1] *= 0.99; b[..., 2] *= 0.98
            b = b + rng.normal(0, 0.006, b.shape).astype(np.float32)
            return np.clip(b * 255.0, 0, 255).astype(np.uint8)
        cap_frames = [degrade(frames[i]) for i in range(12, N)]
        enc(cap_frames, cap)
        # 1) unit checks
        unit = {}
        unit['color_roundtrip'] = {}
        for tr in ('smpte2084', 'bt709', 'iec61966-2-1'):
            x = np.array([0.0, 0.01, 0.1, 0.5, 0.75, 1.0])
            err = float(np.abs(cn.from_linear(cn.to_linear(x, tr), tr) - x).max())
            unit['color_roundtrip'][tr] = {'max_abs_err': err, 'pass': bool(err < 1e-5), 'tolerance': 1e-5}
        rng = np.random.default_rng(7)
        a = rng.random((96, 96)).astype(np.float32); b = np.clip(a + rng.normal(0, 0.02, a.shape), 0, 1).astype(np.float32)
        unit['metric_sanity'] = {'ssim_identical': cd.ssim(a, a), 'ssim_noisy': cd.ssim(b, a), 'psnr_identical': cd.psnr(a, a), 'psnr_noisy': cd.psnr(b, a),
                                 'psnr_identical_is_inf': bool(math.isinf(cd.psnr(a, a))), 'pass': bool(abs(cd.ssim(a, a) - 1.0) < 1e-9 and cd.ssim(b, a) < 1.0 and math.isinf(cd.psnr(a, a)))}
        unit['lpips_rule'] = cd.lpips_status(); unit['lpips_rule']['pass'] = bool(unit['lpips_rule']['lpips'] is None and unit['lpips_rule']['status'] == 'NOT_MEASURED')
        # 2) full evaluation on synthetic pair (small grid for speed)
        ev = evaluate_pair(ref, cap, grid=(320, 180), max_frames=4, temporal_frames=6, temporal_fps=10, origin='pc_proxy', production_approval=False, do_dups=True)
        st = ev.get('alignment', {}).get('stats', {})
        dm = ev.get('detail', {}).get('mean', {})
        cm = ev.get('colour', {}).get('mean', {})
        tm = ev.get('temporal', {}).get('metrics', {})
        rf = ev.get('release_flags', {})
        checks = {
            'status_is_HDR_UNVERIFIED_for_SDR_synthetic': ev.get('status') == 'HDR_UNVERIFIED',
            'color_domain_is_SDR_BOTH': ev.get('color_domain') == 'SDR_BOTH',
            'sdr_proxy_sr_evaluation_allowed_true_for_valid_SDR_pair': rf.get('sdr_proxy_sr_evaluation_allowed') is True,
            'hdr_proxy_allowed_false_for_SDR': rf.get('hdr_proxy_sr_evaluation_allowed') is False,
            'hdr_quality_allowed_false_for_SDR': rf.get('hdr_quality_evaluation_allowed') is False,
            'ipad_pipeline_allowed_false_for_pc_proxy': rf.get('ipad_pipeline_evaluation_allowed') is False,
            'production_not_approved': rf.get('production_training_approved') is False,
            'offset_detected_near_0_4s': bool(st.get('offset_start_s') is not None and abs(float(st.get('offset_start_s')) - 0.4) < 0.12),
            'mean_corr_high': bool(st.get('mean_corr') is not None and st.get('mean_corr') > 0.85),
            'psnr_finite_positive': bool(isinstance(dm.get('psnr_db'), (int, float)) and 10.0 < dm.get('psnr_db') < 80.0),
            'ssim_between_0_and_1': bool(isinstance(dm.get('ssim'), (int, float)) and 0.0 < dm.get('ssim') < 1.0),
            'red_bias_positive_detected': bool(isinstance(cm.get('rgb_mean_bias_R_codes'), (int, float)) and cm.get('rgb_mean_bias_R_codes') > 0.0),
            'lpips_not_measured_not_faked': bool(ev.get('detail', {}).get('lpips', {}).get('lpips', 'x') is None and ev.get('detail', {}).get('lpips', {}).get('status') == 'NOT_MEASURED'),
            'temporal_evaluated_frames': bool(ev.get('temporal', {}).get('status') == 'EVALUATED' and ev.get('temporal', {}).get('metrics', {}).get('frames_analyzed', 0) >= 2),
        }
        all_unit = all(v.get('pass') for v in unit['color_roundtrip'].values()) and unit['metric_sanity']['pass'] and unit['lpips_rule']['pass']
        out = {'audit': 'IQ-AUDIT-007', 'purpose': 'synthetic tool validation ONLY — proves evaluator mechanics; NOT a real quality-gain claim',
               'synthetic_pair': {'ref': str(ref), 'cap': str(cap), 'grid': [320, 180], 'cap_offset_s': 0.4, 'cap_degradation': '3x3 blur + noise sigma 0.006 + R*1.05+0.02/G*0.99/B*0.98', 'note': 'SDR BT.709 synthetic clips; temporary files removed after run'},
               'unit_checks': unit, 'unit_checks_all_pass': bool(all_unit), 'evaluation_checks': checks, 'evaluation_checks_all_pass': bool(all(c in (True,) for c in checks.values())),
               'observed': {'status': ev.get('status'), 'alignment_stats': {k: st.get(k) for k in ('offset_start_s', 'offset_end_s', 'drift_ppm', 'mean_corr', 'overlap_fraction_of_ref')},
                            'detail_mean': {k: dm.get(k) for k in ('psnr_db', 'ssim', 'hf_err_rel_ref', 'grad_energy_ratio', 'edge_sharpness_ratio_top10pct', 'halo_p95')},
                            'colour_mean': {k: cm.get(k) for k in ('rgb_mean_bias_R_codes', 'rgb_mean_bias_G_codes', 'rgb_mean_bias_B_codes', 'luma_bias_codes', 'cb_bias_codes', 'cr_bias_codes')},
                            'temporal': {k: tm.get(k) for k in ('frames_analyzed', 'flicker_error_mean_codes', 'flicker_rel_motion', 'static_ghosting_mean_codes', 'temporal_delta_corr_mean')},
                            'lpips': ev.get('detail', {}).get('lpips'), 'color_domain': ev.get('color_domain'), 'release_flags': rf}}
        out['all_pass'] = bool(all_unit and out['evaluation_checks_all_pass'])
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=1, default=str))
        print('SYNTHETIC_VALIDATION', 'all_pass=', out['all_pass'], json.dumps(out['evaluation_checks']))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref'); ap.add_argument('--cap'); ap.add_argument('--out')
    ap.add_argument('--origin', default='pc_proxy', choices=['pc_proxy', 'ipad_pre_metalfx', 'ipad_original'])
    ap.add_argument('--grid', default='2732x1537')
    ap.add_argument('--max-frames', type=int, default=6)
    ap.add_argument('--temporal-frames', type=int, default=8)
    ap.add_argument('--temporal-fps', type=int, default=10)
    ap.add_argument('--production-approval', action='store_true')
    ap.add_argument('--synthetic-validation', default=None, help='run synthetic tool validation and write JSON to this path (no --ref/--cap needed)')
    a = ap.parse_args()
    if a.synthetic_validation:
        out = run_synthetic_validation(a.synthetic_validation)
        sys.exit(0 if out.get('all_pass') else 2)
    if not (a.ref and a.cap and a.out):
        ap.error('--ref, --cap and --out are required unless --synthetic-validation is used')
    gw, gh = [int(x) for x in a.grid.lower().split('x')]
    res = evaluate_pair(a.ref, a.cap, grid=(gw, gh), max_frames=a.max_frames, temporal_frames=a.temporal_frames,
                        temporal_fps=a.temporal_fps, origin=a.origin, production_approval=a.production_approval)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print('EVALUATE_PAIR_DONE', res.get('status'), res.get('color_domain'), json.dumps(res.get('release_flags', {}))[:400])


if __name__ == '__main__':
    main()
