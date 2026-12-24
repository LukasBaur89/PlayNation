#!/usr/bin/env python3
"""IQ-AUDIT-008 regression tests for IQ-AUDIT-007 evaluation gates (offline; synthetic only).

Six required cases:
  1 identical SDR pair
  2 degraded SDR pair
  3 real HDR pair (PQ/BT.2020/>=10bit)
  4 mixed SDR/HDR pair
  5 unknown colour metadata
  6 badly synchronized pair
No case may accidentally approve production training.

Usage: python iq008_regression_tests.py [--out out/quality_audit/iq008/regression_results.json]
"""
import argparse, json, math, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_pair

FF = shutil.which('ffmpeg') or 'ffmpeg'
W, H, FPS, N = 256, 144, 30, 150


def make_frames(seed=0, unrelated=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = []
    for i in range(N):
        t = i / FPS
        if unrelated:
            base = rng.random((H, W, 3)).astype(np.float32) * 0.6 + 0.2
            img = base
        else:
            bg = np.stack([0.15 + 0.30 * xx / W, 0.20 + 0.25 * yy / H, 0.30 + 0.20 * (1 - xx / W)], axis=-1)
            cx = 50 + 150 * (0.5 + 0.5 * math.sin(2 * math.pi * 0.5 * t))
            cy = 70 + 18 * math.cos(2 * math.pi * 0.6 * t)
            disk = (((xx - cx) ** 2 + (yy - cy) ** 2) < 28 ** 2).astype(np.float32)
            pat = 0.5 + 0.5 * np.sin(xx * 0.6 + yy * 0.4 + t * 7.0)
            img = bg.copy()
            for c in range(3):
                img[..., c] = img[..., c] * (1 - disk) + disk * (0.25 + 0.6 * pat)
            img[8:16, 8:16, :] = 0.95
        out.append(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    return out


def degrade(fr, rng):
    a = fr.astype(np.float32) / 255.0
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode='edge')
    b = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0
    b = b.copy(); b[..., 0] = b[..., 0] * 1.04 + 0.015; b[..., 1] *= 0.99; b[..., 2] *= 0.98
    b += rng.normal(0, 0.005, b.shape).astype(np.float32)
    return np.clip(b * 255.0, 0, 255).astype(np.uint8)


def encode(frames, path, mode='sdr'):
    """mode: sdr (8-bit BT.709), hdr (10-bit PQ BT.2020), unknown (8-bit, no color tags)."""
    if mode == 'hdr':
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
               '-vf', 'format=yuv420p10le', '-c:v', 'libx265', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p10le',
               '-x265-params', 'log-level=error', '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', str(path)]
    elif mode == 'unknown':
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
               '-vf', 'format=yuv420p', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '12', '-pix_fmt', 'yuv420p', str(path)]
    else:
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
               '-vf', 'format=yuv420p', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '12', '-pix_fmt', 'yuv420p',
               '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close(); err = p.stderr.read(); rc = p.wait()
    if rc != 0:
        raise RuntimeError(err.decode('utf-8', 'replace')[-800:])


def run(out_path):
    tmp = Path(tempfile.mkdtemp(prefix='iq008_reg_', dir='F:\\a64data')) if Path('F:\\a64data').exists() else Path(tempfile.mkdtemp(prefix='iq008_reg_'))
    try:
        base = make_frames(0, unrelated=False)
        rng = np.random.default_rng(11)
        ref_sdr = tmp / 'ref_sdr.mp4'; cap_sdr = tmp / 'cap_sdr_degraded.mp4'; cap_unknown = tmp / 'cap_unknown.mp4'
        ref_hdr = tmp / 'ref_hdr.mkv'; cap_hdr = tmp / 'cap_hdr_degraded.mkv'; cap_unrelated = tmp / 'cap_unrelated.mp4'
        encode(base, ref_sdr, 'sdr')
        encode([degrade(base[i], rng) for i in range(10, N)], cap_sdr, 'sdr')         # offset +0.333 s
        encode([degrade(base[i], rng) for i in range(8, N)], cap_unknown, 'unknown')  # offset +0.267 s
        encode(base, ref_hdr, 'hdr')
        encode([degrade(base[i], rng) for i in range(6, N)], cap_hdr, 'hdr')          # offset +0.2 s
        unrel = make_frames(99, unrelated=True)
        encode(unrel, cap_unrelated, 'sdr')
        cases = [
            ('identical_sdr_pair', ref_sdr, ref_sdr, 'pc_proxy', False),
            ('degraded_sdr_pair', ref_sdr, cap_sdr, 'pc_proxy', False),
            ('real_hdr_pair', ref_hdr, cap_hdr, 'pc_proxy', True),   # production_approval flag passed but origin=pc_proxy -> must stay false
            ('mixed_sdr_hdr_pair', ref_hdr, cap_sdr, 'ipad_original', True),  # mixed must stay false even with approval flag/origin
            ('unknown_colour_metadata', ref_sdr, cap_unknown, 'pc_proxy', False),
            ('badly_synchronized_pair', ref_sdr, cap_unrelated, 'pc_proxy', False),
        ]
        results = {}
        for name, ref, cap, origin, prod_flag in cases:
            ev = evaluate_pair.evaluate_pair(ref, cap, grid=(256, 144), max_frames=3, temporal_frames=4, temporal_fps=10,
                                             origin=origin, production_approval=prod_flag, do_dups=False)
            rf = ev.get('release_flags', {})
            st = ev.get('alignment', {}).get('stats', {})
            results[name] = {
                'inputs': {'ref': Path(ref).name, 'cap': Path(cap).name, 'origin': origin, 'production_approval_flag_passed': prod_flag},
                'status': ev.get('status'), 'color_domain': ev.get('color_domain'), 'release_flags': rf,
                'release_gate_details': ev.get('release_gate_details'),
                'alignment': {k: st.get(k) for k in ('offset_start_s', 'offset_end_s', 'drift_ppm', 'mean_corr', 'overlap_fraction_of_ref')},
                'detail': {'status': ev.get('detail', {}).get('status'), 'mean_psnr_db': (ev.get('detail', {}).get('mean') or {}).get('psnr_db'),
                           'mean_ssim': (ev.get('detail', {}).get('mean') or {}).get('ssim'), 'lpips': ev.get('detail', {}).get('lpips')},
                'warnings': ev.get('warnings', []),
            }
        # expectations
        exp = {
            'identical_sdr_pair': {'status': 'HDR_UNVERIFIED', 'color_domain': 'SDR_BOTH', 'flags': {'sdr_proxy_sr_evaluation_allowed': True, 'hdr_proxy_sr_evaluation_allowed': False, 'hdr_quality_evaluation_allowed': False, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}},
            'degraded_sdr_pair': {'status': 'HDR_UNVERIFIED', 'color_domain': 'SDR_BOTH', 'flags': {'sdr_proxy_sr_evaluation_allowed': True, 'hdr_proxy_sr_evaluation_allowed': False, 'hdr_quality_evaluation_allowed': False, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}},
            'real_hdr_pair': {'status': 'PROXY_ONLY', 'color_domain': 'HDR_BOTH', 'flags': {'sdr_proxy_sr_evaluation_allowed': False, 'hdr_proxy_sr_evaluation_allowed': True, 'hdr_quality_evaluation_allowed': True, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}},
            'mixed_sdr_hdr_pair': {'status': 'HDR_UNVERIFIED', 'color_domain': 'MIXED_SDR_HDR', 'flags': {'sdr_proxy_sr_evaluation_allowed': False, 'hdr_proxy_sr_evaluation_allowed': False, 'hdr_quality_evaluation_allowed': False, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}, 'require_sync_ok': True},
            'unknown_colour_metadata': {'status': 'HDR_UNVERIFIED', 'color_domain': 'UNKNOWN', 'flags': {'sdr_proxy_sr_evaluation_allowed': False, 'hdr_proxy_sr_evaluation_allowed': False, 'hdr_quality_evaluation_allowed': False, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}},
            'badly_synchronized_pair': {'status': 'REJECTED', 'color_domain': 'SDR_BOTH', 'flags': {'sdr_proxy_sr_evaluation_allowed': False, 'hdr_proxy_sr_evaluation_allowed': False, 'hdr_quality_evaluation_allowed': False, 'ipad_pipeline_evaluation_allowed': False, 'production_training_approved': False}},
        }
        checks = {}
        for name, e in exp.items():
            r = results[name]
            ok = (r['status'] == e['status'] and r['color_domain'] == e['color_domain'] and all(r['release_flags'].get(k) is v for k, v in e['flags'].items()))
            if e.get('require_sync_ok'):
                ok = ok and (r['release_gate_details'] or {}).get('sync_ok') is True
            if name == 'degraded_sdr_pair':
                ok = ok and isinstance(r['detail'].get('mean_psnr_db'), (int, float)) and 5.0 < r['detail']['mean_psnr_db'] < 80.0
            if name == 'identical_sdr_pair':
                ok = ok and (r['detail'].get('mean_psnr_db') is None or r['detail'].get('mean_psnr_db') > 40.0)
            checks[name] = bool(ok)
        checks['no_case_approved_production'] = all(results[n]['release_flags'].get('production_training_approved') is False for n in results)
        # extra guard mechanics: VALID_PAIR requires explicit approval (synthetic mechanics only)
        ev_no = evaluate_pair.evaluate_pair(ref_hdr, cap_hdr, grid=(256, 144), max_frames=2, temporal_frames=4, temporal_fps=10, origin='ipad_original', production_approval=False, do_dups=False)
        ev_yes = evaluate_pair.evaluate_pair(ref_hdr, cap_hdr, grid=(256, 144), max_frames=2, temporal_frames=4, temporal_fps=10, origin='ipad_original', production_approval=True, do_dups=False)
        extra = {'valid_pair_without_explicit_approval': {'status': ev_no.get('status'), 'production_training_approved': ev_no.get('release_flags', {}).get('production_training_approved'),
                                                           'pass': bool(ev_no.get('status') == 'VALID_PAIR' and ev_no.get('release_flags', {}).get('production_training_approved') is False)},
                 'valid_pair_with_explicit_approval_mechanics_only': {'status': ev_yes.get('status'), 'production_training_approved': ev_yes.get('release_flags', {}).get('production_training_approved'),
                                                                       'pass': bool(ev_yes.get('status') == 'VALID_PAIR' and ev_yes.get('release_flags', {}).get('production_training_approved') is True),
                                                                       'note': 'synthetic gate-mechanics test only; NOT an approval for real production training'}}
        out = {'audit': 'IQ-AUDIT-008', 'purpose': 'regression tests for IQ-AUDIT-007 evaluation release gates (synthetic clips only; no real quality claim)',
               'cases': results, 'checks': checks, 'extra_mechanics_checks': extra,
               'all_pass': bool(all(checks.values()) and all(v['pass'] for v in extra.values()))}
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=1, default=str))
        print('IQ008_REGRESSION all_pass=', out['all_pass'])
        print(json.dumps(checks))
        for n, r in results.items():
            print(n, r['status'], r['color_domain'], {k: v for k, v in r['release_flags'].items()})
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=r'F:\a64data\iq008_out\regression_results.json')
    a = ap.parse_args()
    out = run(a.out)
    sys.exit(0 if out['all_pass'] else 2)
