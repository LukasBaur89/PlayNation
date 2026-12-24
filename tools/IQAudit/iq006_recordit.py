import json, math, subprocess, time
from pathlib import Path
import numpy as np

D = Path(r'F:\a64data\iq005_input\screen_recordings')
OUT = Path(r'F:\a64data\iq006\out'); OUT.mkdir(parents=True, exist_ok=True)
FF = 'ffmpeg'; FP = 'ffprobe'
CLIPS = {
    'scene1_night': 'scene1_night_recordit.mp4',
    'scene2_day_waterfront': 'scene2_day_waterfront_recordit.mp4',
    'scene3_city_street': 'scene3_city_street_recordit.mp4',
}
ACTIVE = {'crop': '1280:720:0:120', 'width': 1280, 'height': 720}

def run_bytes(cmd, timeout=180):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[-800:])
    return r.stdout

def probe(path):
    j = json.loads(run_bytes([FP, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', str(path)]).decode('utf-8', 'replace'))
    v = [s for s in j['streams'] if s.get('codec_type') == 'video'][0]
    audio = [s for s in j['streams'] if s.get('codec_type') == 'audio']
    return {'format': {'format_name': j['format'].get('format_name'), 'duration_s': float(j['format'].get('duration', 0)), 'size_bytes': int(j['format'].get('size', 0)), 'bitrate_kbps': round(float(j['format'].get('bit_rate', 0)) / 1000.0, 1)},
            'video': {k: v.get(k) for k in ('codec_name', 'profile', 'pix_fmt', 'width', 'height', 'r_frame_rate', 'avg_frame_rate', 'nb_frames', 'color_primaries', 'color_transfer', 'color_space', 'color_range')},
            'audio_streams': len(audio)}

def phase_shift(a, b):
    # returns (dy, dx) integer shift to move a onto b, in thumbnail pixels
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    A = np.fft.rfft2((a - a.mean()) * win); B = np.fft.rfft2((b - b.mean()) * win)
    R = B * np.conj(A); R /= np.maximum(np.abs(R), 1e-6)
    c = np.fft.irfft2(R, s=(h, w))
    idx = np.unravel_index(np.argmax(c), c.shape)
    dy = idx[0] if idx[0] <= h // 2 else idx[0] - h
    dx = idx[1] if idx[1] <= w // 2 else idx[1] - w
    return int(dy), int(dx), float(c[idx])

def shift_img(a, dy, dx):
    h, w = a.shape
    out = np.empty_like(a)
    ys = np.clip(np.arange(h) - dy, 0, h - 1); xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return a[np.ix_(ys, xs)]

def blockiness(gray):
    # gray uint8 720x1280
    f = gray.astype(np.float32)
    dx = np.abs(np.diff(f, axis=1)); dy = np.abs(np.diff(f, axis=0))
    bx = dx[:, 7::8].mean(); nx = np.delete(dx, np.s_[7::8], axis=1).mean()
    by = dy[7::8, :].mean(); ny = np.delete(dy, np.s_[7::8], axis=0).mean()
    # high-frequency / noise proxy in flat regions
    lap = np.abs(4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:])
    gx = np.abs(f[1:-1, 2:] - f[1:-1, :-2]); gy = np.abs(f[2:, 1:-1] - f[:-2, 1:-1])
    gm = gx + gy
    flat = gm < 3.0
    return {'block_edge_ratio_x': float(bx / max(nx, 1e-6)), 'block_edge_ratio_y': float(by / max(ny, 1e-6)),
            'block_edge_ratio_mean': float(0.5 * (bx / max(nx, 1e-6) + by / max(ny, 1e-6))),
            'laplacian_mean_flat_codes': float(lap[flat].mean()) if flat.any() else None, 'flat_fraction': float(flat.mean()),
            'mean_abs_gradient': float(gm.mean() / 2.0)}

res = {'audit': 'IQ-AUDIT-006', 'measurement_class': 'display_capture_domain (SDR 8-bit BT.709 screen recordings of the iPad display; NOT HDR signal, NOT ground truth, brightness/gamma are display-capture artifacts)',
       'active_content_box_in_1280x960': {'x': 0, 'y': 120, 'w': 1280, 'h': 720, 'letterbox_px_top': 120, 'letterbox_px_bottom': 120},
       'clips': {}}
probe_extra = json.loads(Path(r'F:\a64data\iq005_recordit\probe.json').read_text())['files'] if Path(r'F:\a64data\iq005_recordit\probe.json').exists() else {}

for scene, fn in CLIPS.items():
    t0 = time.time()
    p = D / fn
    out = {'file': fn, 'probe': probe(p)}
    # ---- motion at 10 fps on active content, 160x90 gray ----
    raw = run_bytes([FF, '-v', 'error', '-i', str(p), '-vf', 'fps=10,crop=%s,scale=160:90:flags=area,format=gray' % ACTIVE['crop'], '-vsync', '0', '-f', 'rawvideo', '-'])
    tw, th = 160, 90
    n = len(raw) // (tw * th)
    a = np.frombuffer(raw[:n * tw * th], dtype=np.uint8).reshape(n, th, tw).astype(np.float32)
    fps_an = 10.0
    diffs = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))  # between frame i and i+1
    # phase correlation per pair
    dxs = np.zeros(n - 1); dys = np.zeros(n - 1); peaks = np.zeros(n - 1); objs = np.zeros(n - 1)
    for i in range(1, n):
        dy, dx, pk = phase_shift(a[i - 1], a[i])
        # remove unreliable tiny peaks: still record shift regardless
        dxs[i - 1] = dx; dys[i - 1] = dy; peaks[i - 1] = pk
        sh = shift_img(a[i - 1], dy, dx)
        objs[i - 1] = np.abs(a[i] - sh)[8:-8, 8:-8].mean()
    cam_mag_thumb = np.sqrt(dxs ** 2 + dys ** 2)
    scale_to_720 = 720.0 / th  # thumbnail pixel -> 720p px (8x)
    cam_mag_720 = cam_mag_thumb * scale_to_720
    # texture (gradient) per sampled frame
    tex = np.abs(np.diff(a, axis=2)).mean(axis=(1, 2)) * 0.5 + np.abs(np.diff(a, axis=1)).mean(axis=(1, 2)) * 0.5
    # cuts: big frame-diff spikes relative to local context
    cut_idx = []
    for i in range(len(diffs)):
        lo = max(0, i - 4); hi = min(len(diffs), i + 5)
        med = float(np.median(diffs[lo:hi]))
        if diffs[i] > max(18.0, 4.0 * med + 6.0):
            cut_idx.append(i + 1)
    # per-second aggregation
    sec_d = [float(diffs[int(s * fps_an):int((s + 1) * fps_an)].mean()) for s in range(int(len(diffs) / fps_an))]
    sec_cam = [float(cam_mag_720[int(s * fps_an):int((s + 1) * fps_an)].mean()) for s in range(int(len(cam_mag_720) / fps_an))]
    sec_obj = [float(objs[int(s * fps_an):int((s + 1) * fps_an)].mean()) for s in range(int(len(objs) / fps_an))]
    sec_tex = [float(tex[int(s * fps_an):int((s + 1) * fps_an)].mean()) for s in range(int(len(tex) / fps_an))]
    # candidate windows: 10 s windows (step 2 s) compatible with future 20-30 s captures; score texture + moderate motion, no cuts
    dur_s = n / fps_an
    win_s = 10.0; step_s = 2.0
    cands = []
    t = 0.0
    while t + win_s <= dur_s - 0.5:
        s0, s1 = int(t), int(t + win_s)
        cm = float(np.mean(sec_cam[s0:s1])); om = float(np.mean(sec_obj[s0:s1])); tx = float(np.mean(sec_tex[s0:s1])); df = float(np.mean(sec_d[s0:s1]))
        cuts_in = sum(1 for c in cut_idx if s0 * fps_an <= c < s1 * fps_an)
        # motion quality: prefer real camera movement 0.5..8 px/frame(720p), moderate object residual, high texture, no cuts
        mod = 1.0 if (0.5 <= cm <= 8.0 and om <= 6.0 and cuts_in == 0) else 0.3
        score = float(tx * mod * (1.0 + min(cm, 6.0) / 6.0) * (1.0 if om <= 4.0 else max(0.3, 1.0 - (om - 4.0) / 8.0)))
        cands.append({'start_s': t, 'end_s': t + win_s, 'score': score, 'mean_diff': df, 'mean_camera_shift_720p_px_per_0_1s': cm, 'mean_object_residual': om, 'mean_texture': tx, 'cuts_inside': cuts_in})
        t += step_s
    cands_sorted = sorted(cands, key=lambda x: -x['score'])[:5]
    # ---- compression artifact metrics on native active frames ----
    art_times = [float(x) for x in np.linspace(1.0, max(1.0, dur_s - 1.5), 8)]
    bm = []
    for tt in art_times:
        try:
            g = run_bytes([FF, '-v', 'error', '-ss', f'{tt:.2f}', '-i', str(p), '-frames:v', '1', '-vf', 'crop=%s,format=gray' % ACTIVE['crop'], '-f', 'rawvideo', '-'], timeout=60)
            if len(g) == 1280 * 720:
                bm.append(blockiness(np.frombuffer(g, dtype=np.uint8).reshape(720, 1280)))
        except Exception as e:
            bm.append({'error': str(e)})
    bm_ok = [b for b in bm if 'block_edge_ratio_mean' in b]
    def agg(key):
        v = [b[key] for b in bm_ok if b.get(key) is not None]
        return float(np.mean(v)) if v else None
    # native probe duplicates if available
    pe = None
    for k, v in probe_extra.items():
        if k.endswith(fn):
            pe = v
    dup = {k: (pe.get('duplicates', {}).get(k) if pe else None) for k in ('duplicate_fraction', 'unique_fps', 'frames_decoded', 'duplicate_frames')}
    pk = pe.get('packets', {}) if pe else {}
    out.update({
        'duration_s': round(dur_s, 3), 'analysis_frames_10fps': int(n),
        'motion': {'frame_diff_mean_0_255': float(diffs.mean()), 'frame_diff_p95': float(np.percentile(diffs, 95)), 'frame_diff_max': float(diffs.max()),
                   'camera_shift_720p_px_per_frame_mean': float(cam_mag_720.mean()), 'camera_shift_p50_p90_p95_max': [float(np.percentile(cam_mag_720, q)) for q in (50, 90, 95)] + [float(cam_mag_720.max())],
                   'camera_shift_direction_mean_dx_dy_720p': [float(dxs.mean() * scale_to_720), float(dys.mean() * scale_to_720)],
                   'camera_moving_fraction_gt_0_5px': float((cam_mag_720 > 0.5).mean()),
                   'object_residual_diff_mean': float(objs.mean()), 'object_residual_p95': float(np.percentile(objs, 95)),
                   'object_moving_fraction_gt_4': float((objs > 4.0).mean()),
                   'candidate_cuts_s': [round((ci) / fps_an, 2) for ci in cut_idx[:30]], 'n_candidate_cuts': len(cut_idx),
                   'frame_diff_per_second': [round(x, 3) for x in sec_d],
                   'camera_shift_720p_px_per_sec': [round(x, 3) for x in sec_cam],
                   'object_residual_per_second': [round(x, 3) for x in sec_obj],
                   'texture_per_second': [round(x, 3) for x in sec_tex]},
        'suitable_sections_for_future_capture': cands_sorted,
        'duplicates_native_from_probe': dup, 'native_gop_keyframes': pk.get('keyframes'), 'native_packet_kbps': pe.get('bitrate', {}).get('packet_kbps') if pe else None,
        'compression_artifact_profile_native_1280x720': {'sampled_times_s': [round(x, 2) for x in art_times],
                                                         'block_edge_ratio_mean_of_samples': agg('block_edge_ratio_mean'),
                                                         'block_edge_ratio_x_y': [agg('block_edge_ratio_x'), agg('block_edge_ratio_y')],
                                                         'laplacian_flat_codes_mean_of_samples': agg('laplacian_mean_flat_codes'),
                                                         'flat_fraction_mean': agg('flat_fraction'), 'gradient_mean_codes': agg('mean_abs_gradient'),
                                                         'per_sample': bm,
                                                         'interpretation': 'block_edge_ratio > 1 indicates 8x8 block-boundary energy excess; flat-region Laplacian is ringing/noise proxy; compare across clips only (SDR screen recording)'},
        'elapsed_s': round(time.time() - t0, 1),
    })
    res['clips'][scene] = out
    print('REC', scene, 'dur', out['duration_s'], 'diff', round(out['motion']['frame_diff_mean_0_255'], 2), 'cam720', round(out['motion']['camera_shift_720p_px_per_frame_mean'], 2),
          'obj', round(out['motion']['object_residual_diff_mean'], 2), 'cuts', out['motion']['n_candidate_cuts'], 'block', round(out['compression_artifact_profile_native_1280x720']['block_edge_ratio_mean_of_samples'] or 0, 3),
          'best', [(c['start_s'], round(c['score'], 1)) for c in cands_sorted[:3]], 'elapsed', out['elapsed_s'], flush=True)

(OUT / 'recordit_motion_screening.json').write_text(json.dumps(res, indent=1))
print('RECORDIT_SCREENING_DONE', flush=True)
