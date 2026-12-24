import subprocess, numpy as np, json, os, hashlib, time, sys
# Extrahiert 60-Frame-Kombi (5 Fenster x 12 Frames) aus 4k_ref-Video; Reihenfolge: fuer k=0..11, fuer w=0..4: windows[w]+k
PLAN = json.load(open('/mnt/e/pxplay/work/live23_plan.json'))
REF = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_%s.mp4'
OUTDIR = '/mnt/d/a64data/tmp_regen/a6423'; os.makedirs(OUTDIR, exist_ok=True)
AUD = '/mnt/e/pxplay/work/out/a64'
W, H = 3840, 2160; FB = W * H * 6
only = sys.argv[1:] if len(sys.argv) > 1 else None
for g in PLAN:
    if only and g['name'] not in only: continue
    name = g['name']; wins = g['windows']; fps = float(g['fps'])
    combo = [wins[w] + k for k in range(12) for w in range(5)]
    assert len(set(combo)) == 60 and all(0 <= x for x in combo), combo
    sorted_fr = sorted(combo)
    sorted_path = '%s/%s_sorted.rgb' % (OUTDIR, name); combo_path = '%s/%s_combo.rgb' % (OUTDIR, name)
    sel = '+'.join('eq(n\\,%d)' % f for f in sorted_fr)
    vf = "select='%s',scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le" % sel
    t0 = time.time()
    if not (os.path.exists(combo_path) and os.path.getsize(combo_path) == 60 * FB):
        r = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', REF % name, '-vf', vf, '-vsync', '0', '-frames:v', '60', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', sorted_path], capture_output=True, timeout=1200)
        assert r.returncode == 0 and os.path.getsize(sorted_path) == 60 * FB, (name, r.stderr[-300:], os.path.getsize(sorted_path) if os.path.exists(sorted_path) else -1)
        pos = {f: i for i, f in enumerate(sorted_fr)}
        with open(sorted_path, 'rb') as fs, open(combo_path, 'wb') as fc:
            for f in combo:
                fs.seek(pos[f] * FB); b = fs.read(FB); assert len(b) == FB; fc.write(b)
        os.remove(sorted_path)
    assert os.path.getsize(combo_path) == 60 * FB
    # audit stats (per window / overall) streaming
    h = hashlib.sha256(); per_frame_mean = []; mn = 1.0; mx = 0.0; f0 = 0.0; f1 = 0.0; prev = None; diffs = []
    with open(combo_path, 'rb') as f:
        for i in range(60):
            b = f.read(FB); h.update(b)
            a = np.frombuffer(b, dtype='<u2').reshape(H, W, 3).astype(np.float32) / 65535.0
            m = float(a.mean()); per_frame_mean.append(round(m, 5)); mn = min(mn, float(a.min())); mx = max(mx, float(a.max()))
            f0 = max(f0, float((a <= 1e-6).mean())); f1 = max(f1, float((a >= 0.99999).mean()))
            y = (0.2627 * a[..., 0] + 0.6780 * a[..., 1] + 0.0593 * a[..., 2]).reshape(540, 4, 960, 4).mean(axis=(1, 3))
            if prev is not None: diffs.append(round(float(np.abs(y - prev).mean()), 5))
            prev = y
    audit = {'source': 'live_hdr_' + name, 'group_id': 'live_hdr_' + name, 'combo': 'A64.23 60-frame combo = 5 windows x 12, order interleaved (k outer 0..11, window slot inner 0..4)',
             'windows': wins, 'fps': fps, 'frame_order_source_frames': combo, 'frame_stats': {'frames': 60, 'min': mn, 'max': mx, 'mean': float(np.mean(per_frame_mean)), 'frac0_max': f0, 'frac1_max': f1, 'per_frame_mean': per_frame_mean, 'combo_luma_diffs_first': diffs[:10], 'combo_luma_diff_min': min(diffs)},
             'output': combo_path, 'output_bytes': 60 * FB, 'output_sha256': h.hexdigest(), 'duration_s': round(time.time() - t0, 1)}
    open('%s/live23_%s_color_audit.json' % (AUD, name), 'w').write(json.dumps(audit, indent=1))
    print('COMBO', name, 'windows', wins, 'mean', round(audit['frame_stats']['mean'], 4), 'min/max', round(mn, 4), round(mx, 4), 'min_combo_diff', audit['frame_stats']['combo_luma_diff_min'], 'sha', audit['output_sha256'][:16], 'dur', audit['duration_s'], flush=True)
print('LIVE_COMBOS_DONE')
