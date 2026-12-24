import subprocess, numpy as np, json, hashlib, sys, time, os
name = sys.argv[1]; start = int(sys.argv[2]); fps = sys.argv[3] if len(sys.argv) > 3 else '60'
SRC = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_%s.mp4' % name
OUTDIR = '/mnt/d/a64data/tmp_regen'; os.makedirs(OUTDIR, exist_ok=True)
OUT = '%s/live_%s.rgb' % (OUTDIR, name)
W, H = 3840, 2160
vf = "select='between(n\\,%d\\,%d)',scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le" % (start, start + 11)
t0 = time.time()
r = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', SRC, '-vf', vf, '-vsync', '0', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', OUT], capture_output=True, timeout=900)
if r.returncode != 0 or not os.path.exists(OUT) or os.path.getsize(OUT) != 12 * W * H * 6:
    print('EXTRACT FAIL', name, r.returncode, os.path.getsize(OUT) if os.path.exists(OUT) else -1, r.stderr[-300:]); sys.exit(1)
st = {'frames': 12, 'min': 1.0, 'max': 0.0, 'sum_mean': 0.0, 'frac0_max': 0.0, 'frac1_max': 0.0, 'per_frame_mean': [], 'luma_diffs': []}
h = hashlib.sha256(); prev = None; dshas = []
with open(OUT, 'rb') as f:
    for i in range(12):
        b = f.read(W * H * 6); h.update(b)
        a = np.frombuffer(b, dtype='<u2').reshape(H, W, 3).astype(np.float32) / 65535.0
        st['min'] = min(st['min'], float(a.min())); st['max'] = max(st['max'], float(a.max()))
        m = float(a.mean()); st['sum_mean'] += m; st['per_frame_mean'].append(round(m, 5))
        st['frac0_max'] = max(st['frac0_max'], float((a <= 1e-6).mean())); st['frac1_max'] = max(st['frac1_max'], float((a >= 0.99999).mean()))
        y = 0.2627 * a[..., 0] + 0.6780 * a[..., 1] + 0.0593 * a[..., 2]
        yb = y.reshape(432, 5, 768, 5).mean(axis=(1, 3))
        if prev is not None: st['luma_diffs'].append(round(float(np.abs(yb - prev).mean()), 5))
        prev = yb
st['mean'] = st['sum_mean'] / 12; st.pop('sum_mean')
audit = {'source': 'live_hdr_' + name, 'group_id': 'live_hdr_' + name, 'origin': 'LIVE_HDR_UT_Austin', 'license': 'LIVE HDR Copyright Notice (use/copy/modify/distribute for any purpose; notice retained)',
         'source_file': 'LIVE_HDR_MP4.zip::LIVE_HDR_MP4/4k_ref_%s.mp4' % name, 'source_format': 'HEVC Main10 3840x2160 yuv420p10le tv bt2020nc/smpte2084/bt2020, 4k reference variant', 'frames': list(range(start, start + 12)), 'fps': fps,
         'extraction': 'ffmpeg select between(n,start,start+11); scale in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int -> rgb48le (BT.2020/PQ codes, full range)',
         'frame_stats': st, 'output': OUT, 'output_bytes': os.path.getsize(OUT), 'output_sha256': h.hexdigest(), 'duration_s': round(time.time() - t0, 1)}
open('/mnt/e/pxplay/work/out/a64/live_%s_color_audit.json' % name, 'w').write(json.dumps(audit, indent=1))
print('EXTRACTED %s start=%d mean=%.4f minmax=%.4f/%.4f frac0=%.5f frac1=%.5f diffs=%s' % (name, start, st['mean'], st['min'], st['max'], st['frac0_max'], st['frac1_max'], st['luma_diffs'][:4]), flush=True)
