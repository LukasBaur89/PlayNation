import subprocess, numpy as np, sys, json
# Test luma frame-to-frame diffs at pipeline-like resolution (384x683) for candidate 12-frame windows, streaming RGB48 from ffmpeg (no disk).
D = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/'
cands = {'Chasing1': 18, 'CourtYard': 496, 'Flowers': 484, 'NighTraffic': 261, 'Porsche': 126, 'firework': 390, 'football1': 328}
if len(sys.argv) > 1:
    cands = {a.split(':')[0]: int(a.split(':')[1]) for a in sys.argv[1:]}
W, H = 3840, 2160
for name, s in cands.items():
    vf = "select='between(n\\,%d\\,%d)',scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le" % (s, s + 11)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', D + '4k_ref_%s.mp4' % name, '-vf', vf, '-vsync', '0', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', 'pipe:1'], stdout=subprocess.PIPE)
    ys = []; stats = []
    for i in range(12):
        b = p.stdout.read(W * H * 6)
        if len(b) != W * H * 6: print(name, 'short frame', i, len(b)); break
        a = np.frombuffer(b, dtype='<u2').reshape(H, W, 3).astype(np.float32) / 65535.0
        y = 0.2627 * a[..., 0] + 0.6780 * a[..., 1] + 0.0593 * a[..., 2]
        stats.append((float(y.min()), float(y.max()), float(y.mean())))
        ys.append(y.reshape(432, 5, 768, 5).mean(axis=(1, 3)))
    p.stdout.close(); p.wait()
    if len(ys) == 12:
        ds = [round(float(np.abs(ys[i] - ys[i - 1]).mean()), 5) for i in range(1, 12)]
        print('%-12s start=%d diffs=%s min=%.5f median=%.5f luma_mean=%.4f minmax=%.4f/%.4f' % (name, s, ds[:4], min(ds), float(np.median(ds)), float(np.mean([x[2] for x in stats])), min(x[0] for x in stats), max(x[1] for x in stats)), flush=True)
