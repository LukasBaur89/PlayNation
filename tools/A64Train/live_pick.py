import subprocess, numpy as np, json, os
D = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/'
for name in ('Bonfire', 'Furniture', 'Light2', 'Skyscraper'):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', D + '4k_ref_%s.mp4' % name, '-vf', 'scale=64:36:flags=area,format=gray', '-f', 'rawvideo', 'pipe:1'], capture_output=True, timeout=180)
    a = np.frombuffer(r.stdout, dtype=np.uint8); n = a.size // (64 * 36); a = a[:n * 64 * 36].reshape(n, 36, 64).astype(np.float32) / 255.0
    diffs = np.abs(a[1:] - a[:-1]).mean(axis=(1, 2)); means = a.mean(axis=(1, 2))
    cands = []
    for s in range(0, n - 11):
        w = diffs[s:s + 11]
        cands.append((float(np.min(w)), float(np.median(w)), s))
    cands.sort(reverse=True)
    print(name, 'n', n, 'top by min:', [(s, round(mn, 4), round(md, 4), round(float(means[s:s + 12].mean()), 3)) for mn, md, s in cands[:4]], flush=True)
    p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate,nb_frames,width,height,pix_fmt,color_space,color_transfer,color_primaries', '-of', 'csv=p=0', D + '4k_ref_%s.mp4' % name], capture_output=True, text=True)
    print('  meta', p.stdout.strip())
