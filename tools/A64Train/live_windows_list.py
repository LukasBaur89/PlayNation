import subprocess, numpy as np, sys
D = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_%s.mp4'
for name in sys.argv[1:]:
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', D % name, '-vf', 'scale=64:36:flags=area,format=gray', '-f', 'rawvideo', 'pipe:1'], capture_output=True, timeout=180)
    a = np.frombuffer(r.stdout, dtype=np.uint8); n = a.size // (64 * 36); a = a[:n * 64 * 36].reshape(n, 36, 64).astype(np.float32) / 255.0
    diffs = np.abs(a[1:] - a[:-1]).mean(axis=(1, 2)); means = a.mean(axis=(1, 2))
    cands = []
    for s in range(0, n - 11):
        w = diffs[s:s + 11]
        cands.append((float(np.median(w)), float(np.min(w)), s, float(means[s:s + 12].mean())))
    cands.sort(reverse=True)
    chosen = []
    for md, mn, s, ml in cands:
        if all(abs(s - x[2]) >= 24 for x in chosen): chosen.append((md, mn, s, ml))
        if len(chosen) >= 8: break
    print(name, 'n', n, 'top windows (median,min,start,luma):', [(s, round(float(md), 4), round(float(mn), 4), round(float(ml), 3)) for md, mn, s, ml in chosen], flush=True)
