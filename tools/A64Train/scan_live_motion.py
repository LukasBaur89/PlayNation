import subprocess, numpy as np, glob, os, json
D = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/'
res = {}
for f in sorted(glob.glob(D + '4k_ref_*.mp4')):
    name = os.path.basename(f)[len('4k_ref_'):-4]
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-vf', 'scale=64:36:flags=area,format=gray', '-f', 'rawvideo', 'pipe:1'], capture_output=True, timeout=300)
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    n = a.size // (64 * 36)
    if len(r.stdout) % (64 * 36): n = a.size // (64 * 36)
    a = a[:n * 64 * 36].reshape(n, 36, 64).astype(np.float32) / 255.0
    diffs = np.abs(a[1:] - a[:-1]).mean(axis=(1, 2))  # diff i = frame i vs i-1
    means = a.mean(axis=(1, 2))
    best = None
    for s in range(0, max(1, n - 11)):
        w = diffs[s:s + 11]
        if len(w) < 11: break
        score = float(np.median(w))
        cand = (score, float(np.min(w)), s)
        if best is None or cand[0] > best[0]: best = cand
    s = best[2]
    res[name] = {'frames': int(n), 'start': int(s), 'median_diff': round(best[0], 4), 'min_diff': round(best[1], 4), 'mean_luma_start': round(float(means[s:s + 12].mean()), 4), 'diffs': [round(float(x), 4) for x in diffs[s:s + 11]], 'all_median': round(float(np.median(diffs)), 4)}
    print('%-16s n=%4d start=%4d median=%.4f min=%.4f luma=%.3f allmed=%.4f diffs=%s' % (name, n, s, best[0], best[1], res[name]['mean_luma_start'], res[name]['all_median'], res[name]['diffs'][:5]), flush=True)
json.dump(res, open('/mnt/e/pxplay/work/out/a64/livehdr_motion_scan.json', 'w'), indent=1)
