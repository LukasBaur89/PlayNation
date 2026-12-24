import subprocess, numpy as np, sys, json
name = sys.argv[1]; fps = float(sys.argv[2])
src = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_%s.mp4' % name
W, H = 1920, 1080; FY = W * H * 2; FC = (W // 2) * (H // 2) * 2
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-vf', 'scale=1920:1080:flags=lanczos:in_color_matrix=bt2020:in_range=tv:out_range=limited:out_color_matrix=bt2020,format=yuv420p10le', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', 'pipe:1'], stdout=subprocess.PIPE)
uniques = []; diffs = []; means = []; prev = None; i = 0
while True:
    b = p.stdout.read(FY)
    if len(b) < FY: break
    Y = np.frombuffer(b, dtype='<u2').reshape(H, W)
    c = p.stdout.read(2 * FC)
    if len(c) < 2 * FC: break
    ch0 = ((Y[0::2, 0::2].astype(np.float32) - 64.0) / 876.0).astype(np.float16)
    uniques.append(int(np.unique(ch0).size)); means.append(float(Y.mean()) / 1023.0)
    yb = Y[0::2, 0::2].astype(np.float32)
    if prev is not None: diffs.append(float(np.abs(yb - prev).mean()) / 876.0)
    prev = yb; i += 1
p.wait()
n = len(uniques); diffs = np.array(diffs)
print('===', name, 'frames', n, 'uniq min/med/max', min(uniques), int(np.median(uniques)), max(uniques), flush=True)
rows = []
for s in range(0, n - 11):
    rows.append({'start': s, 'min_unique': int(min(uniques[s:s + 12])), 'median_unique': int(np.median(uniques[s:s + 12])), 'min_diff': round(float(np.min(diffs[s:s + 11])), 5), 'median_diff': round(float(np.median(diffs[s:s + 11])), 5), 'mean_luma': round(float(np.mean(means[s:s + 12])), 4)})
json.dump({'name': name, 'n': n, 'uniques': uniques, 'diffs': [round(float(x), 5) for x in diffs], 'means': [round(float(x), 4) for x in means], 'windows': rows}, open('/mnt/e/pxplay/work/out/a64/live_scan_%s.json' % name, 'w'))
for name, key in (('A: min_diff>=0.006 & min_unique', lambda r: r['min_diff'] >= 0.006), ('B: min_diff>=0.004 & min_unique', lambda r: r['min_diff'] >= 0.004), ('C: min_diff>=0.010 & min_unique', lambda r: r['min_diff'] >= 0.010)):
    f = [r for r in rows if key(r)]; f.sort(key=lambda r: r['min_unique'], reverse=True)
    print(' ', name, [(r['start'], r['min_unique'], r['median_diff'], r['min_diff'], r['mean_luma']) for r in f[:5]], flush=True)
