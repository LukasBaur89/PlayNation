import subprocess, numpy as np, sys, json
path = sys.argv[1]; step = float(sys.argv[2]); dur = float(sys.argv[3]); tag = sys.argv[4]
res = []
t = 0.0
while t + 0.25 < dur:
    r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % t, '-i', path, '-frames:v', '12', '-vf', 'scale=384:683:flags=bilinear,format=gray', '-f', 'rawvideo', 'pipe:1'], capture_output=True, timeout=60)
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    if a.size == 12 * 384 * 683:
        a = a.reshape(12, 384, 683).astype(np.float32) / 255.0
        diffs = [float(np.abs(a[i] - a[i - 1]).mean()) for i in range(1, 12)]
        res.append({'t': round(t, 2), 'mean': round(float(a.mean()), 4), 'min_diff': round(min(diffs), 4), 'med_diff': round(float(np.median(diffs)), 4)})
    t += step
json.dump(res, open('/mnt/e/pxplay/work/out/a64/proxy_scan_%s.json' % tag, 'w'))
res_sorted = sorted(res, key=lambda x: (min(x['mean'], 0.8) > 0.08) * x['med_diff'], reverse=True)
print('scanned', len(res), 'top:', [(x['t'], x['mean'], x['med_diff'], x['min_diff']) for x in res_sorted[:12]])
# per quarter best with mean>0.12
dur4 = dur / 4
for q in range(4):
    f = [x for x in res if q * dur4 <= x['t'] < (q + 1) * dur4 and x['mean'] > 0.12]
    f.sort(key=lambda x: x['med_diff'], reverse=True)
    print('Q%d' % q, [(x['t'], x['mean'], x['med_diff'], x['min_diff']) for x in f[:5]])
