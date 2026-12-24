import subprocess, hashlib, sys, time
import numpy as np
TS = '/mnt/f/a64data/raw/dvb/DVB_2160p50_HDR_with_2094-10_DM.ts'
CANDS = [300, 450, 600, 750, 900, 1050, 1200, 1320, 1400, 1560, 1620, 1780, 1850, 1950, 2150, 2220, 2320, 2400, 2560, 2620, 2700, 2800, 2940, 2960]
W, H = 1920, 1080
YB = W * H * 2; FB = YB + 2 * (W // 2) * (H // 2) * 2
expr = '+'.join("between(n\\,%d\\,%d)" % (s, s + 11) for s in CANDS)
t0 = time.time()
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', TS, '-vf', "select='%s',scale=1920:1080:flags=lanczos,format=yuv420p10le" % expr, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', 'pipe:1'], stdout=subprocess.PIPE)
res = []
for ci, s in enumerate(CANDS):
    hs = set(); diffs = []; means = []; prev = None; n = 0
    for k in range(12):
        buf = p.stdout.read(FB)
        if len(buf) < FB:
            print('SHORT', ci, s, k, len(buf)); sys.exit(1)
        y = np.frombuffer(buf[:YB], dtype='<u2').reshape(H, W)
        hs.add(hashlib.sha256(y.tobytes()).hexdigest()[:12]); means.append(float(y.mean()))
        if prev is not None: diffs.append(float(np.abs(y.astype(np.int16) - prev.astype(np.int16)).mean()))
        prev = y; n += 1
    res.append((s, len(hs), round(min(diffs), 3), round(float(np.mean(diffs)), 3), round(float(np.mean(means)), 1), round(float(np.std(means)), 2)))
    print('CAND', s, 'n', n, 'unique', len(hs), 'minDiff', res[-1][2], 'meanDiff', res[-1][3], 'meanY', res[-1][4], 'stdMeanY', res[-1][5], 't=%.1f' % (time.time() - t0), flush=True)
p.stdout.close(); p.wait()
print('DONE', time.time() - t0)
